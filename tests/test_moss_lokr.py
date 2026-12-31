"""MOSS LoKr recipes: optimizer time, checkpoint topology and joint token limits (CPU)."""

import re
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from library.moss.lora import LoRANetwork, load_for_inference
from library.moss.requests import CacheRequest, TrainRequest
from library.moss.training import setup
from library.moss.training.data import samples_from_cache
from library.moss.training.schedule import lr_plan


@pytest.mark.parametrize(
    "name,override,epochs,ends,peak,save",
    [
        ("character", [], 36, (18, 28, 36), 2e-4, 2),
        ("style", [], 48, (24, 36, 48), 6e-4, 3),
        ("style", ["--lr", "8e-4"], 48, (24, 36, 48), 8e-4, 3),
    ],
)
def test_presets(name, override, epochs, ends, peak, save):
    cache = CacheRequest.from_argv(["--config", "configs/moss/lokr_cache.toml"])
    req = TrainRequest.from_argv(
        ["--config", f"configs/moss/lokr_{name}.toml", *override]
    )
    assert (cache.resolution, cache.max_text_tokens, req.max_joint_tokens) == (
        1024,
        4096,
        6144,
    )
    assert (req.epochs, req.lr, req.save_every_epochs) == (epochs, peak, save)
    assert (req.algo, req.factor, req.full_matrix, req.optimizer) == (
        "lokr",
        16,
        True,
        "adamw",
    )
    assert (
        req.int8 == "full" and req.stream == req.block_dtype == req.lora_dtype == "bf16"
    )
    assert not (req.sample_at_first or req.sample_every_epochs or req.preload_limit_gb)
    parts = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    for i in range(42):
        for part in parts:
            assert bool(re.fullmatch(req.targets, f"layers.{i}.proj.{part}")) == (
                i >= 20
            )
    plan = lr_plan(req, 1)
    assert plan.stage_ends == ends
    a, b, c = ends
    assert plan.factor(0) == plan.factor(a - 1) == plan.factor(a) == 1
    assert plan.factor((a + b) // 2) == pytest.approx(0.55)
    assert 0.1 < plan.factor(b - 1) < 0.55
    assert plan.factor(b) == plan.factor(c - 1) == 0.1


def test_accumulation_smoke_prefix_and_adamw_state():
    req = TrainRequest(
        epochs=8,
        lr_stage_epochs="3+3+2",
        grad_accum=4,
        warmup_ratio=0.2,
        lr_min_ratio=0.2,
        optimizer="adamw",
        lr=0.01,
    )
    plan = lr_plan(req, 5)
    # With two-epoch stages, the second end is ceil(20/4), not 2*ceil(10/4).
    assert plan.stage_ends == (4, 8, 10)
    assert lr_plan(replace(req, lr_stage_epochs="2+2+4"), 5).stage_ends == (3, 5, 10)
    smoke = lr_plan(replace(req, max_steps=25), 5)
    assert (smoke.steps, smoke.updates, smoke.warmup) == (25, 7, 2)
    param = torch.nn.Parameter(torch.ones(1))
    opt, _ = setup.make_optimizer(req, [param])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, plan.factor)
    used = []
    for _ in range(plan.updates):
        used.append(opt.param_groups[0]["lr"] / req.lr)
        param.grad = torch.ones_like(param)
        opt.step()
        sched.step()
    assert opt.state[param]["step"].item() == 10
    assert used == pytest.approx(
        [0, 0.5, 1, 1, 1, 0.8828427125, 0.6, 0.3171572875, 0.2, 0.2]
    )
    assert [smoke.factor(i) for i in range(smoke.updates)] == pytest.approx(used[:7])


def test_legacy_warmup_uses_capped_updates():
    plan = lr_plan(
        TrainRequest(epochs=0, max_steps=11, grad_accum=2, warmup_ratio=0.5), 3
    )
    assert [plan.factor(i) for i in range(plan.updates)] == [1 / 3, 2 / 3, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "override",
    [
        dict(lr_stage_epochs="3+3"),
        dict(lr_stage_epochs="3+0+3"),
        dict(lr_stage_epochs="2+x+2"),
        dict(epochs=7),
        dict(epochs=0, max_steps=1),
        dict(grad_accum=0),
        dict(grad_accum=10),
        dict(lr_min_ratio=1.01),
        dict(warmup_ratio=0.5),
        dict(max_steps=-1),
    ],
)
def test_invalid_schedule(override):
    with pytest.raises(ValueError):
        lr_plan(replace(TrainRequest(epochs=6, lr_stage_epochs="2+2+2"), **override), 1)


def test_full_matrix_round_trip_and_warm_start(tmp_path):
    def model():
        return torch.nn.Sequential(
            torch.nn.Linear(256, 512, bias=False)
        ).requires_grad_(False)

    opts = dict(algo="lokr", factor=16, rank=2, alpha=7, targets="0")
    base = model()
    assert hasattr(LoRANetwork(base, **opts).adapters["0"], "lokr_w2_a")
    net = LoRANetwork(base, full_matrix=True, **opts)
    net.apply_to()
    layer = net.adapters["0"]
    assert layer.lokr_w1.shape == (16, 16) and layer.lokr_w2.shape == (32, 16)
    assert layer.scale == 1 and layer.alpha.item() == 2
    x = torch.randn(1, 3, 256)
    initial = base(x).detach()
    base(x).square().mean().backward()
    torch.optim.AdamW(net.parameters(), lr=0.01).step()
    delta = torch.kron(layer.lokr_w1, layer.lokr_w2)
    assert delta.count_nonzero() > 0
    torch.testing.assert_close(base(x), initial + x @ delta.T)
    path = tmp_path / "full.safetensors"
    net.save(path, "bf16")
    net.restore()
    loaded = load_for_inference(base, path)
    assert loaded.rank == 2 and loaded.full_matrix
    warm = LoRANetwork(model(), full_matrix=True, **opts)
    setup.load_init_lora(TrainRequest(init_lora=str(path)), warm)
    for key, param in net.state_dict().items():
        assert torch.equal(param.bfloat16(), loaded.state_dict()[key])
        assert torch.equal(param.bfloat16().float(), warm.state_dict()[key])
    with pytest.raises(ValueError, match="lokr"):
        LoRANetwork(model(), full_matrix=True, targets="0")


def test_full_matrix_compiles_with_fused_base_output(monkeypatch):
    from lycoris.kernels import dispatch
    from library.moss.dit_int8.base import QKVPart

    # Cold dispatch and the extra argument used by INT8's fused Q/K/V projections.
    monkeypatch.setattr(dispatch, "_available", None)
    base = torch.nn.Sequential(QKVPart(256, 256, bias=False))
    net = LoRANetwork(
        base, algo="lokr", rank=2, factor=16, full_matrix=True, targets="0"
    )
    net.apply_to()
    proj = torch.compile(base[0], backend="eager", fullgraph=True)
    x = torch.randn(1, 17, 256, dtype=torch.bfloat16)
    frozen = torch.randn_like(x)
    out = proj(x, frozen)
    assert torch.equal(out, frozen)
    out.float().square().mean().backward()
    assert net.adapters["0"].lokr_w2.grad.count_nonzero()


def test_budget_counts_reference_and_keeps_variant_prefix(tmp_path, monkeypatch):
    from library.moss import loader
    from library.moss.training import grounding

    save_file(
        {"latent": torch.randn(128, 3, 4)}, tmp_path / "i_64x48.moss_latent.safetensors"
    )
    save_file({"latent": torch.randn(128, 2, 2)}, tmp_path / "i.moss_ref.safetensors")
    te = tmp_path / "i.moss_te.safetensors"
    text = torch.arange(36).reshape(9, 4).bfloat16()
    save_file(
        {
            "embeds": text,
            "embeds_plain": text[:3].clone(),
            "embeds_v1": text[1:].clone(),
        },
        te,
        metadata={"variant_prefix": "2", "caption": "test", "source": "i.png"},
    )
    before = te.read_bytes()
    (sample,) = samples_from_cache(tmp_path)
    assert sample.n_text == 10
    s = sample.with_token_budget(21)
    assert (s.n_text, s.n_text_min) == (5, 3)
    get = setup.preload([s], True, 0)
    latent, full, plain, ref = get(s)
    assert latent.shape == (128, 3, 4) and ref.shape == (128, 2, 2)
    assert torch.equal(full, text[:5]) and torch.equal(plain, text[:3])
    assert torch.equal(s.load_variant(1), torch.cat((text[:2], text[1:4])))
    assert te.read_bytes() == before and sample.load()[1].shape[0] == 9
    monkeypatch.setattr(loader, "load_tokenizer", lambda _: object())
    monkeypatch.setattr(setup, "sample_captions", lambda _: {"full": "test"})
    monkeypatch.setattr(grounding, "text_hw", lambda *_: text[:, :2])
    offsets = setup.clause_offsets(
        TrainRequest(clause_hw=1, max_joint_tokens=21), [s], "off"
    )
    assert torch.equal(offsets["i", "full"], text[:5, :2])
    with pytest.raises(ValueError, match="max_joint_tokens"):
        sample.with_token_budget(16)
    with pytest.raises(ValueError, match="max_joint_tokens"):
        sample.with_token_budget(21, empty_length=6)
