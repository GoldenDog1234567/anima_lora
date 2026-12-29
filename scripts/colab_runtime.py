"""Installation and bounded, resumable model downloads for the Colab notebooks."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path


def sync(*, turing: bool, full: bool) -> None:
    # The notebook's pinned patch forwards these exclusions through make sync.
    # uv excludes individual distributions, not their transitive dependencies.
    skip = []
    if turing:
        skip.extend(["flash-attn", "flash-linear-attention", "fla-core", "causal-conv1d"])
    if not full:
        # Keep comfy-kitchen: the INT8 paths use it even without ComfyUI.
        skip.extend(
            """
            pyside6 pyside6-addons pyside6-essentials shiboken6
            comfy-cli comfy-angle comfy-aimdo comfyui-embedded-docs comfyui-frontend-package
            comfyui-workflow-templates comfyui-workflow-templates-core comfyui-workflow-templates-json
            comfyui-workflow-templates-media-api comfyui-workflow-templates-media-assets-01
            comfyui-workflow-templates-media-assets-02 comfyui-workflow-templates-media-image
            comfyui-workflow-templates-media-other comfyui-workflow-templates-media-video
            sam3 av sudachidict-small sudachipy pykakasi datasets pytest ruff uv
            """.split()
        )
    # Limit concurrent unpack/build work separately from network requests on 12 GB hosts.
    env = dict(
        os.environ,
        UV_FROZEN="1",
        UV_CONCURRENT_DOWNLOADS="2" if full else "6",
        UV_CONCURRENT_INSTALLS="2",
        UV_CONCURRENT_BUILDS="1",
    )
    args = " ".join(f"--no-install-package={name}" for name in skip)
    subprocess.run(
        ["make", "sync", f"PY={sys.executable}", f"ARGS={args}"], env=env, check=True
    )


def _jobs(asset):
    """Resume a flat trainer row from its missing files, including partial DiTs."""
    missing = tuple(asset.missing())
    if not missing:
        return
    if not asset.subfolder or len(missing) == 1 or asset.optional:
        yield replace(asset, files=missing)
        return
    # As in the Anima catalog, put the remote prefix in files. Asset.fetch
    # still flattens into dest, but workers won't race to remove the subfolder.
    for name in missing:
        yield replace(asset, subfolder="", files=(f"{asset.subfolder}/{name}",))


def _fetch(job) -> int:
    print(f"开始 · {job.id} · {', '.join(job.files)}", flush=True)
    job.fetch(log=lambda _line: None)
    paths = [job.dest / Path(name).name for name in job.files]
    return sum(path.stat().st_size for path in paths)


def _parallel(jobs, workers: int) -> set[str]:
    # Start the single large quantized encoder alongside the first DiT shard.
    jobs.sort(key=lambda job: not job.id.startswith("moss_te_"))
    start = time.monotonic()
    failed = set()
    size = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_fetch, job): job for job in jobs}
        while pending:
            done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    size += future.result()
                except Exception as exc:
                    failed.add(job.id)
                    print(f"失败 · {job.id} · {exc}", flush=True)
            elapsed = time.monotonic() - start
            active = sorted({job.id for f, job in pending.items() if f.running()})
            print(
                f"进度 {len(jobs) - len(pending)}/{len(jobs)} · 已完成文件 {size / 2**30:.2f} GiB · "
                f"{elapsed:.0f} 秒" + (f" · 下载中：{', '.join(active)}" if active else ""),
                flush=True,
            )
    return failed


def download(names: list[str], workers: int) -> None:
    from library import downloads as dl
    from scripts.tasks.downloads import ANIMA_VARIANTS, cmd_download_model

    # The alternate Anima models and explicit CLI options have their own layout.
    if any(n in ANIMA_VARIANTS or n.startswith("-") for n in names):
        return cmd_download_model(names)
    try:
        rows = dl.resolve(names)
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    trainer = {row.id for row in dl.catalog()}
    jobs, serial = [], []
    for row in rows:
        if row.installed:
            print(f"复用 · {row.id}")
        elif (
            row.id in trainer
            and row.dest
            and not (row.revision or row.build or row.derived or row.url)
        ):
            jobs.extend(_jobs(row))
        else:
            # Keep revision stamps, derived files and curation rows on the native path.
            serial.append(row)
    failed = _parallel(jobs, workers) if jobs else set()
    other_failures = dl.fetch_all(serial)
    failures = [
        row.title
        for row in rows
        if row.id in failed or row.title in other_failures or not row.installed
    ]
    if failures:
        # Both panels only switch encoders on an isolated FP8 failure.
        raise SystemExit("failed to download: " + ", ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("sync")
    setup.add_argument("--turing", action="store_true")
    setup.add_argument("--full", action="store_true")
    fetch = commands.add_parser("download")
    fetch.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    fetch.add_argument("names", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "sync":
        sync(turing=args.turing, full=args.full)
    elif args.names:
        download(args.names, args.workers)
    else:
        parser.error("请指定要下载的权重。")


if __name__ == '__main__':
    main()
