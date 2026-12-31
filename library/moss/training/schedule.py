"""MOSS learning rates, in optimizer updates. Also used by the Colab plan preview."""

from __future__ import annotations

import math
from dataclasses import dataclass

from library.moss.requests import TrainRequest


@dataclass(frozen=True)
class LRPlan:
    steps: int
    updates: int
    warmup: int
    stage_ends: tuple[int, ...] = ()
    min_ratio: float = 0.0

    def factor(self, update: int) -> float:
        """Multiplier for zero-based update `update`, before optimizer.step()."""
        if not self.stage_ends:
            return min(1.0, (update + 1) / self.warmup)
        # KohakuMossTrainer / AnySchedule composer: local steps on [start, end),
        # warmup belongs to the first sub-schedule. The floor starts at end.
        peak_end, decay_end, _ = self.stage_ends
        if update < self.warmup:
            return update / self.warmup
        if update < peak_end:
            return 1.0
        if update >= decay_end:
            return self.min_ratio
        phase = (update - peak_end) / (decay_end - peak_end)
        return (
            self.min_ratio + (1 - self.min_ratio) * (1 + math.cos(math.pi * phase)) / 2
        )


def lr_plan(req: TrainRequest, samples: int) -> LRPlan:
    """Resolve cumulative epoch boundaries once; max_steps only cuts a staged run short."""
    if req.grad_accum < 1 or samples < 1:
        raise ValueError("grad_accum and samples must be >= 1")
    length = req.epochs * samples
    if req.epochs < 0 or req.max_steps < 0 or not (length or req.max_steps):
        raise ValueError(
            "epochs or max_steps must be positive, neither may be negative"
        )
    steps = (
        min(length, req.max_steps)
        if length and req.max_steps
        else length or req.max_steps
    )
    updates = math.ceil(steps / req.grad_accum)
    if not req.lr_stage_epochs:
        return LRPlan(steps, updates, max(1, int(updates * req.warmup_ratio)))

    parts = req.lr_stage_epochs.split("+")
    if len(parts) != 3 or not all(p.strip().isdecimal() and int(p) > 0 for p in parts):
        raise ValueError("lr_stage_epochs needs three positive lengths, e.g. 18+10+8")
    peak, decay, floor = map(int, parts)
    if peak + decay + floor != req.epochs:
        raise ValueError(
            f"lr_stage_epochs {req.lr_stage_epochs} must sum to epochs {req.epochs}"
        )
    if not 0 <= req.lr_min_ratio <= 1 or not 0 <= req.warmup_ratio <= 1:
        raise ValueError("lr_min_ratio and warmup_ratio must be in [0, 1]")
    # Accumulation crosses epochs. A group spanning a boundary uses the LR of
    # its first sample, so round cumulative ends up, never each stage separately.
    ends = tuple(
        math.ceil(epoch * samples / req.grad_accum)
        for epoch in (peak, peak + decay, req.epochs)
    )
    warmup = int(ends[-1] * req.warmup_ratio)
    if not warmup < ends[0] < ends[1] < ends[2]:
        raise ValueError(
            "each LR stage needs an update; reduce warmup_ratio or grad_accum"
        )
    return LRPlan(steps, updates, warmup, ends, req.lr_min_ratio)
