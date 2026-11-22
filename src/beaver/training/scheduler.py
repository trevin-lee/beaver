"""Per-step learning-rate schedules."""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def lr_factor(
    kind: str,
    step: int,
    steps_per_epoch: int,
    num_epochs: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
    decay_fraction: float = 0.3,
) -> float:
    """Multiplier on the base LR after ``step`` optimizer steps."""
    kind = kind.lower()
    total = max(1, num_epochs * steps_per_epoch)
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    if kind == "none":
        return 1.0
    if kind == "flat+decay":
        # weaver: flat, then exponential decay to min_lr_ratio over the last 30% of epochs (per step)
        decay_epochs = max(1, int(num_epochs * decay_fraction))
        start = (num_epochs - decay_epochs) * steps_per_epoch
        if step < start:
            return 1.0
        return min_lr_ratio ** ((step - start) / (decay_epochs * steps_per_epoch))
    if kind == "flat+linear":
        start = int(total * (1 - decay_fraction))
        if step < start:
            return 1.0
        return 1.0 - (1 - min_lr_ratio) * min(1.0, (step - start) / max(1, total - start))
    progress = min(1.0, (step - warmup_steps) / max(1, total - warmup_steps))
    if kind == "cosine":
        return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress))
    if kind == "linear":
        return max(min_lr_ratio, 1 - progress * (1 - min_lr_ratio))
    if kind == "step":
        return 0.1 ** sum(step >= int(f * total) for f in (0.6, 0.8))
    raise ValueError(f"Unknown scheduler: {kind}")


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    num_epochs: int,
    steps_per_epoch: int,
    warmup_steps: int = 0,
    warmup_ratio: float = 0.0,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    if warmup_ratio > 0 and warmup_steps == 0:
        warmup_steps = int(num_epochs * steps_per_epoch * warmup_ratio)
    return LambdaLR(
        optimizer,
        lambda s: lr_factor(
            scheduler_type, s, steps_per_epoch, num_epochs, warmup_steps, min_lr_ratio
        ),
    )
