"""Learning rate scheduler factory."""

import math

import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler


def get_scheduler(
    optimizer: optim.Optimizer,
    scheduler_type: str,
    num_epochs: int,
    steps_per_epoch: int,
    warmup_steps: int = 0,
    warmup_ratio: float = 0.0,
    min_lr_ratio: float = 0.01,
) -> LRScheduler | None:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer to schedule
        scheduler_type: Type of scheduler ("cosine", "linear", "step", "none")
        num_epochs: Total number of epochs
        steps_per_epoch: Number of steps per epoch
        warmup_steps: Number of warmup steps
        warmup_ratio: Warmup ratio (alternative to warmup_steps)
        min_lr_ratio: Minimum LR as ratio of initial LR

    Returns:
        Learning rate scheduler or None
    """
    if scheduler_type.lower() == "none":
        return None

    total_steps = num_epochs * steps_per_epoch

    # Calculate warmup steps
    if warmup_ratio > 0 and warmup_steps == 0:
        warmup_steps = int(total_steps * warmup_ratio)

    if scheduler_type.lower() == "cosine":
        return CosineScheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
    elif scheduler_type.lower() == "linear":
        return LinearScheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
    elif scheduler_type.lower() == "step":
        # Decay by 0.1 at 60% and 80% of training
        milestones = [
            int(0.6 * num_epochs) * steps_per_epoch,
            int(0.8 * num_epochs) * steps_per_epoch,
        ]
        return StepScheduler(
            optimizer=optimizer,
            milestones=milestones,
            gamma=0.1,
            warmup_steps=warmup_steps,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


class CosineScheduler(LRScheduler):
    """Cosine annealing with warmup."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.01,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch

        if step < self.warmup_steps:
            # Linear warmup
            factor = step / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            factor = self.min_lr_ratio + 0.5 * (1 - self.min_lr_ratio) * (
                1 + math.cos(math.pi * progress)
            )

        return [base_lr * factor for base_lr in self.base_lrs]


class LinearScheduler(LRScheduler):
    """Linear decay with warmup."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.01,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch

        if step < self.warmup_steps:
            factor = step / max(1, self.warmup_steps)
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            factor = max(self.min_lr_ratio, 1 - progress * (1 - self.min_lr_ratio))

        return [base_lr * factor for base_lr in self.base_lrs]


class StepScheduler(LRScheduler):
    """Step decay with warmup."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        milestones: list[int],
        gamma: float = 0.1,
        warmup_steps: int = 0,
        last_epoch: int = -1,
    ):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch

        if step < self.warmup_steps:
            factor = step / max(1, self.warmup_steps)
        else:
            factor = 1.0
            for milestone in self.milestones:
                if step >= milestone:
                    factor *= self.gamma

        return [base_lr * factor for base_lr in self.base_lrs]
