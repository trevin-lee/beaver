"""Training configuration."""

from typing import Literal

from pydantic import BaseModel, Field


class TrainConfig(BaseModel):
    """Configuration for training (defaults follow the ParT recipe where sensible)."""

    epochs: int = Field(default=20, description="Number of epochs")
    batch_size: int = Field(default=512, description="Per-GPU batch size")
    learning_rate: float = Field(default=1e-3, description="Base learning rate")
    samples_per_epoch: int | None = Field(
        default=None,
        description="Global training samples per epoch (None: one full pass over the data)",
    )
    samples_per_epoch_val: int | None = Field(
        default=None, description="Global validation samples per epoch"
    )

    # Optimizer
    optimizer: str = Field(default="ranger", description="ranger, radam, adamw, adam, sgd")
    weight_decay: float = Field(default=0.0, description="Weight decay (biases/norms are excluded)")

    # Scheduler
    scheduler: str = Field(
        default="flat+decay", description="flat+decay, flat+linear, cosine, linear, step, none"
    )
    warmup_steps: int = Field(default=0, description="Linear warmup steps")
    warmup_ratio: float = Field(default=0.0, description="Warmup as a fraction of total steps")

    # Numerics
    gradient_clip: float | None = Field(default=None, description="Max grad norm (None: off)")
    precision: Literal["fp32", "bf16", "fp16"] = Field(
        default="fp32", description="Autocast precision"
    )
    compile_model: bool = Field(default=False, description="torch.compile the model")

    # Data loading
    loader: Literal["processes", "threads"] = Field(
        default="processes",
        description="processes: torch DataLoader workers; threads: in-process prefetch thread (best with rust)",
    )
    num_workers: int = Field(
        default=2, description="DataLoader workers per process (loader=processes)"
    )
    pin_memory: bool = Field(default=True)
    prefetch_factor: int = Field(default=2)
    fetch_step: float = Field(default=0.01, description="Fraction of each file read per fetch")
    fetch_by_files: bool = Field(default=False, description="Read whole files per fetch instead")
    in_memory: bool = Field(
        default=False, description="Cache processed data in memory (small datasets)"
    )
    train_val_split: float | None = Field(
        default=None,
        description="If no val_path: use this fraction of train files' entries for training",
    )
    backend: str = Field(default="auto", description="Data kernel backend: auto, rust, python")

    # Checkpointing / selection
    checkpoint_dir: str = Field(default="checkpoints")
    save_every: int = Field(default=1, description="Save epoch checkpoints every N epochs")
    save_best: bool = Field(default=True)
    best_metric: str = Field(
        default="accuracy", description="Validation metric for best model: accuracy, auc, loss"
    )
    resume: bool = Field(default=True, description="Resume from checkpoint_dir/last.pt if present")

    # Logging / reproducibility
    log_every: int = Field(default=100)
    seed: int | None = Field(default=None)
