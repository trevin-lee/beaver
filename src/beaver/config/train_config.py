"""Training configuration."""

from pydantic import BaseModel, Field


class TrainConfig(BaseModel):
    """Configuration for training."""

    epochs: int = Field(default=20, description="Number of training epochs")
    batch_size: int = Field(default=512, description="Batch size")
    learning_rate: float = Field(default=1e-3, description="Initial learning rate")

    # Optimizer
    optimizer: str = Field(default="adamw", description="Optimizer: adam, adamw, sgd")
    weight_decay: float = Field(default=1e-4, description="Weight decay")

    # Scheduler
    scheduler: str = Field(default="cosine", description="LR scheduler: cosine, step, none")
    warmup_steps: int = Field(default=0, description="Warmup steps")
    warmup_ratio: float = Field(default=0.0, description="Warmup ratio (alternative to steps)")

    # Training options
    gradient_clip: float | None = Field(default=1.0, description="Gradient clipping norm")
    mixed_precision: bool = Field(default=True, description="Use automatic mixed precision")
    compile_model: bool = Field(default=False, description="Use torch.compile")

    # Data loading
    num_workers: int = Field(default=4, description="DataLoader workers")
    pin_memory: bool = Field(default=True, description="Pin memory for faster GPU transfer")
    prefetch_factor: int = Field(default=2, description="Prefetch factor")

    # Checkpointing
    checkpoint_dir: str = Field(default="checkpoints", description="Checkpoint directory")
    save_every: int = Field(default=1, description="Save checkpoint every N epochs")
    save_best: bool = Field(default=True, description="Save best model")

    # Logging
    log_every: int = Field(default=100, description="Log every N steps")

    # Reproducibility
    seed: int | None = Field(default=None, description="Random seed")

    # Distributed training
    num_gpus: int = Field(default=1, description="Number of GPUs per node")
    num_nodes: int = Field(default=1, description="Number of nodes for distributed training")
