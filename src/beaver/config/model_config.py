"""Model configuration."""

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Configuration for model architecture."""

    name: str = Field(description="Model name: particle_transformer, particle_net")
    num_classes: int = Field(description="Number of output classes")

    # Model-specific parameters (passed to model constructor)
    params: dict = Field(default_factory=dict, description="Model-specific parameters")

    # Pretrained weights
    pretrained: str | None = Field(default=None, description="Path to pretrained weights")
    freeze_backbone: bool = Field(default=False, description="Freeze backbone weights")
