"""Model configuration."""

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Configuration for model architecture."""

    name: str = Field(description="Registered model name, e.g. particle_transformer, particle_net")
    num_classes: int | None = Field(
        default=None, description="Output classes (default: from data labels)"
    )
    params: dict = Field(
        default_factory=dict, description="Keyword arguments for the model constructor"
    )
    inputs: dict[str, str] | None = Field(
        default=None,
        description="forward() argument -> data input group (default: the model's default_inputs)",
    )

    # Weight loading / finetuning
    pretrained: str | None = Field(
        default=None, description="Checkpoint or state_dict to initialise from"
    )
    load_exclude: str | None = Field(
        default=None, description="Regex of parameter names not to load"
    )
    freeze: str | None = Field(default=None, description="Regex of parameter names to freeze")
