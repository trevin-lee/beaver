"""Experiment tracking configuration."""

from pydantic import BaseModel, Field


class TrackingConfig(BaseModel):
    """Configuration for experiment tracking."""

    backend: str = Field(default="clearml", description="Tracking backend: clearml, mlflow, none")
    project: str = Field(default="default", description="Project name")
    experiment: str | None = Field(
        default=None, description="Experiment name (auto-generated if None)"
    )
    tags: list[str] = Field(default_factory=list, description="Experiment tags")

    # ClearML-specific
    clearml_queue: str | None = Field(
        default=None, description="ClearML queue for remote execution"
    )

    # MLflow-specific
    mlflow_tracking_uri: str | None = Field(default=None, description="MLflow tracking URI")
    mlflow_artifact_location: str | None = Field(
        default=None, description="MLflow artifact location"
    )
