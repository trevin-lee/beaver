"""Base tracker protocol and factory."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from beaver.config.tracking_config import TrackingConfig


class Tracker(ABC):
    """
    Abstract base class for experiment tracking.

    All tracking backends (ClearML, MLflow, etc.) implement this interface.
    """

    @abstractmethod
    def init(self, project: str, name: str, tags: list[str] | None = None) -> None:
        """
        Initialize tracking for an experiment.

        Args:
            project: Project name
            name: Experiment name
            tags: Optional list of tags
        """
        pass

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        """
        Log hyperparameters.

        Args:
            params: Dictionary of parameter names to values
        """
        pass

    @abstractmethod
    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """
        Log a single metric.

        Args:
            name: Metric name
            value: Metric value
            step: Optional step number
        """
        pass

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """
        Log multiple metrics.

        Args:
            metrics: Dictionary of metric names to values
            step: Optional step number
        """
        pass

    @abstractmethod
    def log_artifact(self, path: Path | str, name: str | None = None) -> None:
        """
        Log an artifact file.

        Args:
            path: Path to artifact file
            name: Optional name for the artifact
        """
        pass

    @abstractmethod
    def log_model(self, path: Path | str, name: str = "model") -> None:
        """
        Log a model file.

        Args:
            path: Path to model file
            name: Name for the model
        """
        pass

    @abstractmethod
    def set_status(self, status: str) -> None:
        """
        Set experiment status.

        Args:
            status: Status string (e.g., "completed", "failed")
        """
        pass

    @abstractmethod
    def finish(self) -> None:
        """Finish tracking and cleanup."""
        pass

    @property
    @abstractmethod
    def run_id(self) -> str | None:
        """Get unique run ID."""
        pass

    @property
    @abstractmethod
    def run_url(self) -> str | None:
        """Get URL to view run in UI."""
        pass


def get_tracker(config: TrackingConfig) -> Tracker:
    """
    Factory function to create tracker from config.

    Args:
        config: Tracking configuration

    Returns:
        Tracker instance
    """
    backend = config.backend.lower()

    if backend == "clearml":
        from .clearml_tracker import ClearMLTracker

        return ClearMLTracker(config)
    elif backend == "mlflow":
        from .mlflow_tracker import MLflowTracker

        return MLflowTracker(config)
    elif backend in ("none", "null", ""):
        from .null_tracker import NullTracker

        return NullTracker()
    else:
        raise ValueError(f"Unknown tracking backend: {backend}")
