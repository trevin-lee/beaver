"""ClearML experiment tracking backend."""

from pathlib import Path
from typing import Any

from beaver.config.tracking_config import TrackingConfig
from .tracker import Tracker


class ClearMLTracker(Tracker):
    """ClearML experiment tracking implementation."""

    def __init__(self, config: TrackingConfig | None = None):
        """
        Initialize ClearML tracker.

        Args:
            config: Tracking configuration
        """
        self.config = config
        self._task = None

    def init(self, project: str, name: str, tags: list[str] | None = None) -> None:
        """Initialize ClearML task."""
        try:
            from clearml import Task
        except ImportError:
            raise ImportError(
                "ClearML is not installed. Install with: pip install clearml"
            )

        self._task = Task.init(
            project_name=project,
            task_name=name,
            tags=tags or [],
            auto_connect_frameworks=True,
        )

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters to ClearML."""
        if self._task is None:
            return
        self._task.connect(params)

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """Log a single metric."""
        if self._task is None:
            return

        logger = self._task.get_logger()
        # Split name into series/title for ClearML's plotting
        if "/" in name:
            title, series = name.split("/", 1)
        else:
            title, series = name, name

        logger.report_scalar(title=title, series=series, value=value, iteration=step or 0)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log multiple metrics."""
        for name, value in metrics.items():
            self.log_metric(name, value, step)

    def log_artifact(self, path: Path | str, name: str | None = None) -> None:
        """Log an artifact file."""
        if self._task is None:
            return
        self._task.upload_artifact(
            name=name or Path(path).name,
            artifact_object=str(path),
        )

    def log_model(self, path: Path | str, name: str = "model") -> None:
        """Log a model file."""
        if self._task is None:
            return

        from clearml import OutputModel

        output_model = OutputModel(task=self._task, name=name)
        output_model.update_weights(weights_filename=str(path))

    def set_status(self, status: str) -> None:
        """Set task status."""
        if self._task is None:
            return

        status_map = {
            "completed": "completed",
            "failed": "failed",
            "running": "in_progress",
        }
        # ClearML handles status automatically in most cases
        if status == "failed":
            self._task.mark_failed()

    def finish(self) -> None:
        """Close ClearML task."""
        if self._task is not None:
            self._task.close()
            self._task = None

    @property
    def run_id(self) -> str | None:
        """Get ClearML task ID."""
        if self._task is None:
            return None
        return self._task.id

    @property
    def run_url(self) -> str | None:
        """Get ClearML task URL."""
        if self._task is None:
            return None
        return self._task.get_output_log_web_page()
