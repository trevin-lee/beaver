"""MLflow experiment tracking backend."""

from pathlib import Path
from typing import Any

from beaver.config.tracking_config import TrackingConfig
from .tracker import Tracker


class MLflowTracker(Tracker):
    """MLflow experiment tracking implementation."""

    def __init__(self, config: TrackingConfig | None = None):
        """
        Initialize MLflow tracker.

        Args:
            config: Tracking configuration
        """
        self.config = config
        self._run = None
        self._run_id: str | None = None

    def init(self, project: str, name: str, tags: list[str] | None = None) -> None:
        """Initialize MLflow run."""
        try:
            import mlflow
        except ImportError:
            raise ImportError(
                "MLflow is not installed. Install with: pip install mlflow"
            )

        # Set tracking URI if configured
        if self.config and self.config.mlflow_tracking_uri:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)

        # Set experiment
        mlflow.set_experiment(project)

        # Start run
        tag_dict = {"name": name}
        if tags:
            tag_dict["tags"] = ",".join(tags)

        self._run = mlflow.start_run(run_name=name, tags=tag_dict)
        self._run_id = self._run.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters to MLflow."""
        if self._run is None:
            return

        import mlflow

        # Flatten nested dicts
        flat_params = self._flatten_dict(params)
        mlflow.log_params(flat_params)

    def _flatten_dict(self, d: dict, parent_key: str = "", sep: str = ".") -> dict:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """Log a single metric."""
        if self._run is None:
            return

        import mlflow

        mlflow.log_metric(name.replace("/", "."), value, step=step)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log multiple metrics."""
        if self._run is None:
            return

        import mlflow

        # MLflow log_metrics doesn't support step, so use individual calls
        for name, value in metrics.items():
            mlflow.log_metric(name.replace("/", "."), value, step=step)

    def log_artifact(self, path: Path | str, name: str | None = None) -> None:
        """Log an artifact file."""
        if self._run is None:
            return

        import mlflow

        mlflow.log_artifact(str(path))

    def log_model(self, path: Path | str, name: str = "model") -> None:
        """Log a model file."""
        if self._run is None:
            return

        import mlflow

        mlflow.log_artifact(str(path), artifact_path=name)

    def set_status(self, status: str) -> None:
        """Set run status."""
        if self._run is None:
            return

        import mlflow

        if status == "failed":
            mlflow.end_run(status="FAILED")
        elif status == "completed":
            mlflow.end_run(status="FINISHED")

    def finish(self) -> None:
        """End MLflow run."""
        if self._run is not None:
            import mlflow

            mlflow.end_run()
            self._run = None

    @property
    def run_id(self) -> str | None:
        """Get MLflow run ID."""
        return self._run_id

    @property
    def run_url(self) -> str | None:
        """Get MLflow run URL."""
        if self._run is None or self._run_id is None:
            return None

        import mlflow

        tracking_uri = mlflow.get_tracking_uri()
        experiment_id = self._run.info.experiment_id
        return f"{tracking_uri}/#/experiments/{experiment_id}/runs/{self._run_id}"
