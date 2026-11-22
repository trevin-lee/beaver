"""Null tracker for when tracking is disabled."""

from pathlib import Path
from typing import Any

from .tracker import Tracker


class NullTracker(Tracker):
    """No-op tracker that does nothing. Used when tracking is disabled."""

    def init(self, project: str, name: str, tags: list[str] | None = None) -> None:
        """No-op."""
        pass

    def log_params(self, params: dict[str, Any]) -> None:
        """No-op."""
        pass

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """No-op."""
        pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """No-op."""
        pass

    def log_artifact(self, path: Path | str, name: str | None = None) -> None:
        """No-op."""
        pass

    def log_model(self, path: Path | str, name: str = "model") -> None:
        """No-op."""
        pass

    def set_status(self, status: str) -> None:
        """No-op."""
        pass

    def finish(self) -> None:
        """No-op."""
        pass

    @property
    def run_id(self) -> str | None:
        """No run ID."""
        return None

    @property
    def run_url(self) -> str | None:
        """No run URL."""
        return None
