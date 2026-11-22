"""Tests for tracking backends."""

from pathlib import Path

import pytest

from beaver.config.tracking_config import TrackingConfig
from beaver.tracking import NullTracker, get_tracker


class TestNullTracker:
    """Tests for NullTracker (no-op tracking)."""

    def test_init(self) -> None:
        """Test NullTracker initialization."""
        tracker = NullTracker()
        tracker.init(project="test", name="test-run")

        # Should not raise
        assert tracker.run_id is None

    def test_log_params(self) -> None:
        """Test logging params does nothing."""
        tracker = NullTracker()
        tracker.init(project="test", name="test-run")
        tracker.log_params({"lr": 0.001, "batch_size": 32})

        # Should not raise

    def test_log_metrics(self) -> None:
        """Test logging metrics does nothing."""
        tracker = NullTracker()
        tracker.init(project="test", name="test-run")
        tracker.log_metrics({"loss": 0.5, "accuracy": 0.9}, step=1)

        # Should not raise

    def test_log_metric(self) -> None:
        """Test logging single metric does nothing."""
        tracker = NullTracker()
        tracker.init(project="test", name="test-run")
        tracker.log_metric("loss", 0.5, step=1)

        # Should not raise

    def test_finish(self) -> None:
        """Test finish does nothing."""
        tracker = NullTracker()
        tracker.init(project="test", name="test-run")
        tracker.finish()

        # Should not raise


class TestGetTracker:
    """Tests for get_tracker factory function."""

    def test_get_null_tracker(self) -> None:
        """Test getting NullTracker with 'none' backend."""
        config = TrackingConfig(backend="none")
        tracker = get_tracker(config)

        assert isinstance(tracker, NullTracker)

    def test_get_clearml_tracker(self) -> None:
        """Test getting ClearMLTracker with 'clearml' backend."""
        from beaver.tracking import ClearMLTracker

        config = TrackingConfig(backend="clearml")
        tracker = get_tracker(config)

        assert isinstance(tracker, ClearMLTracker)

    def test_get_mlflow_tracker(self) -> None:
        """Test getting MLflowTracker with 'mlflow' backend."""
        from beaver.tracking import MLflowTracker

        config = TrackingConfig(backend="mlflow")
        tracker = get_tracker(config)

        assert isinstance(tracker, MLflowTracker)

    def test_invalid_backend(self) -> None:
        """Test that invalid backend raises error."""
        config = TrackingConfig(backend="invalid")

        with pytest.raises(ValueError, match="Unknown tracking backend"):
            get_tracker(config)


class TestTrackerInterface:
    """Tests to verify all trackers implement the same interface."""

    @pytest.fixture(params=["none", "clearml", "mlflow"])
    def tracker(self, request):
        """Get a tracker instance for each backend."""
        config = TrackingConfig(backend=request.param)
        return get_tracker(config)

    def test_has_init(self, tracker) -> None:
        """Test tracker has init method."""
        assert hasattr(tracker, "init")
        assert callable(tracker.init)

    def test_has_log_params(self, tracker) -> None:
        """Test tracker has log_params method."""
        assert hasattr(tracker, "log_params")
        assert callable(tracker.log_params)

    def test_has_log_metrics(self, tracker) -> None:
        """Test tracker has log_metrics method."""
        assert hasattr(tracker, "log_metrics")
        assert callable(tracker.log_metrics)

    def test_has_log_metric(self, tracker) -> None:
        """Test tracker has log_metric method."""
        assert hasattr(tracker, "log_metric")
        assert callable(tracker.log_metric)

    def test_has_log_artifact(self, tracker) -> None:
        """Test tracker has log_artifact method."""
        assert hasattr(tracker, "log_artifact")
        assert callable(tracker.log_artifact)

    def test_has_finish(self, tracker) -> None:
        """Test tracker has finish method."""
        assert hasattr(tracker, "finish")
        assert callable(tracker.finish)

    def test_has_run_id(self, tracker) -> None:
        """Test tracker has run_id property."""
        assert hasattr(tracker, "run_id")
