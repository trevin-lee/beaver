"""Tests for configuration loading."""

from pathlib import Path

import pytest
import yaml

from beaver.config import ConfigLoader
from beaver.config.data_config import DataConfig
from beaver.config.model_config import ModelConfig
from beaver.config.train_config import TrainConfig
from beaver.config.tracking_config import TrackingConfig


class TestConfigLoader:
    """Tests for ConfigLoader."""

    def test_load_valid_config(self, sample_train_config: Path) -> None:
        """Test loading a valid configuration file."""
        config = ConfigLoader.from_yaml(sample_train_config)

        assert config.train is not None
        assert config.model is not None
        assert config.data is not None
        assert config.tracking is not None

    def test_train_config_values(self, sample_train_config: Path) -> None:
        """Test that train config values are loaded correctly."""
        config = ConfigLoader.from_yaml(sample_train_config)

        assert config.train.epochs == 1
        assert config.train.batch_size == 32
        assert config.train.learning_rate == 0.001

    def test_model_config_values(self, sample_train_config: Path) -> None:
        """Test that model config values are loaded correctly."""
        config = ConfigLoader.from_yaml(sample_train_config)

        assert config.model.name == "particle_transformer"
        assert config.model.num_classes == 2
        assert config.model.params["input_dim"] == 2

    def test_tracking_config_values(self, sample_train_config: Path) -> None:
        """Test that tracking config values are loaded correctly."""
        config = ConfigLoader.from_yaml(sample_train_config)

        assert config.tracking.backend == "none"
        assert config.tracking.project == "test-project"

    def test_data_paths(self, sample_train_config: Path) -> None:
        """Test that data paths are extracted correctly."""
        config = ConfigLoader.from_yaml(sample_train_config)

        assert config.data_paths["train"] == "/data/train/*.root"
        assert config.data_paths["val"] is None
        assert config.data_paths["test"] is None

    def test_config_to_dict(self, sample_train_config: Path) -> None:
        """Test exporting config as dictionary."""
        config = ConfigLoader.from_yaml(sample_train_config)
        config_dict = config.to_dict()

        assert "train" in config_dict
        assert "model" in config_dict
        assert "data" in config_dict
        assert "tracking" in config_dict

    def test_missing_config_file(self) -> None:
        """Test that missing config file raises error."""
        with pytest.raises(FileNotFoundError):
            ConfigLoader.from_yaml("/nonexistent/config.yaml")

    def test_missing_model_config(self, tmp_path: Path) -> None:
        """Test that missing model config raises error."""
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"train": {"epochs": 1}}, f)

        config = ConfigLoader.from_yaml(config_path)
        with pytest.raises(ValueError, match="Model configuration is required"):
            _ = config.model


class TestTrainConfig:
    """Tests for TrainConfig defaults."""

    def test_default_values(self) -> None:
        """Test default training config values."""
        config = TrainConfig()

        assert config.epochs == 100
        assert config.batch_size == 512
        assert config.optimizer == "adamw"
        assert config.mixed_precision is True

    def test_custom_values(self) -> None:
        """Test custom training config values."""
        config = TrainConfig(
            epochs=50,
            batch_size=256,
            learning_rate=0.0001,
        )

        assert config.epochs == 50
        assert config.batch_size == 256
        assert config.learning_rate == 0.0001


class TestTrackingConfig:
    """Tests for TrackingConfig."""

    def test_default_backend(self) -> None:
        """Test default tracking backend is ClearML."""
        config = TrackingConfig()
        assert config.backend == "clearml"

    def test_clearml_queue(self) -> None:
        """Test ClearML queue configuration."""
        config = TrackingConfig(
            backend="clearml",
            clearml_queue="gpu-queue",
        )

        assert config.clearml_queue == "gpu-queue"


class TestModelConfig:
    """Tests for ModelConfig."""

    def test_valid_model(self) -> None:
        """Test valid model configuration."""
        config = ModelConfig(
            name="particle_transformer",
            num_classes=10,
            params={"input_dim": 7},
        )

        assert config.name == "particle_transformer"
        assert config.num_classes == 10
        assert config.params["input_dim"] == 7

    def test_default_params(self) -> None:
        """Test default empty params."""
        config = ModelConfig(name="mlp", num_classes=2)
        assert config.params == {}
