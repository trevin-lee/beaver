"""Pytest fixtures for beaver tests."""

import tempfile
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def tmp_config_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for test configs."""
    return tmp_path


@pytest.fixture
def sample_data_config() -> dict:
    """Sample data configuration for testing."""
    return {
        "treename": "Events",
        "selection": "jet_pt > 200",
        "inputs": {
            "pf_features": {
                "length": 50,
                "pad_mode": "constant",
                "vars": [
                    ["pfcand_ptrel", 0.0, 1.0, -5, 5, 0],
                    ["pfcand_etarel", 0.0, 1.0, -5, 5, 0],
                ],
            }
        },
        "labels": {
            "type": "simple",
            "value": ["label_QCD", "label_Hbb"],
        },
    }


@pytest.fixture
def sample_train_config(tmp_config_dir: Path, sample_data_config: dict) -> Path:
    """Create a sample training config file."""
    # Write data config
    data_config_path = tmp_config_dir / "data_config.yaml"
    with open(data_config_path, "w") as f:
        yaml.dump(sample_data_config, f)

    # Write main config
    config = {
        "train": {
            "epochs": 1,
            "batch_size": 32,
            "learning_rate": 0.001,
            "checkpoint_dir": str(tmp_config_dir / "checkpoints"),
        },
        "data": {
            "config": str(data_config_path),
            "train_path": "/data/train/*.root",
        },
        "model": {
            "name": "particle_transformer",
            "num_classes": 2,
            "params": {
                "input_dim": 2,
                "embed_dims": [32, 64, 32],
                "num_heads": 2,
                "num_layers": 2,
            },
        },
        "tracking": {
            "backend": "none",
            "project": "test-project",
        },
    }

    config_path = tmp_config_dir / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path


@pytest.fixture
def clearml_test_config(tmp_config_dir: Path, sample_data_config: dict) -> Path:
    """Create a config for ClearML integration testing."""
    # Write data config
    data_config_path = tmp_config_dir / "data_config.yaml"
    with open(data_config_path, "w") as f:
        yaml.dump(sample_data_config, f)

    # Write main config with ClearML tracking
    config = {
        "train": {
            "epochs": 1,
            "batch_size": 32,
            "learning_rate": 0.001,
            "checkpoint_dir": "/workspace/checkpoints",
        },
        "data": {
            "config": "./data_config.yaml",  # Relative path for remote execution
            "train_path": "/data/test/*.root",
        },
        "model": {
            "name": "particle_transformer",
            "num_classes": 2,
            "params": {
                "input_dim": 2,
                "embed_dims": [32, 64, 32],
                "num_heads": 2,
                "num_layers": 2,
            },
        },
        "tracking": {
            "backend": "clearml",
            "project": "beaver-ci-tests",
            "experiment": "integration-test",
            "tags": ["ci", "integration-test"],
            "clearml_queue": "default",
        },
    }

    config_path = tmp_config_dir / "clearml_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path
