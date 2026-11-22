"""Pytest fixtures for beaver tests."""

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


# --------------------------------------------------------------------------- synthetic jets

import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def make_toy_jets(n: int, seed: int) -> ak.Array:
    """Two-class toy jets: class 1 ("top") has more, wider-spread constituents."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    counts = np.where(label == 1, rng.integers(20, 90, n), rng.integers(5, 50, n))
    total = counts.sum()
    spread = np.repeat(np.where(label == 1, 0.35, 0.12), counts)
    pt = rng.exponential(20.0, total).astype(np.float32) + 0.5
    eta = rng.normal(0.3, spread).astype(np.float32)
    phi = rng.normal(0.1, spread).astype(np.float32)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e = np.sqrt(px**2 + py**2 + pz**2).astype(np.float32)

    def jag(x):
        return ak.unflatten(ak.Array(x.astype(np.float32)), counts)

    return ak.Array(
        {
            "part_px": jag(px),
            "part_py": jag(py),
            "part_pz": jag(pz),
            "part_energy": jag(e),
            "jet_label": label.astype(np.int8),
        }
    )


@pytest.fixture(scope="session")
def toy_files(tmp_path_factory) -> dict[str, list[str]]:
    """Parquet files shaped like TopLandscape-prep (small row groups to exercise partial reads)."""
    root = tmp_path_factory.mktemp("toy")
    out: dict[str, list[str]] = {}
    for split, nfiles, n in (("train", 3, 1200), ("val", 1, 600)):
        out[split] = []
        for i in range(nfiles):
            p = root / f"{split}_{i}.parquet"
            ak.to_parquet(make_toy_jets(n, seed=hash((split, i)) % 2**31), p, row_group_size=100)
            out[split].append(str(p))
    return out


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    return EXAMPLES


@pytest.fixture(scope="session")
def top_data_config():
    from beaver.config.data_config import DataConfig

    return DataConfig.from_yaml(EXAMPLES / "top_landscape" / "data.yaml")
