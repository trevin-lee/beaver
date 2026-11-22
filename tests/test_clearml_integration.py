"""ClearML integration tests.

These tests verify that beaver can successfully create and enqueue
tasks on the ClearML cluster. They require ClearML credentials to be
configured in the environment.

Required environment variables:
    CLEARML_API_ACCESS_KEY: ClearML API access key
    CLEARML_API_SECRET_KEY: ClearML API secret key
    CLEARML_API_HOST: ClearML API server URL

Optional environment variables:
    CLEARML_TEST_QUEUE: Queue to enqueue tasks to (default: "default")
    BEAVER_CI_DATA_PATH: Path to CI test data (default: "/data/JetClass/ci")
"""

import os
import time
from pathlib import Path

import pytest
import yaml

# CI test data path - small subset of JetClass for quick testing
CI_DATA_PATH = os.environ.get("BEAVER_CI_DATA_PATH", "/data/JetClass/ci")

# Skip all tests in this module if ClearML is not configured
pytestmark = pytest.mark.skipif(
    not os.environ.get("CLEARML_API_ACCESS_KEY"),
    reason="ClearML credentials not configured",
)


class TestClearMLConnection:
    """Tests for basic ClearML connectivity."""

    def test_clearml_task_init(self) -> None:
        """Test that ClearML tracker can initialize a task."""
        from beaver.config.tracking_config import TrackingConfig
        from beaver.tracking import ClearMLTracker

        tracker = ClearMLTracker(TrackingConfig(backend="clearml"))
        tracker.init(
            project="beaver-ci-tests",
            name="unit-test-task-init",
            tags=["ci", "unit-test"],
        )

        assert tracker.run_id is not None
        assert tracker.run_url is not None

        # Clean up
        tracker.finish()

    def test_clearml_log_metrics(self) -> None:
        """Test logging metrics to ClearML."""
        from beaver.config.tracking_config import TrackingConfig
        from beaver.tracking import ClearMLTracker

        tracker = ClearMLTracker(TrackingConfig(backend="clearml"))
        tracker.init(
            project="beaver-ci-tests",
            name="unit-test-log-metrics",
            tags=["ci", "unit-test"],
        )

        # Log some metrics
        for step in range(5):
            tracker.log_metrics(
                {
                    "train/loss": 1.0 - step * 0.1,
                    "train/accuracy": step * 0.1,
                },
                step=step,
            )

        assert tracker.run_id is not None
        tracker.finish()


class TestDistributedTrainingIntegration:
    """Tests for launching distributed training jobs on the cluster."""

    @pytest.fixture
    def particle_transformer_config(self, tmp_path: Path) -> Path:
        """Create a particle transformer config for CI testing.

        Uses minimal settings for fast execution:
        - 1 epoch only
        - Small batch size
        - 2 GPUs
        - CI test data subset
        """
        # Data config for particle transformer
        data_config = {
            "treename": "Events",
            "selection": "jet_pt > 200 && jet_pt < 2500 && abs(jet_eta) < 2.0",
            "new_variables": {
                "pfcand_ptrel": "pfcand_pt / jet_pt",
                "pfcand_etarel": "pfcand_eta - jet_eta",
                "pfcand_phirel": "pfcand_phi - jet_phi",
            },
            "inputs": {
                "pf_features": {
                    "length": 100,
                    "pad_mode": "constant",
                    "vars": [
                        ["pfcand_ptrel", 0.0, 1.0, -5, 5, 0],
                        ["pfcand_etarel", 0.0, 1.0, -5, 5, 0],
                        ["pfcand_phirel", 0.0, 1.0, -5, 5, 0],
                        ["pfcand_charge", None],
                    ],
                },
                "pf_vectors": {
                    "length": 100,
                    "vars": [
                        ["pfcand_px", None],
                        ["pfcand_py", None],
                        ["pfcand_pz", None],
                        ["pfcand_e", None],
                    ],
                },
            },
            "labels": {
                "type": "simple",
                "value": [
                    "label_QCD",
                    "label_Hbb",
                    "label_Hcc",
                    "label_Hgg",
                    "label_H4q",
                    "label_Hqql",
                    "label_Zqq",
                    "label_Wqq",
                    "label_Tbqq",
                    "label_Tbl",
                ],
            },
            "observers": ["jet_pt", "jet_eta", "jet_phi", "jet_mass"],
        }

        data_config_path = tmp_path / "data_config.yaml"
        with open(data_config_path, "w") as f:
            yaml.dump(data_config, f)

        # Main config optimized for fast CI execution
        config = {
            "train": {
                # Minimal training for CI - just verify it runs
                "epochs": 1,
                "batch_size": 256,
                "learning_rate": 0.001,
                "optimizer": "adamw",
                "scheduler": "cosine",
                "warmup_ratio": 0.0,  # No warmup for 1 epoch
                "mixed_precision": True,
                "gradient_clip": 1.0,
                "num_workers": 2,
                "checkpoint_dir": "/workspace/checkpoints",
                "save_every": 1,
                "log_every": 10,
                # 2-GPU distributed training
                "num_gpus": 2,
                "num_nodes": 1,
            },
            "data": {
                "config": "data_config.yaml",
                # Use CI test data subset
                "train_path": f"{CI_DATA_PATH}/train/*.root",
                "val_path": f"{CI_DATA_PATH}/val/*.root",
            },
            "model": {
                "name": "particle_transformer",
                "num_classes": 10,
                "params": {
                    "input_dim": 4,
                    # Smaller model for faster CI
                    "embed_dims": [64, 128, 64],
                    "pair_embed_dims": [32, 32, 32],
                    "num_heads": 4,
                    "num_layers": 4,
                    "num_cls_layers": 1,
                    "dropout": 0.1,
                },
            },
            "tracking": {
                "backend": "clearml",
                "project": "beaver-ci-tests",
                "experiment": "ci-particle-transformer",
                "tags": ["ci", "integration-test", "distributed", "2-gpu"],
            },
        }

        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        return config_path

    def test_enqueue_distributed_training(self, particle_transformer_config: Path) -> None:
        """
        Test enqueuing a 2-GPU distributed training job to the cluster.

        This creates a ClearML task that runs particle transformer training
        with 2 GPUs for 1 epoch using the CI test data subset.
        """
        from clearml import Task

        from beaver.config import ConfigLoader

        # Load the config
        config = ConfigLoader.from_yaml(particle_transformer_config)

        # Create task name with timestamp
        task_name = f"ci-particle-transformer-{int(time.time())}"

        # Create a draft task
        task = Task.create(
            project_name="beaver-ci-tests",
            task_name=task_name,
            task_type=Task.TaskTypes.training,
            tags=["ci", "integration-test", "distributed", "2-gpu", "automated"],
        )

        # Connect the configuration as hyperparameters
        task.connect(config.to_dict(), name="beaver_config")

        # Set the Docker image for execution
        task.set_base_docker(
            docker_image="gitlab-registry.nrp-nautilus.io/cms-ml/model-dev:latest",
            docker_arguments="--shm-size=16g --ipc=host",
        )

        # Set the script to run
        task.set_script(
            repository="https://gitlab.nrp-nautilus.io/cms-ml/model-dev.git",
            branch="main",
            working_dir=".",
            entry_point="beaver/src/cli.py",
        )

        # Set resource requirements
        task.set_parameter("General/num_gpus", 2)
        task.set_parameter("General/gpu_count", 2)

        # Upload config files as artifacts
        task.upload_artifact(
            name="config.yaml",
            artifact_object=str(particle_transformer_config),
        )
        task.upload_artifact(
            name="data_config.yaml",
            artifact_object=str(particle_transformer_config.parent / "data_config.yaml"),
        )

        # Get task ID
        task_id = task.id
        assert task_id is not None

        # Enqueue to the test queue
        queue_name = os.environ.get("CLEARML_TEST_QUEUE", "default")
        Task.enqueue(task, queue_name=queue_name)

        print(f"\n{'='*60}")
        print(f"CI Integration Test - Distributed Training Task")
        print(f"{'='*60}")
        print(f"Task ID: {task_id}")
        print(f"Task Name: {task_name}")
        print(f"Queue: {queue_name}")
        print(f"GPUs: 2")
        print(f"Epochs: 1")
        print(f"Data Path: {CI_DATA_PATH}")
        print(f"Model: Particle Transformer (small)")
        print(f"URL: {task.get_output_log_web_page()}")
        print(f"{'='*60}\n")

        # Verify task is in queue
        assert task.status in ("pending", "queued", "in_progress", "created")

    def test_config_loader_with_ci_paths(
        self, particle_transformer_config: Path
    ) -> None:
        """Test that ConfigLoader correctly loads CI data paths."""
        from beaver.config import ConfigLoader

        config = ConfigLoader.from_yaml(particle_transformer_config)

        # Verify CI data paths
        assert CI_DATA_PATH in config.data_paths["train"]
        assert CI_DATA_PATH in config.data_paths["val"]

        # Verify minimal training settings
        assert config.train.epochs == 1
        assert config.train.num_gpus == 2


class TestClearMLTaskManagement:
    """Tests for ClearML task management."""

    def test_task_with_docker_config(self) -> None:
        """Test creating a task with Docker configuration."""
        from clearml import Task

        task = Task.create(
            project_name="beaver-ci-tests",
            task_name=f"docker-config-test-{int(time.time())}",
            task_type=Task.TaskTypes.training,
            tags=["ci", "docker-test"],
        )

        # Set Docker image
        task.set_base_docker(
            docker_image="gitlab-registry.nrp-nautilus.io/cms-ml/model-dev:latest",
            docker_arguments="--shm-size=8g",
        )

        assert task.id is not None

        # Mark as completed without running
        task.mark_completed()
