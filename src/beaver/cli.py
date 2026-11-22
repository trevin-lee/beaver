"""Beaver CLI - minimal YAML-based interface."""

import sys
from pathlib import Path


def main() -> int:
    """Main entry point for beaver CLI."""
    if len(sys.argv) < 2:
        print_usage()
        return 1

    # Parse command
    arg1 = sys.argv[1]

    if arg1 in ("-h", "--help", "help"):
        print_usage()
        return 0

    if arg1 in ("-v", "--version", "version"):
        from beaver import __version__

        print(f"beaver {__version__}")
        return 0

    # Commands that require a config file
    if arg1 in ("train", "predict", "export"):
        command = arg1
        if len(sys.argv) < 3:
            print(f"Error: {command} requires a config file")
            return 1
        config_path = Path(sys.argv[2])
    else:
        # Default to train if just config file is provided
        command = "train"
        config_path = Path(arg1)

    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1

    # Execute command
    if command == "train":
        return run_train(config_path)
    elif command == "predict":
        return run_predict(config_path)
    elif command == "export":
        return run_export(config_path)
    else:
        print(f"Unknown command: {command}")
        return 1


def print_usage() -> None:
    """Print CLI usage."""
    print("""
Beaver - Better Weaver for HEP ML Training

Usage:
    beaver <config.yaml>              Train model (default)
    beaver train <config.yaml>        Train model
    beaver predict <config.yaml>      Run inference
    beaver export <config.yaml>       Export to ONNX

Options:
    -h, --help      Show this help
    -v, --version   Show version

Examples:
    beaver config.yaml
    beaver train experiments/jet_tagging.yaml
    beaver export models/best_config.yaml
""")


def run_train(config_path: Path) -> int:
    """Run training."""
    from beaver.config import ConfigLoader
    from beaver.data import BeaverDataset
    from beaver.models import get_model
    from beaver.tracking import get_tracker
    from beaver.training import Trainer

    print(f"Loading config from {config_path}")
    config = ConfigLoader.from_yaml(config_path)

    # Initialize tracker
    tracker = get_tracker(config.tracking)
    experiment_name = config.tracking.experiment or config_path.stem
    tracker.init(
        project=config.tracking.project,
        name=experiment_name,
        tags=config.tracking.tags,
    )

    # Create model
    print(f"Creating model: {config.model.name}")
    model = get_model(config.model)

    # Create datasets
    data_paths = config.data_paths
    if not data_paths.get("train"):
        print("Error: train_path not specified in config")
        return 1

    print(f"Loading training data from {data_paths['train']}")
    train_dataset = BeaverDataset(
        data_config=config.data,
        file_pattern=data_paths["train"],
        for_training=True,
    )

    val_dataset = None
    if data_paths.get("val"):
        print(f"Loading validation data from {data_paths['val']}")
        val_dataset = BeaverDataset(
            data_config=config.data,
            file_pattern=data_paths["val"],
            for_training=True,
            shuffle=False,
        )

    # Create trainer and run
    trainer = Trainer(
        model=model,
        config=config.train,
        tracker=tracker,
    )

    print("Starting training...")
    trainer.fit(train_dataset, val_dataset)

    print("Training complete!")
    return 0


def run_predict(config_path: Path) -> int:
    """Run inference."""
    import torch
    from beaver.config import ConfigLoader
    from beaver.data import BeaverDataset, collate_fn
    from beaver.models import get_model
    from beaver.training.checkpoint import CheckpointManager
    from torch.utils.data import DataLoader

    print(f"Loading config from {config_path}")
    config = ConfigLoader.from_yaml(config_path)

    # Create model
    model = get_model(config.model)

    # Load checkpoint
    checkpoint_manager = CheckpointManager(config.train.checkpoint_dir)
    checkpoint_manager.load(model, load_best=True)
    model.eval()

    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Create test dataset
    data_paths = config.data_paths
    if not data_paths.get("test"):
        print("Error: test_path not specified in config")
        return 1

    test_dataset = BeaverDataset(
        data_config=config.data,
        file_pattern=data_paths["test"],
        for_training=False,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.train.batch_size,
        num_workers=config.train.num_workers,
        collate_fn=collate_fn,
    )

    # Run inference
    print("Running inference...")
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels, _ in test_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            x = list(inputs.values())[0]

            outputs = model(x)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels["_label_"].numpy())

    # Calculate accuracy
    import numpy as np

    accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
    print(f"Test accuracy: {accuracy:.4f}")

    return 0


def run_export(config_path: Path) -> int:
    """Export model to ONNX."""
    from beaver.config import ConfigLoader
    from beaver.export import OnnxExporter
    from beaver.models import get_model
    from beaver.training.checkpoint import CheckpointManager

    print(f"Loading config from {config_path}")
    config = ConfigLoader.from_yaml(config_path)

    # Create model
    model = get_model(config.model)

    # Load checkpoint
    checkpoint_manager = CheckpointManager(config.train.checkpoint_dir)
    checkpoint_manager.load(model, load_best=True)

    # Export
    exporter = OnnxExporter(model, config.data)
    output_path = Path(config.train.checkpoint_dir) / "model.onnx"

    print(f"Exporting to {output_path}")
    exporter.export(output_path)

    print("Export complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
