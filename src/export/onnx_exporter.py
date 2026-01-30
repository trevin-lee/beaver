"""ONNX model export."""

from pathlib import Path

import torch
import torch.nn as nn

from beaver.config.data_config import DataConfig


class OnnxExporter:
    """Export PyTorch models to ONNX format."""

    def __init__(self, model: nn.Module, data_config: DataConfig):
        """
        Initialize exporter.

        Args:
            model: Model to export
            data_config: Data configuration (for input shapes)
        """
        self.model = model
        self.data_config = data_config

    def export(
        self,
        output_path: str | Path,
        opset_version: int = 15,
        dynamic_batch: bool = True,
    ) -> Path:
        """
        Export model to ONNX.

        Args:
            output_path: Path to save ONNX model
            opset_version: ONNX opset version
            dynamic_batch: Whether to use dynamic batch size

        Returns:
            Path to exported model
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Set model to eval mode
        self.model.eval()
        self.model.cpu()

        # Create dummy inputs based on data config
        dummy_inputs = self._create_dummy_inputs()

        # Input/output names
        input_names = list(dummy_inputs.keys())
        output_names = ["logits"]

        # Dynamic axes for batch dimension
        dynamic_axes = None
        if dynamic_batch:
            dynamic_axes = {name: {0: "batch_size"} for name in input_names}
            dynamic_axes["logits"] = {0: "batch_size"}

        # Export
        with torch.no_grad():
            torch.onnx.export(
                self.model,
                tuple(dummy_inputs.values()),
                str(output_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
            )

        # Save preprocessing config alongside model
        preprocess_path = output_path.with_suffix(".json")
        self._save_preprocessing_config(preprocess_path)

        return output_path

    def _create_dummy_inputs(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        """Create dummy inputs for ONNX export."""
        inputs = {}

        for name, group in self.data_config.inputs.items():
            num_vars = len(group.variables)
            length = group.length
            inputs[name] = torch.randn(batch_size, num_vars, length)

        return inputs

    def _save_preprocessing_config(self, path: Path) -> None:
        """Save preprocessing configuration for inference."""
        import json

        config = {
            "inputs": {},
            "num_classes": self.data_config.num_classes,
        }

        for name, group in self.data_config.inputs.items():
            config["inputs"][name] = {
                "variables": [
                    {
                        "name": var.name,
                        "center": var.center,
                        "scale": var.scale,
                        "min": var.min,
                        "max": var.max,
                        "pad_value": var.pad_value,
                    }
                    for var in group.variables
                ],
                "length": group.length,
                "pad_mode": group.pad_mode,
            }

        with open(path, "w") as f:
            json.dump(config, f, indent=2)


def verify_onnx(onnx_path: str | Path) -> bool:
    """
    Verify ONNX model.

    Args:
        onnx_path: Path to ONNX model

    Returns:
        True if model is valid
    """
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        return True
    except Exception as e:
        print(f"ONNX verification failed: {e}")
        return False
