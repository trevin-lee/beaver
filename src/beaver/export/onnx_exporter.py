"""ONNX export following weaver conventions.

Inputs are named after data groups with dynamic axes ``N`` (batch) and ``n_<group>``
(sequence length); the output ``softmax`` holds class probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from beaver.config.data_config import DataConfig


class _Positional(nn.Module):
    def __init__(self, model: nn.Module, args: list[str]):
        super().__init__()
        self.model = model
        self.args = args

    def forward(self, *tensors):
        return self.model(**dict(zip(self.args, tensors, strict=True)))


class OnnxExporter:
    def __init__(self, model: nn.Module, data_config: DataConfig, input_map: dict[str, str]):
        """``model`` should be built with ``for_inference=True`` (softmax output, no trimming)."""
        self.model = model
        self.data_config = data_config
        self.input_map = dict(input_map)

    def dummy_inputs(self, batch_size: int = 2, length: int | None = None) -> list[torch.Tensor]:
        tensors = []
        for grp in self.input_map.values():
            g = self.data_config.inputs[grp]
            shape = (batch_size, len(g.variables)) + (
                () if g.length is None else (length or g.length,)
            )
            t = torch.rand(shape) + 0.1
            if grp.endswith("mask"):
                t = torch.ones(shape)
            tensors.append(t)
        return tensors

    def export(self, output_path: str | Path, opset_version: int = 17) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        wrapper = _Positional(self.model.eval().cpu(), list(self.input_map)).eval()
        names = list(self.input_map.values())
        dynamic_axes = {"softmax": {0: "N"}}
        for grp in names:
            dynamic_axes[grp] = (
                {0: "N"} if self.data_config.inputs[grp].length is None else {0: "N", 2: f"n_{grp}"}
            )
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                tuple(self.dummy_inputs()),
                str(output_path),
                input_names=names,
                output_names=["softmax"],
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                dynamo=False,
            )
        self.save_preprocess_json(output_path.with_suffix(".json"))
        return output_path

    def save_preprocess_json(self, path: Path) -> None:
        cfg = {
            "input_names": list(self.input_map.values()),
            "output_names": [f"softmax_{c}" for c in self.data_config.class_names],
        }
        for grp in cfg["input_names"]:
            g = self.data_config.inputs[grp]
            cfg[grp] = {
                "var_names": g.variable_names,
                "var_length": g.length,
                "pad_mode": g.pad_mode,
                "var_infos": {
                    v.name: {
                        "median": 0.0 if v.center is None else v.center,
                        "norm_factor": 1.0 if v.center is None else v.scale,
                        "replace_inf_value": 0,
                        "lower_bound": -1e32 if v.center is None else v.min,
                        "upper_bound": 1e32 if v.center is None else v.max,
                        "pad": v.pad_value,
                    }
                    for v in g.variables
                },
            }
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
