"""Data configuration - compatible with weaver YAML format."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class VarTransform(BaseModel):
    """Transform parameters for a single variable."""

    name: str
    center: float | None = None
    scale: float = 1.0
    min: float = -5.0
    max: float = 5.0
    pad_value: float = 0.0

    @classmethod
    def from_weaver_list(cls, var_def: list | str) -> "VarTransform":
        """Parse weaver format: [name, center, scale, min, max, pad_value] or just name."""
        if isinstance(var_def, str):
            return cls(name=var_def)

        name = var_def[0]
        params: dict = {}

        if len(var_def) > 1 and var_def[1] is not None:
            params["center"] = float(var_def[1])
        if len(var_def) > 2 and var_def[2] is not None:
            params["scale"] = float(var_def[2])
        if len(var_def) > 3 and var_def[3] is not None:
            params["min"] = float(var_def[3])
        if len(var_def) > 4 and var_def[4] is not None:
            params["max"] = float(var_def[4])
        if len(var_def) > 5 and var_def[5] is not None:
            params["pad_value"] = float(var_def[5])

        return cls(name=name, **params)


class InputGroup(BaseModel):
    """Configuration for an input feature group."""

    length: int
    pad_mode: Literal["constant", "wrap"] = "constant"
    variables: list[VarTransform]

    @classmethod
    def from_weaver(cls, config: dict) -> "InputGroup":
        """Parse weaver input group format."""
        variables = [VarTransform.from_weaver_list(v) for v in config["vars"]]
        return cls(
            length=config["length"],
            pad_mode=config.get("pad_mode", "constant"),
            variables=variables,
        )

    @property
    def variable_names(self) -> list[str]:
        """Get list of variable names."""
        return [v.name for v in self.variables]


class LabelConfig(BaseModel):
    """Label configuration."""

    type: Literal["simple", "custom"] = "simple"
    value: list[str] | dict[str, str]


class WeightConfig(BaseModel):
    """Reweighting configuration."""

    use_precomputed_weights: bool = False
    weight_branches: list[str] | None = None
    reweight_method: str = "flat"
    reweight_vars: dict[str, list[float]] = Field(default_factory=dict)
    reweight_classes: list[str] = Field(default_factory=list)
    class_weights: list[float] | None = None
    reweight_threshold: float = 10.0


class DataConfig(BaseModel):
    """
    Data configuration - compatible with weaver YAML format.

    Can load existing weaver data configs directly.
    """

    # File paths
    treename: str | None = None

    # Selection
    selection: str | None = None
    test_time_selection: str | None = None

    # Derived variables
    new_variables: dict[str, str] = Field(default_factory=dict)

    # Input feature groups
    inputs: dict[str, InputGroup] = Field(default_factory=dict)

    # Labels
    labels: LabelConfig

    # Observers (saved to output, not used in training)
    observers: list[str] = Field(default_factory=list)

    # Monitor variables (logged during training)
    monitor_variables: list[str] = Field(default_factory=list)

    # Weights
    weights: WeightConfig | None = None

    @classmethod
    def from_yaml(cls, path: Path | str) -> "DataConfig":
        """Load from YAML file (weaver-compatible)."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_weaver_dict(raw)

    @classmethod
    def from_weaver_dict(cls, raw: dict) -> "DataConfig":
        """Parse weaver-format config dict."""
        # Parse inputs
        inputs = {}
        for name, config in raw.get("inputs", {}).items():
            inputs[name] = InputGroup.from_weaver(config)

        # Parse labels
        labels_raw = raw.get("labels", {})
        labels = LabelConfig(
            type=labels_raw.get("type", "simple"),
            value=labels_raw.get("value", []),
        )

        # Parse weights
        weights = None
        if "weights" in raw and raw["weights"]:
            weights = WeightConfig(**raw["weights"])

        return cls(
            treename=raw.get("treename"),
            selection=raw.get("selection"),
            test_time_selection=raw.get("test_time_selection"),
            new_variables=raw.get("new_variables", {}),
            inputs=inputs,
            labels=labels,
            observers=raw.get("observers", []),
            monitor_variables=raw.get("monitor_variables", []),
            weights=weights,
        )

    @property
    def input_names(self) -> list[str]:
        """Get list of input group names."""
        return list(self.inputs.keys())

    @property
    def label_names(self) -> list[str]:
        """Get list of label names."""
        if self.labels.type == "simple":
            return ["_label_"]
        return list(self.labels.value.keys())

    @property
    def num_classes(self) -> int:
        """Get number of classes."""
        if self.labels.type == "simple":
            return len(self.labels.value)
        return len(self.labels.value)

    def get_input_shapes(self) -> dict[str, tuple[int, int]]:
        """Get shapes for each input group: {name: (num_vars, length)}."""
        return {name: (len(group.variables), group.length) for name, group in self.inputs.items()}

    def get_load_branches(self, for_training: bool = True) -> set[str]:
        """Get list of branches to load from files."""
        branches: set[str] = set()

        # Input variables
        for group in self.inputs.values():
            for var in group.variables:
                branches.add(var.name)

        # New variables dependencies
        for expr in self.new_variables.values():
            branches.update(self._extract_vars(expr))

        # Labels
        if self.labels.type == "simple":
            if isinstance(self.labels.value, list):
                branches.update(self.labels.value)
        else:
            for expr in self.labels.value.values():
                branches.update(self._extract_vars(expr))

        # Selection
        selection = self.selection if for_training else self.test_time_selection
        if selection:
            branches.update(self._extract_vars(selection))

        # Observers (only for inference)
        if not for_training:
            branches.update(self.observers)

        # Monitor variables
        branches.update(self.monitor_variables)

        # Weights
        if for_training and self.weights:
            if self.weights.use_precomputed_weights and self.weights.weight_branches:
                branches.update(self.weights.weight_branches)
            else:
                branches.update(self.weights.reweight_classes)
                branches.update(self.weights.reweight_vars.keys())

        # Remove computed variables from load list
        branches -= set(self.new_variables.keys())

        return branches

    def _extract_vars(self, expr: str) -> set[str]:
        """Extract variable names from expression."""
        # Match word characters that look like variable names
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", expr)
        # Filter out Python keywords and common functions
        keywords = {
            "and",
            "or",
            "not",
            "True",
            "False",
            "None",
            "abs",
            "min",
            "max",
            "sum",
            "len",
            "np",
            "ak",
            "numpy",
            "awkward",
            "sqrt",
            "log",
            "exp",
            "sin",
            "cos",
            "tan",
        }
        return {t for t in tokens if t not in keywords}
