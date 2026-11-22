"""Data configuration, compatible with weaver data YAML files."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class VarTransform(BaseModel):
    """Standardisation of one input variable: ``clip((x - center) * scale, min, max)``.

    ``center=None`` means no transformation; ``center="auto"`` is computed from data.
    """

    name: str
    center: float | Literal["auto"] | None = None
    scale: float = 1.0
    min: float = -5.0
    max: float = 5.0
    pad_value: float = 0.0

    @classmethod
    def from_weaver(cls, var_def: list | str, auto: bool = False) -> VarTransform:
        """Parse ``[name, center, scale, min, max, pad_value]`` or a bare name."""
        if isinstance(var_def, str):
            var_def = [var_def]
        name, *rest = var_def
        rest = list(rest) + [None] * (5 - len(rest))
        center, scale, vmin, vmax, pad = rest[:5]
        # weaver: a bare name / missing center means "auto" under preprocess.method=auto
        if center is None and auto and len(var_def) == 1:
            center = "auto"
        params: dict = {
            "name": name,
            "center": center if center in (None, "auto") else float(center),
        }
        if scale is not None:
            params["scale"] = float(scale)
        if vmin is not None:
            params["min"] = float(vmin)
        if vmax is not None:
            params["max"] = float(vmax)
        if pad is not None:
            params["pad_value"] = float(pad)
        return cls(**params)


class InputGroup(BaseModel):
    """An input tensor: variables stacked to (num_vars, length); ``length=None`` for per-jet scalars."""

    length: int | None = None
    pad_mode: Literal["constant", "wrap"] = "constant"
    variables: list[VarTransform]

    @property
    def variable_names(self) -> list[str]:
        return [v.name for v in self.variables]


class LabelConfig(BaseModel):
    """Labels.

    - ``simple``: ``value`` is a list of one-hot columns; the label is their argmax.
    - ``index``: ``value`` is one integer column holding the class index; ``names`` lists classes.
    - ``custom``: ``value`` maps output names to expressions (regression/extra targets).
    """

    type: Literal["simple", "index", "custom"] = "simple"
    value: list[str] | str | dict[str, str]
    names: list[str] | None = None


class PreprocessConfig(BaseModel):
    method: Literal["manual", "auto"] = "manual"
    data_fraction: float = 0.1
    max_events: int = 1_000_000


class DataConfig(BaseModel):
    """Weaver-compatible data configuration."""

    treename: str | None = None
    selection: str | None = None
    test_time_selection: str | None = None
    new_variables: dict[str, str] = Field(default_factory=dict)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    inputs: dict[str, InputGroup] = Field(default_factory=dict)
    labels: LabelConfig
    observers: list[str] = Field(default_factory=list)
    monitor_variables: list[str] = Field(default_factory=list)
    weights: dict | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_yaml(cls, path: Path | str) -> DataConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_weaver_dict(raw)

    @classmethod
    def from_weaver_dict(cls, raw: dict) -> DataConfig:
        preprocess = PreprocessConfig(**(raw.get("preprocess") or {}))
        auto = preprocess.method == "auto"
        inputs = {}
        for name, grp in (raw.get("inputs") or {}).items():
            inputs[name] = InputGroup(
                length=grp.get("length"),
                pad_mode=grp.get("pad_mode", "constant"),
                variables=[VarTransform.from_weaver(v, auto=auto) for v in grp["vars"]],
            )
        labels_raw = raw.get("labels") or {}
        if raw.get("weights"):
            warnings.warn(
                "data config 'weights' (reweighting) is not implemented yet; ignored", stacklevel=2
            )
        return cls(
            treename=raw.get("treename"),
            selection=raw.get("selection") or None,
            test_time_selection=raw.get("test_time_selection") or None,
            new_variables=raw.get("new_variables") or {},
            preprocess=preprocess,
            inputs=inputs,
            labels=LabelConfig(
                type=labels_raw.get("type", "simple"),
                value=labels_raw.get("value", []),
                names=labels_raw.get("names"),
            ),
            observers=raw.get("observers") or [],
            monitor_variables=raw.get("monitor_variables") or [],
            weights=raw.get("weights") or None,
        )

    # --------------------------------------------------------------- properties
    @property
    def input_names(self) -> list[str]:
        return list(self.inputs)

    @property
    def class_names(self) -> list[str]:
        lab = self.labels
        if lab.type == "simple":
            return list(lab.value)
        if lab.type == "index":
            if not lab.names:
                raise ValueError("labels.type=index requires labels.names")
            return list(lab.names)
        return list(lab.value)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def is_classification(self) -> bool:
        return self.labels.type in ("simple", "index")

    @property
    def needs_auto_standardization(self) -> bool:
        return any(v.center == "auto" for g in self.inputs.values() for v in g.variables)

    def get_input_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            n: (len(g.variables),) if g.length is None else (len(g.variables), g.length)
            for n, g in self.inputs.items()
        }

    def label_expressions(self) -> list[str]:
        lab = self.labels
        if lab.type == "simple":
            return list(lab.value)
        if lab.type == "index":
            return [lab.value] if isinstance(lab.value, str) else list(lab.value)
        return list(lab.value.values())

    def get_load_branches(self, for_training: bool = True) -> set[str]:
        """Columns to read from files (resolving new_variables to their inputs)."""
        from beaver.data.expr import variables_in

        needed: set[str] = set()
        for g in self.inputs.values():
            needed.update(g.variable_names)
        for e in self.label_expressions():
            needed.update(variables_in(e))
        selection = self.selection if for_training else self.test_time_selection
        if selection:
            needed.update(variables_in(selection))
        needed.update(self.monitor_variables)
        if not for_training:
            needed.update(self.observers)

        branches: set[str] = set()
        seen: set[str] = set()
        stack = list(needed)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in self.new_variables:
                stack.extend(variables_in(self.new_variables[name]))
            else:
                branches.add(name)
        return branches
