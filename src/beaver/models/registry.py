"""Model registry, construction, and input binding."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable

import torch
import torch.nn as nn

from beaver.config.model_config import ModelConfig

_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(name: str) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Class decorator registering a model under ``name``.

    A model may define ``default_inputs``: a dict mapping its forward() argument
    names to data-config input group names (e.g. ``{"x": "pf_features"}``).
    """

    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        _REGISTRY[name.lower()] = cls
        return cls

    return decorator


def resolve_inputs(config: ModelConfig, input_groups: list[str] | None = None) -> dict[str, str]:
    """Return the forward-arg -> input-group mapping for a model config."""
    cls = _get_cls(config.name)
    mapping = dict(config.inputs or getattr(cls, "default_inputs", {}) or {})
    if not mapping:
        if not input_groups:
            raise ValueError(
                f"Model '{config.name}' has no default_inputs; set model.inputs in the config"
            )
        # positional fallback: bind forward args in order to input groups in config order
        params = [p for p in inspect.signature(cls.forward).parameters if p != "self"]
        mapping = dict(zip(params, input_groups, strict=False))
    if input_groups is not None:
        missing = {g for g in mapping.values() if g not in input_groups}
        if missing:
            # drop optional args whose group is absent (e.g. no pf_vectors -> no pair bias)
            sig = inspect.signature(cls.forward).parameters
            required = {
                a
                for a, g in mapping.items()
                if g in missing and sig[a].default is inspect.Parameter.empty
            }
            if required:
                raise ValueError(
                    f"Model inputs {sorted(required)} need missing data groups {sorted(missing)}"
                )
            mapping = {a: g for a, g in mapping.items() if g not in missing}
    return mapping


def get_model(config: ModelConfig, data_config=None) -> nn.Module:
    """Build a model; infer ``input_dim``/``num_classes`` from the data config when absent."""
    cls = _get_cls(config.name)
    params = dict(config.params)
    num_classes = config.num_classes
    if data_config is not None:
        if num_classes is None:
            num_classes = data_config.num_classes
        if "input_dim" not in params and "input_dim" in inspect.signature(cls.__init__).parameters:
            mapping = resolve_inputs(config, data_config.input_names)
            first_arg = next(iter(mapping))  # primary feature input = first forward arg
            # ParticleNet's first arg is points; its features drive input_dim
            feat_arg = "features" if "features" in mapping else first_arg
            params["input_dim"] = len(data_config.inputs[mapping[feat_arg]].variables)
    if num_classes is None:
        raise ValueError(
            "num_classes must be set in the model config or derivable from data labels"
        )
    model = cls(num_classes=num_classes, **params)

    if config.pretrained:
        load_weights(model, config.pretrained, exclude=config.load_exclude)
    if config.freeze:
        pattern = re.compile(config.freeze)
        for name, p in model.named_parameters():
            if pattern.search(name):
                p.requires_grad = False
    return model


def load_weights(model: nn.Module, path: str, exclude: str | None = None) -> None:
    """Load weights from a beaver checkpoint or raw state_dict, skipping keys matching ``exclude``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items()}
    if exclude:
        pattern = re.compile(exclude)
        state = {k: v for k, v in state.items() if not pattern.search(k)}
    own = model.state_dict()
    state = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing, _ = model.load_state_dict(state, strict=False)
    print(f"Loaded {len(state)} tensors from {path}; {len(missing)} left at init")


def _get_cls(name: str) -> type[nn.Module]:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[key]


class ModelRegistry:
    """Introspection helpers."""

    @staticmethod
    def list_models() -> list[str]:
        return sorted(_REGISTRY)

    @staticmethod
    def get(name: str) -> type[nn.Module]:
        return _get_cls(name)

    @staticmethod
    def register(name: str, cls: type[nn.Module]) -> None:
        _REGISTRY[name.lower()] = cls
