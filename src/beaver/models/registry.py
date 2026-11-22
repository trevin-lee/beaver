"""Model registry for dynamic model lookup."""

from collections.abc import Callable

import torch.nn as nn
from beaver.config.model_config import ModelConfig

# Global model registry
_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(name: str) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """
    Decorator to register a model class.

    Args:
        name: Name to register model under

    Returns:
        Decorator function
    """

    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        _REGISTRY[name.lower()] = cls
        return cls

    return decorator


def get_model(config: ModelConfig) -> nn.Module:
    """
    Create model from configuration.

    Args:
        config: Model configuration

    Returns:
        Model instance
    """
    name = config.name.lower()

    if name not in _REGISTRY:
        available = ", ".join(_REGISTRY.keys())
        raise ValueError(f"Unknown model: {name}. Available: {available}")

    model_cls = _REGISTRY[name]
    model = model_cls(num_classes=config.num_classes, **config.params)

    # Load pretrained weights if specified
    if config.pretrained:
        import torch

        state_dict = torch.load(config.pretrained, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

        # Freeze backbone if requested
        if config.freeze_backbone:
            for name, param in model.named_parameters():
                if "fc" not in name and "classifier" not in name:
                    param.requires_grad = False

    return model


class ModelRegistry:
    """Model registry class for inspection."""

    @staticmethod
    def list_models() -> list[str]:
        """List all registered model names."""
        return list(_REGISTRY.keys())

    @staticmethod
    def get(name: str) -> type[nn.Module]:
        """Get model class by name."""
        return _REGISTRY[name.lower()]

    @staticmethod
    def register(name: str, cls: type[nn.Module]) -> None:
        """Register a model class."""
        _REGISTRY[name.lower()] = cls
