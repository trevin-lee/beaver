"""Configuration loader - single entry point for all YAML configs."""

from pathlib import Path

import yaml

from .data_config import DataConfig
from .model_config import ModelConfig
from .tracking_config import TrackingConfig
from .train_config import TrainConfig


class ConfigLoader:
    """
    Load and validate YAML configurations.

    Provides a single entry point for loading all configuration from one YAML file.
    Supports relative paths resolved from the config file location.
    """

    def __init__(self, config_path: Path | str):
        self.config_path = Path(config_path).resolve()
        self._raw = self._load_yaml(self.config_path)
        self._data_config: DataConfig | None = None

    def _load_yaml(self, path: Path) -> dict:
        """Load YAML file."""
        with open(path) as f:
            return yaml.safe_load(f) or {}

    def _resolve_path(self, path: str | Path) -> Path:
        """Resolve relative paths from config file location."""
        p = Path(path)
        if not p.is_absolute():
            p = self.config_path.parent / p
        return p.resolve()

    @property
    def train(self) -> TrainConfig:
        """Get training configuration."""
        return TrainConfig(**self._raw.get("train", {}))

    @property
    def data(self) -> DataConfig:
        """Get data configuration."""
        if self._data_config is not None:
            return self._data_config

        data_section = self._raw.get("data", {})

        # Check if data config is in a separate file
        if "config" in data_section:
            config_path = self._resolve_path(data_section["config"])
            self._data_config = DataConfig.from_yaml(config_path)
        elif "inputs" in data_section:
            # Inline data config
            self._data_config = DataConfig.from_weaver_dict(data_section)
        else:
            raise ValueError(
                "Data config must specify either 'config' (path to data YAML) "
                "or inline 'inputs' configuration"
            )

        return self._data_config

    @property
    def data_paths(self) -> dict[str, str | None]:
        """Get data file paths."""
        data_section = self._raw.get("data", {})
        return {
            "train": data_section.get("train_path"),
            "val": data_section.get("val_path"),
            "test": data_section.get("test_path"),
        }

    @property
    def raw(self) -> dict:
        """The raw YAML dictionary."""
        return self._raw

    def resolved_data(self) -> DataConfig:
        """Data config with ``center: auto`` variables computed from the training files."""
        cfg = self.data
        if not cfg.needs_auto_standardization:
            return cfg
        import awkward as ak

        from beaver.data.dataset import expand_files
        from beaver.data.preprocess import auto_standardize
        from beaver.data.reader import FileReader

        reader, table, n = FileReader(cfg.treename), {}, 0
        branches = sorted(cfg.get_load_branches(for_training=True))
        for f in expand_files(self.data_paths["train"]):
            take = min(
                cfg.preprocess.max_events - n,
                int(reader.get_num_entries(f) * cfg.preprocess.data_fraction),
            )
            if take <= 0:
                break
            part = reader.read(f, branches, 0, take)
            table = (
                part if not table else {k: ak.concatenate([table[k], part[k]]) for k in branches}
            )
            n += take
        self._data_config = auto_standardize(cfg, table)
        return self._data_config

    @property
    def model(self) -> ModelConfig:
        """Get model configuration."""
        model_section = self._raw.get("model", {})
        if not model_section:
            raise ValueError("Model configuration is required")
        return ModelConfig(**model_section)

    @property
    def tracking(self) -> TrackingConfig:
        """Get tracking configuration."""
        return TrackingConfig(**self._raw.get("tracking", {}))

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ConfigLoader":
        """Create ConfigLoader from YAML file path."""
        return cls(path)

    def to_dict(self) -> dict:
        """Export all configuration as a dictionary."""
        return {
            "train": self.train.model_dump(),
            "data": self.data.model_dump(),
            "model": self.model.model_dump(),
            "tracking": self.tracking.model_dump(),
        }
