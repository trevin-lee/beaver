"""beaver: a drop-in replacement for weaver-core, for HEP ML training."""

__version__ = "0.2.0"  # release.yml checks it against pyproject.toml

from beaver.config import ConfigLoader
from beaver.data import BeaverDataset
from beaver.training import Trainer

__all__ = ["ConfigLoader", "BeaverDataset", "Trainer", "__version__"]
