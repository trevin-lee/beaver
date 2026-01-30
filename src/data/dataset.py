"""BeaverDataset - main dataset class for HEP data."""

import glob
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset

try:
    import awkward as ak
except ImportError:
    ak = None

from beaver.config.data_config import DataConfig
from .reader import FileReader
from .transform import Transform


class BeaverDataset(IterableDataset):
    """
    Iterable dataset for HEP data.

    Streams data from ROOT/HDF5/Parquet files with on-the-fly preprocessing.
    Compatible with weaver data config format.
    """

    def __init__(
        self,
        data_config: DataConfig,
        file_pattern: str,
        for_training: bool = True,
        shuffle: bool = True,
        chunk_size: int = 10000,
    ):
        """
        Initialize dataset.

        Args:
            data_config: Data configuration (weaver-compatible)
            file_pattern: Glob pattern for data files
            for_training: Whether dataset is used for training
            shuffle: Whether to shuffle data (only when for_training=True)
            chunk_size: Number of events to load at a time
        """
        self.config = data_config
        self.file_pattern = file_pattern
        self.for_training = for_training
        self.shuffle = shuffle and for_training
        self.chunk_size = chunk_size

        # Resolve file list
        self.files = sorted(glob.glob(file_pattern))
        if not self.files:
            raise ValueError(f"No files found matching: {file_pattern}")

        # Reader
        self.reader = FileReader(treename=data_config.treename)

        # Branches to load
        self.branches = list(data_config.get_load_branches(for_training=for_training))

    def __iter__(self) -> Iterator[tuple[dict, dict, dict]]:
        """
        Yield (inputs, labels, observers) tuples.

        inputs: dict[str, Tensor] - input feature groups
        labels: dict[str, Tensor] - label tensors
        observers: dict[str, Any] - observer variables
        """
        worker_info = torch.utils.data.get_worker_info()

        # Split files across workers
        files = self.files
        if worker_info is not None:
            files = files[worker_info.id :: worker_info.num_workers]

        if not files:
            return

        if self.shuffle:
            files = list(files)
            np.random.shuffle(files)

        for filepath in files:
            yield from self._process_file(filepath)

    def _process_file(self, filepath: str) -> Iterator[tuple[dict, dict, dict]]:
        """Process a single file and yield samples."""
        num_entries = self.reader.get_num_entries(filepath)

        # Process in chunks
        for start in range(0, num_entries, self.chunk_size):
            stop = min(start + self.chunk_size, num_entries)

            # Read chunk
            data = self.reader.read(
                filepath,
                branches=self.branches,
                entry_start=start,
                entry_stop=stop,
            )

            # Apply selection
            mask = self._apply_selection(data)
            if mask is not None:
                n_before = self._get_length(data)
                data = self._apply_mask(data, mask)
                n_after = self._get_length(data)
                if n_after == 0:
                    continue

            # Build new variables
            data = self._build_new_variables(data)

            # Get number of samples
            n_samples = self._get_length(data)
            indices = np.arange(n_samples)

            if self.shuffle:
                np.random.shuffle(indices)

            # Yield individual samples
            for idx in indices:
                sample = self._get_sample(data, idx)
                yield self._build_output(sample)

    def _get_length(self, data: dict) -> int:
        """Get number of entries in data dict."""
        first_key = next(iter(data.keys()))
        arr = data[first_key]
        if ak is not None and isinstance(arr, ak.Array):
            return len(arr)
        return len(np.asarray(arr))

    def _apply_mask(self, data: dict, mask: np.ndarray) -> dict:
        """Apply boolean mask to all arrays in data."""
        return {k: v[mask] for k, v in data.items()}

    def _get_sample(self, data: dict, idx: int) -> dict:
        """Extract single sample from data dict."""
        return {k: v[idx] for k, v in data.items()}

    def _apply_selection(self, data: dict) -> np.ndarray | None:
        """Apply selection cuts, return boolean mask."""
        selection = self.config.selection if self.for_training else self.config.test_time_selection
        if not selection:
            return None

        # Build evaluation context
        context = {"np": np}
        if ak is not None:
            context["ak"] = ak
        context.update(data)

        # Evaluate selection expression
        try:
            mask = eval(selection, {"__builtins__": {}}, context)
            if ak is not None and isinstance(mask, ak.Array):
                mask = ak.to_numpy(mask)
            return np.asarray(mask)
        except Exception as e:
            raise ValueError(f"Failed to evaluate selection '{selection}': {e}")

    def _build_new_variables(self, data: dict) -> dict:
        """Compute derived variables."""
        for name, expr in self.config.new_variables.items():
            if name not in data:
                context = {"np": np}
                if ak is not None:
                    context["ak"] = ak
                context.update(data)
                try:
                    data[name] = eval(expr, {"__builtins__": {}}, context)
                except Exception as e:
                    raise ValueError(f"Failed to compute '{name}' = '{expr}': {e}")
        return data

    def _build_output(self, data: dict) -> tuple[dict, dict, dict]:
        """Build (inputs, labels, observers) from sample data."""
        inputs: dict[str, torch.Tensor] = {}
        labels: dict[str, torch.Tensor] = {}
        observers: dict[str, Any] = {}

        # Process input groups
        for name, group in self.config.inputs.items():
            arr = Transform.apply_input_group(data, group)
            inputs[name] = torch.from_numpy(arr)

        # Process labels
        if self.config.labels.type == "simple":
            label_values = []
            for v in self.config.labels.value:
                val = data[v]
                if ak is not None and isinstance(val, ak.Array):
                    val = ak.to_numpy(val)
                label_values.append(float(val))
            label_idx = int(np.argmax(label_values))
            labels["_label_"] = torch.tensor(label_idx, dtype=torch.long)
        else:
            for name, expr in self.config.labels.value.items():
                context = {"np": np}
                context.update(data)
                val = eval(expr, {"__builtins__": {}}, context)
                labels[name] = torch.tensor(val)

        # Process observers (inference only)
        if not self.for_training:
            for name in self.config.observers:
                val = data.get(name)
                if val is not None:
                    if ak is not None and isinstance(val, ak.Array):
                        val = ak.to_numpy(val)
                    observers[name] = val

        return inputs, labels, observers

    def __len__(self) -> int:
        """
        Approximate length (sum of file sizes).

        Note: This is approximate as selection may reduce actual count.
        """
        total = 0
        for f in self.files:
            try:
                total += self.reader.get_num_entries(f)
            except Exception:
                pass
        return total
