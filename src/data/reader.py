"""File reader for ROOT, HDF5, and Parquet files."""

from pathlib import Path
from typing import Any

import numpy as np

try:
    import awkward as ak
except ImportError:
    ak = None

try:
    import uproot
except ImportError:
    uproot = None


class FileReader:
    """Read ROOT/HDF5/Parquet files into arrays."""

    SUPPORTED_EXTENSIONS = {".root", ".h5", ".hdf5", ".parquet"}

    def __init__(self, treename: str | None = None):
        """
        Initialize file reader.

        Args:
            treename: Name of tree in ROOT files (default: "Events")
        """
        self.treename = treename or "Events"

    def read(
        self,
        filepath: Path | str,
        branches: list[str],
        entry_start: int = 0,
        entry_stop: int | None = None,
    ) -> dict[str, Any]:
        """
        Read specified branches from file.

        Args:
            filepath: Path to data file
            branches: List of branch/column names to read
            entry_start: First entry to read
            entry_stop: Last entry to read (exclusive)

        Returns:
            Dictionary mapping branch names to arrays
        """
        filepath = Path(filepath)
        ext = filepath.suffix.lower()

        if ext == ".root":
            return self._read_root(filepath, branches, entry_start, entry_stop)
        elif ext in (".h5", ".hdf5"):
            return self._read_hdf5(filepath, branches, entry_start, entry_stop)
        elif ext == ".parquet":
            return self._read_parquet(filepath, branches, entry_start, entry_stop)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _read_root(
        self,
        filepath: Path,
        branches: list[str],
        entry_start: int,
        entry_stop: int | None,
    ) -> dict[str, Any]:
        """Read from ROOT file."""
        if uproot is None:
            raise ImportError("uproot is required to read ROOT files: pip install uproot")

        with uproot.open(filepath) as f:
            tree = f[self.treename]
            arrays = tree.arrays(
                branches,
                entry_start=entry_start,
                entry_stop=entry_stop,
                library="ak",
            )
        return {b: arrays[b] for b in branches}

    def _read_hdf5(
        self,
        filepath: Path,
        branches: list[str],
        entry_start: int,
        entry_stop: int | None,
    ) -> dict[str, Any]:
        """Read from HDF5 file."""
        import h5py

        result = {}
        with h5py.File(filepath, "r") as f:
            for branch in branches:
                data = f[branch][entry_start:entry_stop]
                result[branch] = ak.Array(data) if ak else data
        return result

    def _read_parquet(
        self,
        filepath: Path,
        branches: list[str],
        entry_start: int,
        entry_stop: int | None,
    ) -> dict[str, Any]:
        """Read from Parquet file."""
        if ak is None:
            raise ImportError("awkward is required to read parquet files: pip install awkward")

        arrays = ak.from_parquet(filepath, columns=branches)
        if entry_start > 0 or entry_stop is not None:
            arrays = arrays[entry_start:entry_stop]
        return {b: arrays[b] for b in branches}

    def get_num_entries(self, filepath: Path | str) -> int:
        """Get number of entries in file."""
        filepath = Path(filepath)
        ext = filepath.suffix.lower()

        if ext == ".root":
            if uproot is None:
                raise ImportError("uproot is required to read ROOT files")
            with uproot.open(filepath) as f:
                return f[self.treename].num_entries
        elif ext in (".h5", ".hdf5"):
            import h5py
            with h5py.File(filepath, "r") as f:
                # Assume all datasets have same length
                key = list(f.keys())[0]
                return len(f[key])
        elif ext == ".parquet":
            if ak is None:
                raise ImportError("awkward is required to read parquet files")
            metadata = ak.metadata_from_parquet(filepath)
            return metadata["num_rows"]
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def list_branches(self, filepath: Path | str) -> list[str]:
        """List available branches/columns in file."""
        filepath = Path(filepath)
        ext = filepath.suffix.lower()

        if ext == ".root":
            if uproot is None:
                raise ImportError("uproot is required to read ROOT files")
            with uproot.open(filepath) as f:
                return list(f[self.treename].keys())
        elif ext in (".h5", ".hdf5"):
            import h5py
            with h5py.File(filepath, "r") as f:
                return list(f.keys())
        elif ext == ".parquet":
            if ak is None:
                raise ImportError("awkward is required to read parquet files")
            metadata = ak.metadata_from_parquet(filepath)
            return metadata["form"].columns()
        else:
            raise ValueError(f"Unsupported file format: {ext}")
