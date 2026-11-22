"""Read column subsets of ROOT / Parquet / HDF5 files as awkward arrays."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np


@lru_cache(maxsize=4096)
def _parquet_layout(path: str) -> tuple[int, tuple[int, ...]]:
    """(num_rows, cumulative row-group starts) for a parquet file."""
    import pyarrow.parquet as pq

    md = pq.ParquetFile(path).metadata
    sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
    starts = tuple(int(x) for x in np.concatenate([[0], np.cumsum(sizes)]))
    return md.num_rows, starts


class FileReader:
    """Read ROOT/HDF5/Parquet files into a dict of awkward arrays."""

    SUPPORTED_EXTENSIONS = {".root", ".h5", ".hdf5", ".parquet"}

    def __init__(self, treename: str | None = None):
        self.treename = treename or "Events"

    def read(
        self,
        filepath: Path | str,
        branches: list[str],
        entry_start: int = 0,
        entry_stop: int | None = None,
    ) -> dict[str, Any]:
        """Read ``branches`` for entries [entry_start, entry_stop)."""
        filepath = str(filepath)
        ext = Path(filepath).suffix.lower()
        if ext == ".parquet":
            return self._read_parquet(filepath, branches, entry_start, entry_stop)
        if ext == ".root":
            return self._read_root(filepath, branches, entry_start, entry_stop)
        if ext in (".h5", ".hdf5"):
            return self._read_hdf5(filepath, branches, entry_start, entry_stop)
        raise ValueError(f"Unsupported file format: {ext}")

    def _read_parquet(
        self, path: str, branches: list[str], start: int, stop: int | None
    ) -> dict[str, Any]:
        num_rows, starts = _parquet_layout(path)
        stop = num_rows if stop is None else min(stop, num_rows)
        if start >= stop:
            arr = ak.from_parquet(path, columns=branches, row_groups=[0])[:0]
            return {b: arr[b] for b in branches}
        first = int(np.searchsorted(starts, start, side="right") - 1)
        last = int(np.searchsorted(starts, stop, side="left") - 1)
        arr = ak.from_parquet(path, columns=branches, row_groups=list(range(first, last + 1)))
        offset = starts[first]
        arr = arr[start - offset : stop - offset]
        return {b: arr[b] for b in branches}

    def _read_root(
        self, path: str, branches: list[str], start: int, stop: int | None
    ) -> dict[str, Any]:
        import uproot

        with uproot.open(path) as f:
            arrays = f[self.treename].arrays(
                branches, entry_start=start, entry_stop=stop, library="ak"
            )
        return {b: arrays[b] for b in branches}

    def _read_hdf5(
        self, path: str, branches: list[str], start: int, stop: int | None
    ) -> dict[str, Any]:
        import h5py

        with h5py.File(path, "r") as f:
            return {b: ak.Array(f[b][start:stop]) for b in branches}

    def read_many(
        self, reads: list[tuple[str, int, int]], branches: list[str], backend: str | None = None
    ) -> dict[str, Any] | None:
        """Read and concatenate ``branches`` for several (path, start, stop) slices.

        With the rust backend and parquet inputs, row groups are decoded in parallel natively;
        jagged columns come back as float32 (values are fed to float32 kernels anyway).
        """
        from .kernels import resolve_backend

        reads = [(str(p), int(a), int(b)) for p, a, b in reads if b > a]
        if not reads:
            return None
        if resolve_backend(backend) == "rust" and all(p.endswith(".parquet") for p, _, _ in reads):
            import beaver_native

            cols = beaver_native.read_parquet(reads, list(branches))
            out: dict[str, Any] = {}
            for name, (kind, values, offsets) in zip(branches, cols, strict=True):
                if kind == "jagged":
                    out[name] = ak.Array(
                        ak.contents.ListOffsetArray(
                            ak.index.Index64(offsets), ak.contents.NumpyArray(values)
                        )
                    )
                else:
                    out[name] = ak.Array(values)
            return out
        tables = [self.read(p, branches, a, b) for p, a, b in reads]
        if len(tables) == 1:
            return tables[0]
        return {k: ak.concatenate([t[k] for t in tables]) for k in branches}

    def get_num_entries(self, filepath: Path | str) -> int:
        filepath = str(filepath)
        ext = Path(filepath).suffix.lower()
        if ext == ".parquet":
            return _parquet_layout(filepath)[0]
        if ext == ".root":
            import uproot

            with uproot.open(filepath) as f:
                return int(f[self.treename].num_entries)
        if ext in (".h5", ".hdf5"):
            import h5py

            with h5py.File(filepath, "r") as f:
                return len(f[next(iter(f.keys()))])
        raise ValueError(f"Unsupported file format: {ext}")

    def list_branches(self, filepath: Path | str) -> list[str]:
        filepath = str(filepath)
        ext = Path(filepath).suffix.lower()
        if ext == ".parquet":
            import pyarrow.parquet as pq

            return list(pq.ParquetFile(filepath).schema_arrow.names)
        if ext == ".root":
            import uproot

            with uproot.open(filepath) as f:
                return list(f[self.treename].keys())
        if ext in (".h5", ".hdf5"):
            import h5py

            with h5py.File(filepath, "r") as f:
                return list(f.keys())
        raise ValueError(f"Unsupported file format: {ext}")
