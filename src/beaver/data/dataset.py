"""Streaming, sharded, batched dataset for HEP files."""

from __future__ import annotations

import glob
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import awkward as ak
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from beaver.config.data_config import DataConfig

from .preprocess import finalize
from .ranges import split_load_range, to_entries
from .reader import FileReader


def expand_files(patterns: str | Sequence[str]) -> list[str]:
    """Expand glob pattern(s) into a sorted, de-duplicated file list."""
    if isinstance(patterns, str):
        patterns = [patterns]
    files: list[str] = []
    for p in patterns:
        matched = sorted(glob.glob(os.path.expanduser(p)))
        files.extend(matched if matched else ([p] if os.path.exists(p) else []))
    files = list(dict.fromkeys(files))
    if not files:
        raise ValueError(f"No files found matching: {patterns}")
    return files


@dataclass(frozen=True)
class Unit:
    """A fractional slice of one file assigned to a shard."""

    path: str
    start: float
    end: float


def shard_units(
    files: list[str], load_range: tuple[float, float], shard: int, num_shards: int
) -> list[Unit]:
    """Disjoint work units for ``shard`` of ``num_shards``.

    With at least as many files as shards, files are dealt round-robin; otherwise each file's
    range is cut into ``num_shards`` equal pieces and each shard takes one piece of every file.
    """
    lo, hi = load_range
    if len(files) >= num_shards:
        return [Unit(f, lo, hi) for f in files[shard::num_shards]]
    width = (hi - lo) / num_shards
    return [Unit(f, lo + shard * width, lo + (shard + 1) * width) for f in files]


def _dist_info() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


class BeaverDataset(IterableDataset):
    """Iterable dataset yielding ready-made batches.

    Each fetch reads ``fetch_step`` (fraction) of every file in this shard, so batches mix
    events across files; events are shuffled within a buffer of fetched events. Sharding is
    over (DDP rank x DataLoader worker), so each event is seen once per pass across all ranks.

    Yields ``(inputs, label, observers)`` with ``inputs = {group: Tensor(B, C[, L])}``.
    Use with ``DataLoader(dataset, batch_size=None)``.
    """

    def __init__(
        self,
        data_config: DataConfig,
        files: str | Sequence[str],
        batch_size: int = 512,
        for_training: bool = True,
        shuffle: bool | None = None,
        load_range: tuple[float, float] = (0.0, 1.0),
        fetch_step: float = 0.01,
        fetch_by_files: bool = False,
        files_per_fetch: int = 4,
        infinite: bool = False,
        drop_last: bool | None = None,
        seed: int = 0,
        backend: str | None = None,
        in_memory: bool = False,
    ):
        self.config = data_config
        self.files = expand_files(files)
        self.batch_size = batch_size
        self.for_training = for_training
        self.shuffle = for_training if shuffle is None else shuffle
        self.load_range = tuple(load_range)
        self.fetch_step = fetch_step
        self.fetch_by_files = fetch_by_files
        self.files_per_fetch = files_per_fetch
        self.infinite = infinite
        self.drop_last = for_training if drop_last is None else drop_last
        self.seed = seed
        self.backend = backend
        self.in_memory = in_memory
        self.reader = FileReader(treename=data_config.treename)
        self.branches = sorted(data_config.get_load_branches(for_training=for_training))
        self._epoch = 0
        self._cache: dict[tuple, dict[str, Any]] = {}

    def set_epoch(self, epoch: int) -> None:
        """Reseed shuffling for a new (finite) epoch; call before creating the iterator."""
        self._epoch = epoch

    # ------------------------------------------------------------------ sizing
    def num_entries(self) -> int:
        """Entries before selection across all shards (for progress estimates)."""
        lo, hi = self.load_range
        return sum(int(round((hi - lo) * self.reader.get_num_entries(f))) for f in self.files)

    # ---------------------------------------------------------------- iteration
    def _shard(self) -> tuple[int, int, int]:
        rank, world = _dist_info()
        info = get_worker_info()
        wid, nworkers = (info.id, info.num_workers) if info is not None else (0, 1)
        return rank * nworkers + wid, world * nworkers, wid

    def _fetch_plan(
        self, units: list[Unit], rng: np.random.Generator
    ) -> list[list[tuple[str, int, int]]]:
        """List of fetches; each fetch is a list of (path, entry_start, entry_stop) reads."""
        if self.fetch_by_files:
            order = rng.permutation(len(units)) if self.shuffle else np.arange(len(units))
            plan = []
            for i in range(0, len(order), self.files_per_fetch):
                reads = []
                for u in (units[j] for j in order[i : i + self.files_per_fetch]):
                    n = self.reader.get_num_entries(u.path)
                    reads.append((u.path, *to_entries((u.start, u.end), n)))
                plan.append(reads)
            return plan
        per_unit = []
        for u in units:
            n = self.reader.get_num_entries(u.path)
            chunks = [to_entries(r, n) for r in split_load_range((u.start, u.end), self.fetch_step)]
            if self.shuffle:
                chunks = [chunks[i] for i in rng.permutation(len(chunks))]
            per_unit.append([(u.path, a, b) for a, b in chunks if b > a])
        nfetch = max((len(c) for c in per_unit), default=0)
        return [[c[k] for c in per_unit if k < len(c)] for k in range(nfetch)]

    def _read(self, reads: list[tuple[str, int, int]]) -> dict[str, Any] | None:
        tables = [self.reader.read(p, self.branches, a, b) for p, a, b in reads if b > a]
        if not tables:
            return None
        if len(tables) == 1:
            return tables[0]
        return {k: ak.concatenate([t[k] for t in tables]) for k in self.branches}

    def _produce(self, reads, rng: np.random.Generator | None) -> dict[str, Any] | None:
        table = self._read(reads)
        if table is None or len(next(iter(table.values()))) == 0:
            return None
        # shuffling is fused into the padding kernel (no extra copy of the padded arrays)
        return finalize(
            table, self.config, for_training=self.for_training, backend=self.backend, rng=rng
        )

    def __iter__(
        self,
    ) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, np.ndarray]]]:
        shard, num_shards, wid = self._shard()
        units = shard_units(self.files, self.load_range, shard, num_shards)
        if not units:
            return
        pass_idx = 0
        buffer: list[dict[str, Any]] = []
        buffered = 0
        while True:
            rng = np.random.default_rng([self.seed, self._epoch, shard, pass_idx])
            plan = self._fetch_plan(units, rng)
            for reads in plan:
                key = tuple(reads)
                if self.in_memory and key in self._cache:
                    arrays = self._cache[key]
                    if self.shuffle:
                        arrays = _take(arrays, rng.permutation(len(arrays["label"])))
                else:
                    arrays = self._produce(reads, rng if self.shuffle else None)
                    if self.in_memory and arrays is not None:
                        self._cache[key] = arrays
                if arrays is None or len(arrays["label"]) == 0:
                    continue
                buffer.append(arrays)
                buffered += len(arrays["label"])
                if buffered >= self.batch_size:
                    merged = _merge(buffer)
                    nfull = (len(merged["label"]) // self.batch_size) * self.batch_size
                    for s in range(0, nfull, self.batch_size):
                        yield _to_batch(_take(merged, slice(s, s + self.batch_size)))
                    rest = _take(merged, slice(nfull, None))
                    buffer, buffered = (
                        ([rest], len(rest["label"])) if len(rest["label"]) else ([], 0)
                    )
            pass_idx += 1
            if not self.infinite:
                break
        if buffered and not self.drop_last:
            yield _to_batch(_merge(buffer))


def _merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    if len(parts) == 1:
        return parts[0]
    return {
        "inputs": {k: np.concatenate([p["inputs"][k] for p in parts]) for k in parts[0]["inputs"]},
        "label": np.concatenate([p["label"] for p in parts]),
        "observers": {
            k: np.concatenate([p["observers"][k] for p in parts]) for k in parts[0]["observers"]
        },
    }


def _take(arrays: dict[str, Any], idx) -> dict[str, Any]:
    return {
        "inputs": {k: v[idx] for k, v in arrays["inputs"].items()},
        "label": arrays["label"][idx],
        "observers": {k: v[idx] for k, v in arrays["observers"].items()},
    }


def _to_batch(arrays: dict[str, Any]):
    inputs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays["inputs"].items()}
    return inputs, torch.from_numpy(np.ascontiguousarray(arrays["label"])), arrays["observers"]
