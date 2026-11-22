"""Hot-path array kernels: fused standardize + clip + pad + nan_to_num + stack.

Two interchangeable backends with identical semantics:
- ``python``: vectorized NumPy (reference implementation, always available)
- ``rust``: the ``beaver_native`` extension (PyO3 + rayon), parallel over rows

Select with ``BEAVER_BACKEND=python|rust|auto`` (default ``auto``: rust if installed).
Semantics follow weaver-core's ``_fused_pad_and_stack`` (MIT, (c) 2020 Huilin Qu):
for each variable ``v = clip((x - center) * scale, min, max)`` if it has a center,
then NaN -> 0 and +/-inf -> +/-float32 max; rows are truncated/padded to ``length``
either with ``pad_value`` ("constant") or by cycling the row ("wrap", empty rows -> 0).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import awkward as ak
import numpy as np

try:  # optional native extension
    import beaver_native as _native
except ImportError:  # pragma: no cover - exercised when the extension is absent
    _native = None

F32_MAX = np.finfo(np.float32).max


def available_backends() -> list[str]:
    return ["python"] + (["rust"] if _native is not None else [])


def resolve_backend(backend: str | None = None) -> str:
    backend = (backend or os.environ.get("BEAVER_BACKEND", "auto")).lower()
    if backend == "auto":
        return "rust" if _native is not None else "python"
    if backend == "rust" and _native is None:
        raise ImportError("BEAVER_BACKEND=rust but the beaver_native extension is not installed")
    if backend not in ("python", "rust"):
        raise ValueError(f"Unknown backend '{backend}'")
    return backend


@dataclass(frozen=True)
class VarParams:
    center: float | None = None
    scale: float = 1.0
    min: float = -5.0
    max: float = 5.0
    pad_value: float = 0.0


# --------------------------------------------------------------------------- awkward helpers


def get_content_and_offsets(a) -> tuple[np.ndarray, np.ndarray] | None:
    """Flat content and int64 offsets of a 1-level jagged array, or None if not jagged.

    IndexedArray-wrapped arrays (what ``table[mask]`` yields) are packed first so the
    offsets reflect the selected rows rather than the underlying buffer.
    """
    if not isinstance(a, ak.Array) or a.ndim != 2:
        return None
    layout = ak.to_packed(a).layout
    if not isinstance(layout, ak.contents.ListOffsetArray) or not isinstance(
        layout.content, ak.contents.NumpyArray
    ):
        return None
    offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    content = np.asarray(layout.content.data)
    if offsets[0] != 0:
        content = content[offsets[0] : offsets[-1]]
        offsets = offsets - offsets[0]
    return content, offsets


# --------------------------------------------------------------------------- python reference


def _transform(x: np.ndarray, p: VarParams, keep_inf: bool = False) -> np.ndarray:
    x = x.astype(np.float32, copy=p.center is None)
    if p.center is not None:
        x = np.clip(
            (x - np.float32(p.center)) * np.float32(p.scale), np.float32(p.min), np.float32(p.max)
        )
    if keep_inf:  # weaver's fused kernel: only NaN -> 0
        return np.where(np.isnan(x), np.float32(0.0), x)
    return np.nan_to_num(x, nan=0.0, posinf=F32_MAX, neginf=-F32_MAX)


def _pad_and_stack_python(
    contents: list[np.ndarray],
    offsets: np.ndarray,
    params: list[VarParams],
    length: int,
    wrap: bool,
    row_order: np.ndarray | None = None,
    keep_inf: bool = False,
) -> np.ndarray:
    starts, counts = offsets[:-1], np.diff(offsets)
    if row_order is not None:
        if len(row_order) and (row_order.min() < 0 or row_order.max() >= len(counts)):
            raise ValueError(f"row_order values must be in [0, {len(counts)})")
        starts, counts = starts[row_order], counts[row_order]
    nrows = len(counts)
    out = np.empty((nrows, len(contents), length), dtype=np.float32)
    pos = np.arange(length, dtype=np.int64)[None, :]
    if wrap:
        valid = np.broadcast_to((counts > 0)[:, None], (nrows, length))
        idx = starts[:, None] + pos % np.maximum(counts, 1)[:, None]
    else:
        valid = pos < counts[:, None]
        idx = starts[:, None] + np.minimum(pos, np.maximum(counts - 1, 0)[:, None])
    for vi, (content, p) in enumerate(zip(contents, params, strict=True)):
        vals = _transform(content, p, keep_inf)
        gathered = (
            vals[np.minimum(idx, max(len(vals) - 1, 0))]
            if len(vals)
            else np.zeros(idx.shape, np.float32)
        )
        fill = np.float32(0.0 if wrap else p.pad_value)
        out[:, vi, :] = np.where(valid, gathered, fill)
    return out


# --------------------------------------------------------------------------- public API


def pad_and_stack(
    contents: list[np.ndarray],
    offsets: np.ndarray,
    params: list[VarParams],
    length: int,
    pad_mode: str = "constant",
    backend: str | None = None,
    row_order: np.ndarray | None = None,
    keep_inf: bool = False,
) -> np.ndarray:
    """Fused kernel over variables sharing ``offsets``; returns (nout, nvars, length) float32.

    Output row ``r`` is input row ``row_order[r]`` (all rows in order when ``row_order`` is None),
    which lets callers shuffle for free while building the batch tensor. ``keep_inf`` leaves
    +-inf untouched (weaver's fused kernel) instead of mapping it to +-float32 max.
    """
    wrap = pad_mode == "wrap"
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    if row_order is not None:
        row_order = np.ascontiguousarray(row_order, dtype=np.int64)
    if resolve_backend(backend) == "rust":
        return _native.pad_and_stack(
            [np.ascontiguousarray(c, dtype=np.float32) for c in contents],
            offsets,
            np.array([0.0 if p.center is None else p.center for p in params], dtype=np.float32),
            np.array([p.scale for p in params], dtype=np.float32),
            np.array([p.min for p in params], dtype=np.float32),
            np.array([p.max for p in params], dtype=np.float32),
            np.array([p.center is not None for p in params], dtype=np.bool_),
            np.array([p.pad_value for p in params], dtype=np.float32),
            int(length),
            bool(wrap),
            row_order,
            bool(keep_inf),
        )
    return _pad_and_stack_python(contents, offsets, params, length, wrap, row_order, keep_inf)


def pad(a, length: int, value: float = 0.0, backend: str | None = None) -> np.ndarray:
    """Constant-pad/truncate a jagged array to (nrows, length)."""
    content, offsets = _require_jagged(a)
    return pad_and_stack(
        [content], offsets, [VarParams(pad_value=value)], length, "constant", backend
    )[:, 0]


def repeat_pad(a, length: int, backend: str | None = None) -> np.ndarray:
    """Wrap-pad (cycle each row) a jagged array to (nrows, length); empty rows are 0."""
    content, offsets = _require_jagged(a)
    return pad_and_stack([content], offsets, [VarParams()], length, "wrap", backend)[:, 0]


def finalize_group(
    table: dict,
    var_names: list[str],
    params: list[VarParams],
    length: int | None,
    pad_mode: str,
    backend: str | None = None,
    row_order: np.ndarray | None = None,
) -> np.ndarray:
    """Build one input group tensor: (N, C, L) for jagged groups, (N, C) for per-jet scalars."""
    if length is None:
        cols = [
            _transform(_to_numpy_1d(table[n]), p) for n, p in zip(var_names, params, strict=True)
        ]
        out = np.stack(cols, axis=1)
        return out if row_order is None else out[row_order]
    jagged = [get_content_and_offsets(_as_jagged(table[n])) for n in var_names]
    shared = jagged[0][1]
    if all(np.array_equal(o, shared) for _, o in jagged):
        return pad_and_stack(
            [c for c, _ in jagged], shared, params, length, pad_mode, backend, row_order
        )
    # variables with different structure: run the kernel per variable
    return np.concatenate(
        [
            pad_and_stack([c], o, [p], length, pad_mode, backend, row_order)
            for (c, o), p in zip(jagged, params, strict=True)
        ],
        axis=1,
    )


def _as_jagged(a):
    a = a if isinstance(a, ak.Array) else ak.Array(a)
    return ak.unflatten(a, 1) if a.ndim == 1 else a


def _require_jagged(a) -> tuple[np.ndarray, np.ndarray]:
    res = get_content_and_offsets(_as_jagged(a))
    if res is None:
        raise TypeError("expected a 1-level jagged array")
    return res


def _to_numpy_1d(a) -> np.ndarray:
    return ak.to_numpy(a) if isinstance(a, ak.Array) else np.asarray(a)
