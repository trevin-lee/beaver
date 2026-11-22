"""Turn a raw table of columns into model-ready numpy arrays."""

from __future__ import annotations

from typing import Any

import awkward as ak
import numpy as np

from beaver.config.data_config import DataConfig

from .expr import Unsupported, build_new_variables, evaluate, native_new_variables
from .kernels import VarParams, finalize_group, resolve_backend


def apply_selection(table: dict[str, Any], selection: str | None) -> dict[str, Any]:
    """Keep rows passing ``selection`` (a boolean expression)."""
    if not selection:
        return table
    mask = evaluate(selection, table)
    mask = ak.to_numpy(mask) if isinstance(mask, ak.Array) else np.asarray(mask)
    mask = mask.astype(bool)
    return {k: v[mask] for k, v in table.items()}


def derive_and_select(
    table: dict[str, Any],
    new_variables: dict[str, str],
    selection: str | None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Build new variables, then apply the selection; native engine when the backend is rust."""
    if resolve_backend(backend) == "rust" and (new_variables or selection):
        try:
            table, mask = native_new_variables(dict(table), new_variables, selection)
        except Unsupported:
            pass
        else:
            return table if mask is None else {k: v[mask] for k, v in table.items()}
    table = build_new_variables(dict(table), new_variables)
    return apply_selection(table, selection)


def num_rows(table: dict[str, Any]) -> int:
    return len(next(iter(table.values()))) if table else 0


def build_labels(table: dict[str, Any], data_config: DataConfig) -> np.ndarray:
    """Class index (int64) for classification, or float32 targets (N, k) for ``custom``."""
    lab = data_config.labels
    if lab.type == "simple":
        onehot = np.stack([_np(evaluate(e, table)).astype(np.float32) for e in lab.value], axis=1)
        return onehot.argmax(axis=1).astype(np.int64)
    if lab.type == "index":
        return _np(evaluate(data_config.label_expressions()[0], table)).astype(np.int64)
    return np.stack(
        [_np(evaluate(e, table)).astype(np.float32) for e in lab.value.values()], axis=1
    )


def finalize(
    table: dict[str, Any],
    data_config: DataConfig,
    for_training: bool = True,
    backend: str | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """New variables -> selection -> inputs/labels/observers.

    If ``rng`` is given, events are shuffled (fused into the padding kernel).
    Returns ``{"inputs": {group: (N, C[, L]) float32}, "label": (N,) | (N, k), "observers": {...}}``.
    """
    selection = data_config.selection if for_training else data_config.test_time_selection
    # derived variables first, so selections may use them (as in weaver)
    table = derive_and_select(table, data_config.new_variables, selection, backend)
    order = rng.permutation(num_rows(table)) if rng is not None else None

    inputs = {}
    for name, group in data_config.inputs.items():
        params = []
        for v in group.variables:
            if v.center == "auto":
                raise ValueError(
                    f"Variable '{v.name}' needs auto-standardization; call auto_standardize() first"
                )
            params.append(VarParams(v.center, v.scale, v.min, v.max, v.pad_value))
        inputs[name] = finalize_group(
            table,
            group.variable_names,
            params,
            group.length,
            group.pad_mode,
            backend,
            row_order=order,
        )

    def perm(a: np.ndarray) -> np.ndarray:
        return a if order is None else a[order]

    out: dict[str, Any] = {"inputs": inputs, "label": perm(build_labels(table, data_config))}
    names = list(data_config.monitor_variables) + (
        [] if for_training else list(data_config.observers)
    )
    out["observers"] = {k: perm(_np(evaluate(k, table))) for k in dict.fromkeys(names)}
    return out


def auto_standardize(data_config: DataConfig, table: dict[str, Any]) -> DataConfig:
    """Fill ``center: auto`` variables from data (median, and 1/half-width of the 16-84% band).

    Mirrors weaver's AutoStandardizer: ``scale = 1 / max(p84 - p50, p50 - p16)``.
    Returns a new DataConfig with numeric centers/scales.
    """
    if not data_config.needs_auto_standardization:
        return data_config
    table = derive_and_select(table, data_config.new_variables, data_config.selection)
    cfg = data_config.model_copy(deep=True)
    for group in cfg.inputs.values():
        for v in group.variables:
            if v.center != "auto":
                continue
            arr = table[v.name]
            vals = (
                ak.to_numpy(ak.flatten(arr, axis=None))
                if isinstance(arr, ak.Array)
                else np.ravel(arr)
            )
            vals = vals[np.isfinite(vals)].astype(np.float64)
            if len(vals) == 0:
                raise ValueError(f"No finite values to standardize '{v.name}'")
            if resolve_backend() == "rust":
                from .kernels import _native

                lo, center, hi = _native.quantiles(vals, [0.16, 0.50, 0.84])
            else:
                lo, center, hi = np.percentile(vals, [16, 50, 84])
            width = max(hi - center, center - lo)
            v.center = float(center)
            v.scale = float(1.0 / width) if width > 0 else 1.0
    return cfg


def _np(a) -> np.ndarray:
    return ak.to_numpy(a) if isinstance(a, ak.Array) else np.asarray(a)
