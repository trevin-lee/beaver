"""Native (Rust) kernels for beaver. See beaver.data.kernels / reader / expr for the Python API."""

from ._core import (
    eval_program,
    num_threads,
    pad_and_stack,
    parquet_num_rows,
    quantiles,
    read_parquet,
    rejection_at,
    roc_auc,
)

__all__ = [
    "eval_program",
    "num_threads",
    "pad_and_stack",
    "parquet_num_rows",
    "quantiles",
    "read_parquet",
    "rejection_at",
    "roc_auc",
]
