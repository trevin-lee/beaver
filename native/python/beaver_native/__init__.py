"""Native (Rust) kernels for beaver. See beaver.data.kernels / reader / expr for the Python API."""

from ._core import (
    eval_program,
    num_threads,
    pad_and_stack,
    parquet_num_rows,
    read_parquet,
    read_root,
    read_root_many,
    root_tree_meta,
)

__all__ = [
    "eval_program",
    "num_threads",
    "pad_and_stack",
    "parquet_num_rows",
    "read_parquet",
    "read_root",
    "read_root_many",
    "root_tree_meta",
]
