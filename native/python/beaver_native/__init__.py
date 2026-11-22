"""Native (Rust) kernels for beaver. See beaver.data.kernels for the Python API."""

from ._core import num_threads, pad_and_stack

__all__ = ["num_threads", "pad_and_stack"]
