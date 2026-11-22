"""In-process prefetching loader.

With the rust backend the expensive work (parquet decode, expressions, padding) runs in
parallel native code that releases the GIL, so a background *thread* can produce batches while
the training loop runs, avoiding the per-batch inter-process copies of DataLoader workers.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator
from typing import Any

import torch

_END = object()


class ThreadedLoader:
    """Iterate ``dataset`` in a background thread, keeping up to ``prefetch`` batches ready.

    Optionally pins batch tensors (for faster, asynchronous host-to-GPU copies).
    """

    def __init__(self, dataset: Iterable, prefetch: int = 8, pin_memory: bool = False):
        self.dataset = dataset
        self.prefetch = max(1, prefetch)
        self.pin_memory = pin_memory and torch.cuda.is_available()

    def __iter__(self) -> Iterator[Any]:
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def produce() -> None:
            try:
                for item in self.dataset:
                    if self.pin_memory:
                        item = _pin(item)
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                q.put(_END)
            except BaseException as e:  # surface producer errors in the consumer
                q.put(e)

        t = threading.Thread(target=produce, name="beaver-prefetch", daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            t.join(timeout=5)


def _pin(item):
    inputs, label, observers = item
    return {k: v.pin_memory() for k, v in inputs.items()}, label.pin_memory(), observers
