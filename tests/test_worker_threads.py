"""DataLoader workers share the CPUs instead of each starting a Rust pool of one thread per core."""

import types

import pytest
import torch

from beaver.utils import dataset


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("BEAVER_WORKER_THREADS", raising=False)
    monkeypatch.setattr(dataset, "_available_cpus", lambda: 16)

    def as_worker(num_workers):
        info = types.SimpleNamespace(num_workers=num_workers, id=0)
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: info)

    return as_worker


@pytest.mark.parametrize("workers,threads", [(1, 16), (2, 8), (4, 4), (32, 1)])
def test_each_worker_gets_its_share(worker, workers, threads):
    worker(workers)
    dataset._size_worker_threads()
    assert dataset.os.environ["RAYON_NUM_THREADS"] == str(threads)


def test_cpu_training_asks_for_one_thread(worker, monkeypatch):
    worker(2)
    monkeypatch.setenv("BEAVER_WORKER_THREADS", "1")
    dataset._size_worker_threads()
    assert dataset.os.environ["RAYON_NUM_THREADS"] == "1"


def test_user_setting_wins(worker, monkeypatch):
    worker(2)
    monkeypatch.setenv("RAYON_NUM_THREADS", "3")
    monkeypatch.setenv("BEAVER_WORKER_THREADS", "1")
    dataset._size_worker_threads()
    assert dataset.os.environ["RAYON_NUM_THREADS"] == "3"


def test_main_process_untouched(monkeypatch):
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: None)
    dataset._size_worker_threads()
    assert "RAYON_NUM_THREADS" not in dataset.os.environ


class _PoolSize(torch.utils.data.IterableDataset):
    def __iter__(self):
        import beaver_native

        dataset._size_worker_threads()
        yield beaver_native.num_threads()


def test_real_workers_pool_follows_the_size(monkeypatch):
    pytest.importorskip("beaver_native")
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setenv("BEAVER_WORKER_THREADS", "2")
    loader = torch.utils.data.DataLoader(
        _PoolSize(), batch_size=None, num_workers=2, multiprocessing_context="fork"
    )
    assert list(loader) == [2, 2]
