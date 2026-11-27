"""weaver's distributed run must reach the test phase without hanging.

weaver sends ranks != 0 home before testing, but its evaluate functions all_gather every batch
while the process group is still up, so rank 0 waits forever (NCCL kills it after 10 minutes).
beaver leaves the group on all ranks first. Reproduced here on CPU with gloo, 2 processes.
"""

import multiprocessing as mp
import os
import socket

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="needs torch.distributed with gloo",
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank(rank, port, use_fix, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
    from beaver.train import _leave_distributed
    from beaver.utils.nn.tools import AllGather

    # validation: both ranks gather, as in training
    x = AllGather.apply(torch.full((2,), float(rank)))
    assert x.tolist() == [0.0, 0.0, 1.0, 1.0]
    if use_fix:
        if _leave_distributed(rank):
            return
    elif rank != 0:  # what weaver does
        return
    # rank 0 tests alone: weaver's evaluate gathers every batch
    out.put(AllGather.apply(torch.ones(3)).shape[0])


def run(use_fix, timeout):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_rank, args=(r, port, use_fix, out)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout)
    hung = any(p.is_alive() for p in procs)
    for p in procs:
        if p.is_alive():
            p.kill()
    return hung, (out.get(timeout=1) if not out.empty() else None)


def test_rank0_tests_alone_after_leaving_the_group():
    hung, n = run(use_fix=True, timeout=180)  # generous: 2 spawned processes on a busy CI runner
    assert not hung and n == 3  # a local, ungathered batch


def test_weaver_logic_hangs_without_the_fix():
    hung, n = run(use_fix=False, timeout=15)
    assert hung or n is None  # gloo either blocks or errors once rank 1 is gone
