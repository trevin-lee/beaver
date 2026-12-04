"""Low open-file limits: beaver must train where weaver trains, with the same results.

Clusters often set RLIMIT_NOFILE to 1024 (sometimes hard). Beaver keeps ROOT files open between
fetches (weaver reopens them), so with more files than its cap it has to evict, not fail. Each
workflow here runs both command lines under a low hard limit on 120 small files and compares every
output as test_workflows does. Without workers the limit is 64, so beaver's cap (half the limit) is
well below the number of files. With workers it is 256 (macOS's default soft limit): on Linux,
PyTorch passes each batch from a worker through a file descriptor, so at 64 weaver itself fails
("Too many open files. Communication with the workers is no longer possible").
"""

import pytest

from tests.benchmarks_data import make_jetclass_file, make_jetclass_root

from . import test_workflows
from .test_workflows import Case, check_workflow

pytestmark = test_workflows.pytestmark  # weaver-core and the particle_transformer checkout

NOFILE = 64
NOFILE_WORKERS = 256
CASES = [
    Case("nofile-root", fmt="root", nofile=NOFILE),
    Case(
        "nofile-root-workers",
        fmt="root",
        args=["--num-workers", "2"],
        start="fork",
        nofile=NOFILE_WORKERS,
    ),
    Case(
        "nofile-parquet-workers", args=["--num-workers", "2"], start="fork", nofile=NOFILE_WORKERS
    ),
]


@pytest.fixture(scope="module")
def many_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("many")
    sizes = {f"train_{i:03d}": 30 for i in range(120)} | {"test_a": 150, "test_b": 100}
    for i, (name, n) in enumerate(sizes.items()):
        make_jetclass_file(d / f"{name}.parquet", n, seed=i)
        make_jetclass_root(d / f"{name}.root", n, seed=i)
    return d


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_workflow_under_low_open_file_limit(case, many_files, tmp_path):
    check_workflow(case, many_files, tmp_path)
