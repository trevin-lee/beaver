"""Low open-file limits: beaver must train where weaver trains, with the same results.

Clusters often set RLIMIT_NOFILE to 1024 (sometimes hard). Beaver keeps ROOT files open between
fetches (weaver reopens them), so with more files than its cap it has to evict, not fail. Each
workflow here runs both command lines under a hard limit of 64 on 120 small files, so beaver's
cap (half the limit) is well below the number of files, and compares every output as
test_workflows does.
"""

import pytest

from tests.benchmarks_data import make_jetclass_file, make_jetclass_root

from . import test_workflows
from .test_workflows import Case, check_workflow

pytestmark = test_workflows.pytestmark  # weaver-core and the particle_transformer checkout

NOFILE = 64
CASES = [
    Case("nofile-root", fmt="root", nofile=NOFILE),
    Case(
        "nofile-root-workers", fmt="root", args=["--num-workers", "2"], start="fork", nofile=NOFILE
    ),
    Case("nofile-parquet-workers", args=["--num-workers", "2"], start="fork", nofile=NOFILE),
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
