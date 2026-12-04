"""Damaged inputs and interrupted runs, side by side with weaver.

Where weaver copes (an unreadable file among good ones), beaver must yield exactly weaver's
batches. Where weaver fails (a fetch the selection empties, a checkpoint save cut short), weaver
must still fail that way, so these tests notice if a weaver release changes it.
"""

import pytest

from tests.benchmarks_data import make_jetclass_file, make_jetclass_root
from tests.test_faults import (
    CONFIG,
    N,
    damage,
    disk_full_while_saving_the_best,
    load,
)

from .conftest import require_weaver
from .test_dataset import assert_same, batches, config_copy

require_weaver()


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    d = tmp_path_factory.mktemp("good")
    files = {"parquet": [], "root": []}
    for i in range(3):
        make_jetclass_file(d / f"good_{i}.parquet", N, seed=i)
        make_jetclass_root(d / f"good_{i}.root", N, seed=i)
        files["parquet"].append(str(d / f"good_{i}.parquet"))
        files["root"].append(str(d / f"good_{i}.root"))
    return files


MODES = {
    "train": dict(for_training=True, load_range_and_fraction=((0, 1), 1, 1), fetch_step=0.5),
    "test": dict(
        for_training=False,
        load_range_and_fraction=((0, 1), 1, 1),
        fetch_by_files=True,
        fetch_step=1,
    ),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("fmt", ["parquet", "root"])
@pytest.mark.parametrize("kind", ["empty", "garbage"])
def test_unreadable_file_same_batches_as_weaver(kind, fmt, mode, good, tmp_path):
    bad = damage(kind, fmt, good, tmp_path / f"broken.{fmt}")
    files = [good[fmt][0], str(bad), *good[fmt][1:]]
    kw = MODES[mode]
    if mode == "test":
        # one file per fetch (how --predict loads): weaver stops at the file it can't read, and
        # so must beaver, rather than leave its jets out of the predictions
        for pkg in ("weaver", "beaver"):
            with pytest.raises(RuntimeError, match=r"Zero entries loaded .*broken\."):
                batches(pkg, config_copy(tmp_path, pkg), files, n=1000, **kw)
        return
    ref = batches("weaver", config_copy(tmp_path, "w"), files, n=1000, **kw)
    new = batches("beaver", config_copy(tmp_path, "b"), files, n=1000, **kw)
    assert len(ref) > 3
    assert_same(ref, new)


def test_weaver_crashes_on_a_fetch_the_selection_empties(good, tmp_path):
    import awkward as ak

    jets = ak.from_parquet(good["parquet"][1])
    jets["jet_pt"] = jets["jet_pt"] * 0
    no_pass = tmp_path / "no_pass.parquet"
    ak.to_parquet(jets, no_pass)
    files = [good["parquet"][0], str(no_pass), good["parquet"][2]]
    select = CONFIG.replace("selection:\n", "selection: jet_pt > 100\n", 1)
    kw = MODES["test"]
    with pytest.raises(ValueError, match="not enough values to unpack"):
        batches("weaver", config_copy(tmp_path, "w", select), files, n=1000, **kw)
    new = batches("beaver", config_copy(tmp_path, "b", select), files, n=1000, **kw)
    assert sum(len(b[1]["_label_"]) for b in new) == 2 * N
    # and through a fresh interpreter, with DataLoader workers
    kw = {"for_training": False, "fetch_by_files": True, "fetch_step": 1}
    rc, out, entries = load(tmp_path, files, workers=2, config=select, kw=kw)
    assert rc == 0 and entries == 2 * N, out[-3000:]


def test_weaver_truncates_the_best_checkpoint_on_a_full_disk(good, tmp_path):
    """beaver keeps the previous one (tests/test_faults.py)."""
    assert disk_full_while_saving_the_best(tmp_path, good, prog="weaver") == [
        "net_best_epoch_state.pt"
    ]
