"""beaver.utils.dataset.SimpleIterDataset must yield exactly what weaver's does.

Same files, same config, same seeds: weaver's per-sample stream collated by a DataLoader is compared
with beaver's per-sample stream (same DataLoader) and with beaver's batched mode
(``yield_batches=True``, ``DataLoader(batch_size=None)``). Every X/y/Z tensor must be identical.
"""

import shutil
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import torch

from tests.benchmarks_data import make_jetclass_file

from .conftest import require_weaver

require_weaver()

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("jc")
    paths = []
    for i, n in enumerate([2500, 1700, 3100, 2200]):
        p = d / f"jc_{i}.parquet"
        make_jetclass_file(p, n, seed=i)
        paths.append(str(p))
    return paths


def config_copy(tmp_path, tag, text=None):
    """Each package gets its own copy: weaver writes *.auto.yaml next to the config."""
    d = tmp_path / tag
    d.mkdir()
    p = d / "data.yaml"
    if text is None:
        shutil.copy(ROOT / "examples" / "jetclass" / "data.yaml", p)
    else:
        p.write_text(text)
    return str(p)


def batches(
    pkg, cfg, files, *, batched=False, n=12, batch_size=128, workers=0, seed=7, mp="fork", **kw
):
    if pkg == "weaver":
        from weaver.utils.dataset import SimpleIterDataset
    else:
        from beaver.utils.dataset import SimpleIterDataset
    np.random.seed(seed)
    torch.manual_seed(seed)
    extra = dict(yield_batches=True) if batched else {}
    ds = SimpleIterDataset({"_": list(files)}, cfg, batch_size=batch_size, **kw, **extra)
    drop_last = kw.get("for_training", True)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None if batched else batch_size,
        drop_last=False if batched else drop_last,
        num_workers=workers,
        persistent_workers=workers > 0,
        multiprocessing_context=mp if workers else None,
    )
    out = []
    for i, b in enumerate(loader):
        out.append(b)
        if i + 1 >= n:
            break
    return out


def assert_same(a, b):
    assert len(a) == len(b), (len(a), len(b))
    for i, (ba, bb) in enumerate(zip(a, b, strict=True)):
        for part_a, part_b in zip(ba, bb, strict=True):
            assert part_a.keys() == part_b.keys()
            for k in part_a:
                x, y = part_a[k], part_b[k]
                if isinstance(x, ak.Array):
                    assert ak.to_list(x) == ak.to_list(y), (i, k)
                else:
                    assert x.dtype == y.dtype and x.shape == y.shape, (i, k, x.dtype, y.dtype)
                    torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True, msg=f"{i} {k}")


CASES = {
    "train": dict(for_training=True, load_range_and_fraction=((0, 0.8), 1, 1), fetch_step=0.3),
    "train-fraction": dict(
        for_training=True, load_range_and_fraction=((0, 0.8), 0.5, 1), fetch_step=0.1
    ),
    "train-by-files": dict(
        for_training=True,
        load_range_and_fraction=((0, 1), 1, 1),
        fetch_by_files=True,
        fetch_step=1,
    ),
    "train-split": dict(for_training=True, load_range_and_fraction=((0, 1), 1, 2), fetch_step=0.5),
    # weaver's own output is not reproducible in infinity mode with its background prefetch thread
    # (two weaver runs with one seed differ), so compare the synchronous iteration
    "infinite": dict(
        for_training=True,
        load_range_and_fraction=((0, 0.8), 1, 1),
        fetch_step=0.2,
        infinity_mode=True,
        async_load=False,
    ),
    "in-memory": dict(
        for_training=True,
        load_range_and_fraction=((0, 0.8), 1, 1),
        fetch_step=1.0,
        in_memory=True,
    ),
    "val": dict(for_training=True, load_range_and_fraction=((0.8, 1), 1, 1), fetch_step=0.5),
    "test": dict(
        for_training=False,
        load_range_and_fraction=((0, 1), 1, 1),
        fetch_by_files=True,
        fetch_step=1,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_same_batches_as_weaver(case, batched, files, tmp_path):
    kw = CASES[case]
    n = 60 if kw.get("in_memory") or kw.get("infinity_mode") else 1000  # finite: run to the end
    ref = batches("weaver", config_copy(tmp_path, "w"), files, n=n, **kw)
    new = batches("beaver", config_copy(tmp_path, "b"), files, batched=batched, n=n, **kw)
    assert len(ref) > 3
    assert_same(ref, new)


@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_same_batches_with_workers(batched, files, tmp_path):
    kw = CASES["train"]
    ref = batches("weaver", config_copy(tmp_path, "w"), files, workers=2, n=1000, **kw)
    new = batches(
        "beaver", config_copy(tmp_path, "b"), files, batched=batched, workers=2, n=1000, **kw
    )
    assert_same(ref, new)


def test_beaver_workers_start_with_spawn(files, tmp_path):
    """weaver's DataConfig recurses forever when unpickled in a spawned worker; beaver's does not."""
    kw = CASES["train"]
    spawned = batches("beaver", config_copy(tmp_path, "s"), files, workers=2, n=6, mp="spawn", **kw)
    forked = batches("beaver", config_copy(tmp_path, "f"), files, workers=2, n=6, mp="fork", **kw)
    assert len(spawned) == 6
    # worker seeds come from the parent, so the start method does not change the data
    assert_same(forked, spawned)


@pytest.mark.parametrize("workers", [0, 2])
def test_single_file_partial_fetch(workers, files, tmp_path, monkeypatch):
    """A fetch slicing one file (e.g. one file per worker) crashes weaver's numba kernel
    ("could not broadcast input array"); beaver handles it, identically on both backends."""
    from beaver.data.kernels import available_backends

    kw = dict(for_training=True, load_range_and_fraction=((0, 0.8), 1, 1), fetch_step=0.3)
    one = files[:1] if workers == 0 else files[:2]  # 2 workers -> one file each
    out = {}
    for backend in available_backends():
        monkeypatch.setenv("BEAVER_BACKEND", backend)
        out[backend] = batches(
            "beaver", config_copy(tmp_path, backend), one, workers=workers, n=1000, **kw
        )
        assert len(out[backend]) >= 10
    if len(out) == 2:
        assert_same(out["weaver"], out["rust"])


@pytest.mark.parametrize("pad_mode", ["constant", "wrap"])
def test_finalize_matches_weaver_fused_and_fallback_paths(pad_mode, monkeypatch):
    """Both of weaver's finalize paths, with NaN and +-inf, standardized and raw variables.

    Group `a` has packed columns with identical offsets (weaver fuses it: inf kept). Group `b` mixes
    a column sliced out of a larger buffer (offsets start mid-buffer) with a derived one (offsets
    from 0): weaver runs its per-variable fallback there (inf -> float32 max). beaver must match both.
    """
    import weaver.utils.dataset as wds
    from weaver.utils.data.config import DataConfig as WDC

    import beaver.utils.dataset as bds
    from beaver.data.kernels import available_backends
    from beaver.utils.data.config import DataConfig as BDC

    rng = np.random.default_rng(0)
    counts = rng.integers(0, 9, 400)
    full = ak.unflatten(rng.normal(size=int(counts.sum())).astype(np.float32), counts)
    vals = ak.to_numpy(ak.flatten(full)).copy()
    vals[::7] = np.nan
    vals[3::11] = np.inf
    vals[5::13] = -np.inf
    full = ak.unflatten(vals, counts)
    sliced = full[100:300]  # raw-column-like: offsets start mid-buffer
    packed = ak.to_packed(sliced)
    table = ak.Array(
        {
            "x1": packed,
            "y1": packed * 2,
            "x2": sliced,
            "y2": sliced + 1,  # derived: fresh buffer, offsets from 0
            "label": np.zeros(200, dtype=np.int64),
        }
    )
    opts = dict(
        inputs={
            "a": dict(length=6, pad_mode=pad_mode, vars=[["x1", None], ["y1", 0.5, 2.0, -1, 1, 7]]),
            "b": dict(length=6, pad_mode=pad_mode, vars=[["x2", None], ["y2", None]]),
        },
        labels=dict(type="custom", value=dict(label="label")),
    )
    ref = wds._finalize_inputs(table, WDC(print_info=False, **opts))
    for backend in available_backends():
        monkeypatch.setenv("BEAVER_BACKEND", backend)
        new = bds._finalize_inputs(table, BDC(print_info=False, **opts))
        assert ref.keys() == new.keys()
        for k in ref:
            np.testing.assert_array_equal(new[k], ref[k], err_msg=f"{backend} {k}")
    assert np.isinf(ref["_a"]).any() and not np.isinf(ref["_b"]).any()  # both paths exercised


AUTO_REWEIGHT_CFG = """
selection: (jet_sdmass > 5)
new_variables:
   part_mask: ak.ones_like(part_energy)
   part_pt: np.hypot(part_px, part_py)
   part_pt_log: np.log(part_pt)
   part_e_log: np.log(part_energy)
   part_d0: np.tanh(part_d0val)
preprocess:
  method: auto
  data_fraction: 0.5
inputs:
   pf_points:
      length: 64
      pad_mode: wrap
      vars:
         - [part_deta, null]
         - [part_dphi, null]
   pf_features:
      length: 64
      pad_mode: wrap
      vars:
         - part_pt_log
         - part_e_log
         - [part_charge, null]
         - [part_d0, null]
         - part_d0err
         - [part_deta, null]
   pf_mask:
      length: 64
      pad_mode: constant
      vars:
         - [part_mask, null]
labels:
   type: simple
   value: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
observers:
   - jet_sdmass
weights:
   use_precomputed_weights: false
   reweight_method: flat
   reweight_vars:
      jet_sdmass: [5, 40, 80, 120, 200, 400]
      jet_eta: [-3, -1, 0, 1, 3]
   reweight_classes: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
   class_weights: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
   reweight_threshold: 15
"""


@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_auto_standardization_and_reweighting(batched, files, tmp_path):
    """AutoStandardizer + WeightMaker write the same *.auto.yaml; reweighted batches are identical."""
    import yaml

    kw = dict(for_training=True, load_range_and_fraction=((0, 0.8), 1, 1), fetch_step=0.5)
    cw = config_copy(tmp_path, "w", AUTO_REWEIGHT_CFG)
    cb = config_copy(tmp_path, "b", AUTO_REWEIGHT_CFG)
    ref = batches("weaver", cw, files, n=1000, **kw)
    new = batches("beaver", cb, files, batched=batched, n=1000, **kw)
    assert len(ref) > 3
    assert_same(ref, new)
    auto_w = list(Path(cw).parent.glob("*.auto.yaml"))
    auto_b = list(Path(cb).parent.glob("*.auto.yaml"))
    assert len(auto_w) == len(auto_b) == 1 and auto_w[0].name == auto_b[0].name
    assert yaml.safe_load(auto_w[0].read_text()) == yaml.safe_load(auto_b[0].read_text())


@pytest.mark.parametrize("workers", [0, 2])
def test_same_batches_from_root_files_across_fetches(workers, tmp_path_factory, tmp_path):
    """JetClass is ROOT: beaver keeps the files open across fetches and must still match weaver."""
    import uproot

    d = tmp_path_factory.mktemp("jcroot")
    files = []
    for i, n in enumerate([2500, 1700, 3100, 2200]):
        pq = d / f"jc_{i}.parquet"
        make_jetclass_file(pq, n, seed=i)
        table = ak.from_parquet(pq)
        with uproot.recreate(d / f"jc_{i}.root") as f:
            # a classic TTree like JetClass's (uproot >= 5.7 writes an RNTuple for f["tree"] = ...)
            tree = f.mktree("tree", {k: table[k].type.content for k in table.fields})
            tree.extend({k: table[k] for k in table.fields})
        files.append(str(d / f"jc_{i}.root"))
    kw = dict(for_training=True, load_range_and_fraction=((0, 0.8), 1, 1), fetch_step=0.1)
    ref = batches("weaver", config_copy(tmp_path, "w"), files, workers=workers, n=1000, **kw)
    new = batches(
        "beaver", config_copy(tmp_path, "b"), files, batched=True, workers=workers, n=1000, **kw
    )
    assert len(ref) > 10  # 8 fetches
    assert_same(ref, new)


@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_fetch_emptied_by_selection_is_skipped(batched, tmp_path):
    """weaver crashes ("not enough values to unpack") when a selection removes every event of a
    fetch; beaver moves on to the next fetch, giving the batches of the files that pass."""
    passing = str(tmp_path / "pass.parquet")
    failing = str(tmp_path / "fail.parquet")
    make_jetclass_file(passing, 900, seed=1)
    make_jetclass_file(failing, 700, seed=2)
    t = ak.from_parquet(failing)
    ak.to_parquet(ak.with_field(t, t["jet_pt"] * 0 + 100.0, "jet_pt"), failing)
    text = (ROOT / "examples" / "jetclass" / "data.yaml").read_text()
    text = text.replace("selection:\n", "selection: jet_pt > 300\n", 1)
    kw = dict(
        for_training=False,
        load_range_and_fraction=((0, 1), 1, 1),
        fetch_by_files=True,
        fetch_step=1,
    )
    with pytest.raises(ValueError, match="not enough values to unpack"):
        batches("weaver", config_copy(tmp_path, "w", text), [failing, passing], n=1000, **kw)
    ref = batches("weaver", config_copy(tmp_path, "wp", text), [passing], n=1000, **kw)
    new = batches(
        "beaver",
        config_copy(tmp_path, "b", text),
        [failing, passing],
        batched=batched,
        n=1000,
        **kw,
    )
    assert len(ref) > 3
    assert_same(ref, new)
