"""Native (Rust) components must reproduce the Python reference: reader, expressions, metrics, finalize."""

import awkward as ak
import numpy as np
import pytest

from beaver.config.data_config import DataConfig
from beaver.data.expr import (
    Unsupported,
    build_new_variables,
    compile_program,
    evaluate,
    native_new_variables,
)
from beaver.data.kernels import available_backends
from beaver.data.preprocess import finalize
from beaver.data.reader import FileReader

pytestmark = pytest.mark.skipif(
    "rust" not in available_backends(), reason="beaver_native not installed"
)


def assert_same_column(a, b, exact=True):
    if isinstance(a, ak.Array) and a.ndim == 2:
        np.testing.assert_array_equal(ak.to_numpy(ak.num(a)), ak.to_numpy(ak.num(b)))
        a, b = ak.to_numpy(ak.flatten(a)), ak.to_numpy(ak.flatten(b))
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if exact:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-5, equal_nan=True)


# ------------------------------------------------------------------------------------------ reader


def test_reader_matches_python_across_files_and_row_groups(toy_files):
    r = FileReader()
    reads = [
        (toy_files["train"][0], 37, 412),
        (toy_files["train"][1], 0, 1200),
        (toy_files["train"][2], 1150, 1200),
    ]
    cols = ["part_px", "part_energy", "jet_label"]
    py = r.read_many(reads, cols, backend="python")
    rs = r.read_many(reads, cols, backend="rust")
    for c in cols:
        assert_same_column(py[c], rs[c])
    assert rs["part_px"].type.content.content.primitive == "float32"
    assert rs["jet_label"].type.content.primitive == "int64"


def test_reader_rejects_missing_column(toy_files):
    with pytest.raises(ValueError, match="no column"):
        FileReader().read_many([(toy_files["val"][0], 0, 10)], ["nope"], backend="rust")


# ------------------------------------------------------------------------------------- expressions

EXPRESSIONS = [
    "np.log(part_pt)",
    "np.exp(-part_pt / 50)",
    "np.sqrt(part_pt) + 1",
    "np.abs(part_eta) * 2 - 1",
    "np.tanh(part_eta)",
    "np.hypot(part_px, part_py)",
    "np.arctan2(part_py, part_px)",
    "np.arcsinh(part_eta)",
    "(part_phi - jet_phi + np.pi) % (2 * np.pi) - np.pi",
    "part_pt / jet_pt",
    "jet_pt ** 0.5",
    "np.minimum(part_pt, 10.0)",
    "np.maximum(part_eta, -0.1)",
    "np.where(jet_eta < 0, -1.0, 1.0)",
    "np.where(part_pt > 20, part_pt, jet_pt)",
    "ak.sum(part_pt, axis=1)",
    "ak.num(part_pt)",
    "ak.ones_like(part_pt)",
    "(part_pt > 5) & (part_eta < 0.3)",
    "~(jet_pt > 100) | (jet_eta > 0)",
    "np.sign(part_eta)",
    "np.clip(jet_eta, -0.2, 0.2)",
    "-part_eta + 3",
]


@pytest.fixture(scope="module")
def expr_table(toy_files):
    t = FileReader().read(toy_files["train"][0], ["part_px", "part_py", "part_pz", "part_energy"])
    base = {
        "part_pt": "np.hypot(part_px, part_py)",
        "part_eta": "np.arcsinh(part_pz / part_pt)",
        "part_phi": "np.arctan2(part_py, part_px)",
        "jet_pt": "np.hypot(ak.sum(part_px, axis=1), ak.sum(part_py, axis=1))",
        "jet_eta": "np.arcsinh(ak.sum(part_pz, axis=1) / jet_pt) - 0.3",
        "jet_phi": "np.arctan2(ak.sum(part_py, axis=1), ak.sum(part_px, axis=1))",
    }
    return build_new_variables(dict(t), base)


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_expression_matches_numpy(expr_table, expr):
    ref = evaluate(expr, expr_table)
    got, _ = native_new_variables(dict(expr_table), {"out": expr}, None)
    if isinstance(ref, ak.Array) and ref.ndim == 1:
        ref = ak.to_numpy(ref)
    if np.isscalar(ref):
        ref = np.full(len(expr_table["jet_pt"]), ref)
    assert_same_column(ref, got["out"], exact=False)


def test_selection_mask_matches(expr_table):
    sel = "(jet_pt > 150) & (ak.num(part_pt) > 30)"
    ref = ak.to_numpy(evaluate(sel, expr_table)).astype(bool)
    _, mask = native_new_variables(dict(expr_table), {}, sel)
    np.testing.assert_array_equal(mask, ref)


@pytest.mark.parametrize(
    "expr",
    [
        "ak.max(part_pt, axis=1)",
        "part_pt[:, 0]",
        "len(part_pt)",
        "np.log(x, y)",
        "a if b else c",
        "1 < part_pt < 2",
    ],
)
def test_unsupported_constructs_are_rejected(expr):
    with pytest.raises(Unsupported):
        compile_program({"out": expr})


@pytest.mark.parametrize("cfg_name", ["top_landscape", "jetclass"])
def test_full_finalize_matches_python(cfg_name, examples_dir, toy_files, tmp_path):
    cfg = DataConfig.from_yaml(examples_dir / cfg_name / "data.yaml")
    if cfg_name == "jetclass":
        from tests.benchmarks_data import make_jetclass_file

        path = tmp_path / "jc.parquet"
        make_jetclass_file(path, 3000)
        files = [str(path)]
    else:
        files = toy_files["val"]
    r = FileReader()
    branches = sorted(cfg.get_load_branches(for_training=False))
    reads = [(f, 0, r.get_num_entries(f)) for f in files]
    py = finalize(
        r.read_many(reads, branches, backend="python"), cfg, for_training=False, backend="python"
    )
    rs = finalize(
        r.read_many(reads, branches, backend="rust"), cfg, for_training=False, backend="rust"
    )
    np.testing.assert_array_equal(py["label"], rs["label"])
    for g in cfg.inputs:
        np.testing.assert_allclose(py["inputs"][g], rs["inputs"][g], rtol=2e-5, atol=2e-5)
    for k in py["observers"]:
        np.testing.assert_allclose(py["observers"][k], rs["observers"][k], rtol=2e-5)


# ----------------------------------------------------------------------------------------- metrics


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_metrics_match_numpy(seed, monkeypatch):
    from beaver.training import metrics

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 20000)
    s = np.round(rng.normal(size=20000) + y, 2)  # rounding creates many ties
    monkeypatch.setenv("BEAVER_BACKEND", "python")
    ref_auc, ref_rej = metrics.roc_auc(y, s), metrics.rejection_at(s[y == 1], s[y == 0], 0.3)
    ref_q = np.percentile(s, [16, 50, 84])
    monkeypatch.setenv("BEAVER_BACKEND", "rust")
    assert metrics.roc_auc(y, s) == pytest.approx(ref_auc, abs=1e-12)
    assert metrics.rejection_at(s[y == 1], s[y == 0], 0.3) == ref_rej
    from beaver.data.kernels import _native

    np.testing.assert_allclose(
        _native.quantiles(s.astype(np.float64), [0.16, 0.5, 0.84]), ref_q, rtol=0, atol=1e-12
    )


# -------------------------------------------------------------------------------------------- fork


def _child_quantile(seed):
    import beaver_native

    # shuffled input: an already-sorted array lets the parallel sort return without
    # ever touching the thread pool
    v = np.random.default_rng(seed).permutation(200_000).astype(np.float64)
    return beaver_native.quantiles(v, [0.5])[0]


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork()")
def test_native_works_in_forked_child():
    """Linux DataLoader workers are forked: the native pool must not deadlock in them."""
    import multiprocessing

    import beaver_native

    # start the parent's thread pool and keep it busy-capable before forking
    beaver_native.quantiles(np.random.default_rng(0).normal(size=200_000), [0.5])
    with multiprocessing.get_context("fork").Pool(2) as p:
        got = p.map_async(_child_quantile, range(2)).get(timeout=60)
    assert got == [pytest.approx(99_999.5)] * 2
