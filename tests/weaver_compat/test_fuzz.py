"""Differential fuzzing: random data configs, files and loader options, beaver against weaver.

weaver-core 0.5.5 is the oracle. For every generated scenario:
- if weaver yields batches, beaver must yield exactly the same ones (same X/y/Z, bit for bit);
- if weaver raises, beaver may raise or succeed (it fixes some weaver crashes), but must not hang.

The scenarios aim at the corners hand-written tests miss: empty files and empty jets, NaN/±inf and
huge values, int/bool/float64 columns, chained new_variables, selections that drop everything,
auto standardization, clipping with min > max, zero scales, reweighting, tiny fetch steps, batch
size 1, file splits and fractions, and DataLoader workers.

CI runs a few dozen examples. For a long campaign:
    BEAVER_FUZZ_EXAMPLES=250 BEAVER_FUZZ_SHARDS=8 pytest tests/weaver_compat/test_fuzz.py -n 8
A failure prints the scenario (and hypothesis' reproduce blob); add it to REGRESSIONS below.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import yaml
from hypothesis import HealthCheck, currently_in_test_context, given, settings
from hypothesis import event as _event
from hypothesis import note as _note
from hypothesis import strategies as st

from .conftest import require_weaver
from .test_dataset import assert_same, batches

require_weaver()

EXAMPLES = int(os.environ.get("BEAVER_FUZZ_EXAMPLES", "30"))
SHARDS = int(os.environ.get("BEAVER_FUZZ_SHARDS", "1"))  # independent runs, for pytest -n
SPECIAL = [np.nan, np.inf, -np.inf, 0.0, 1e30, -1e30, 1e-30, -0.0]
JAG = ["p0", "p1", "p2", "p3"]
FLAT = ["f0", "f1", "f2"]


@dataclass
class Scenario:
    fmt: str
    rows: list[int]
    max_count: int
    dtypes: dict[str, str]
    special_rate: float
    bad_label_rate: float
    nclass: int
    config: dict
    loader: dict
    workers: int
    batched: bool
    seed: int
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# data


def write_files(sc: Scenario, d: Path) -> list[str]:
    paths = []
    for i, n in enumerate(sc.rows):
        rng = np.random.default_rng(sc.seed * 100 + i)
        counts = rng.integers(0, sc.max_count + 1, n)
        tot = int(counts.sum())
        cols = {}
        for name in JAG + FLAT:
            size = tot if name in JAG else n
            dt = np.dtype(sc.dtypes[name])
            if dt.kind == "f":
                x = rng.normal(0.5, 1.5, size)
                if sc.special_rate and size:
                    hit = rng.random(size) < sc.special_rate
                    x[hit] = rng.choice(SPECIAL, hit.sum())
                with np.errstate(over="ignore"):
                    x = x.astype(dt)
            elif dt.kind == "b":
                x = rng.random(size) < 0.5
            else:
                x = rng.integers(-3, 50, size).astype(dt)
            cols[name] = ak.unflatten(ak.Array(x), counts) if name in JAG else ak.Array(x)
        lab = rng.integers(0, sc.nclass, n)
        bad = rng.random(n) < sc.bad_label_rate
        for c in range(sc.nclass):
            cols[f"label_{c}"] = ak.Array(((lab == c) & ~bad).astype(np.float32))
        table = ak.Array(cols)
        if sc.fmt == "parquet":
            p = d / f"f{i}.parquet"
            ak.to_parquet(table, p, row_group_size=max(1, n // 3) if n else 1)
        else:
            import uproot

            p = d / f"f{i}.root"
            with uproot.recreate(p) as f:
                tree = f.mktree("tree", {k: table[k].type.content for k in table.fields})
                for start in range(0, n, 37):
                    tree.extend({k: table[k][start : start + 37] for k in table.fields})
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------------------------
# strategies

finite = st.sampled_from([-2.0, -0.5, 0.0, 0.3, 1.0, 4.0])


@st.composite
def jag_expr(draw, jag_vars, flat_vars, depth=0):
    if depth >= 2 or draw(st.integers(0, 2)) == 0:
        return draw(st.sampled_from(jag_vars))
    kind = draw(st.integers(0, 4))
    a = draw(jag_expr(jag_vars, flat_vars, depth + 1))
    if kind == 0:
        fn = draw(st.sampled_from(["np.log", "np.exp", "np.abs", "np.sqrt", "np.tanh", "np.sin"]))
        return f"{fn}({a})"
    if kind == 1:
        b = draw(jag_expr(jag_vars, flat_vars, depth + 1))
        return f"({a} {draw(st.sampled_from(['+', '-', '*', '/']))} {b})"
    if kind == 2 and flat_vars:
        f = draw(st.sampled_from(flat_vars))
        return f"({a} {draw(st.sampled_from(['+', '*', '/']))} {f})"
    if kind == 3:
        b = draw(jag_expr(jag_vars, flat_vars, depth + 1))
        return f"np.hypot({a}, {b})"
    return f"ak.ones_like({a})"


@st.composite
def flat_expr(draw, jag_vars, flat_vars):
    kind = draw(st.integers(0, 3))
    if kind == 0:
        return f"ak.num({draw(st.sampled_from(jag_vars))}, axis=1)"
    if kind == 1:
        return f"ak.sum({draw(st.sampled_from(jag_vars))}, axis=1)"
    a, b = draw(st.sampled_from(flat_vars)), draw(st.sampled_from(flat_vars))
    return f"({a} {draw(st.sampled_from(['+', '-', '*', '/']))} {b})"


@st.composite
def var_entry(draw, name, auto):
    form = draw(st.integers(0, 5))
    if form == 0:
        return [name]
    if form == 1:
        return [name, None]
    center = draw(st.one_of(finite, st.just("auto") if auto else finite))
    scale = draw(st.sampled_from([1.0, 0.5, 2.0, -1.0, 0.0]))
    entry = [name, center, scale]
    if form >= 4:
        lo, hi = draw(finite), draw(finite)
        entry += [lo, hi]
    if form == 5:
        entry.append(draw(st.sampled_from([0, -1, 5])))
    return entry


@st.composite
def scenarios(draw):
    fmt = draw(st.sampled_from(["parquet", "parquet", "root"]))
    nfiles = draw(st.sampled_from([2, 3, 1]))
    rows = draw(
        st.lists(st.sampled_from([60, 211, 60, 211, 9, 1, 0]), min_size=nfiles, max_size=nfiles)
    )
    dtypes = {
        n: draw(st.sampled_from(["float32", "float32", "float64", "int32", "int64"])) for n in JAG
    }
    dtypes |= {n: draw(st.sampled_from(["float32", "float64", "int64", "bool"])) for n in FLAT}
    nclass = draw(st.integers(2, 4))
    labels = [f"label_{c}" for c in range(nclass)]

    jag_vars, flat_vars = list(JAG), [f for f in FLAT if dtypes[f] != "bool"] or ["f0"]
    new_vars = {}
    for i in range(draw(st.integers(0, 4))):
        if draw(st.booleans()):
            name = f"nj{i}"
            new_vars[name] = draw(jag_expr(jag_vars, flat_vars))
            jag_vars.append(name)
        else:
            name = f"nf{i}"
            new_vars[name] = draw(flat_expr(jag_vars, flat_vars))
            flat_vars.append(name)

    auto = draw(st.booleans())
    inputs = {}
    # weaver rejects one variable with different settings in two groups, so groups don't share
    pool = list(draw(st.permutations(jag_vars)))
    for g in range(draw(st.integers(1, min(3, len(pool))))):
        mask = draw(st.integers(0, 4)) == 0
        gname = f"g{g}_mask" if mask else f"g{g}"
        k = draw(st.integers(1, max(1, min(4, len(pool) - (2 - g)))))
        names, pool = pool[:k], pool[k:]
        if not names:
            break
        inputs[gname] = {
            "length": draw(st.sampled_from([16, 64, 3, 1])),
            "pad_mode": "constant" if mask else draw(st.sampled_from(["constant", "wrap"])),
            "vars": [draw(var_entry(n, auto)) for n in names],
        }

    config = {
        "treename": "tree" if fmt == "root" else None,
        "selection": draw(
            st.sampled_from(
                [
                    None,
                    f"ak.num({JAG[0]}, axis=1) > 2",
                    f"({FLAT[0]} > 0.2) | (ak.num({JAG[1]}, axis=1) == 0)",
                    f"ak.num({JAG[0]}, axis=1) > 10000",  # drops everything
                ]
            )
        ),
        "new_variables": new_vars,
        "preprocess": {
            "method": "auto" if auto else "manual",
            "data_fraction": draw(st.sampled_from([0.1, 0.5, 1.0])),
        },
        "inputs": inputs,
        "labels": {"type": "simple", "value": labels},
    }
    z = draw(st.lists(st.sampled_from(flat_vars), max_size=2, unique=True))
    if z:
        config["observers" if draw(st.booleans()) else "monitor_variables"] = z

    for_training = draw(st.booleans())
    rv = [f for f in FLAT if dtypes[f] != "bool"][:2]  # weaver reweights in exactly 2 variables
    if for_training and len(rv) == 2 and draw(st.integers(0, 3)) == 0:
        config["weights"] = {
            "use_precomputed_weights": False,
            "reweight_method": draw(st.sampled_from(["flat", "ref"])),
            "reweight_vars": {v: sorted({-1.0, 0.0, 0.5, 1.0, draw(finite)}) for v in rv},
            "reweight_classes": labels,
            "class_weights": [1.0] * (nclass - 1) + [draw(st.sampled_from([0.5, 1.0, 3.0]))],
            "reweight_threshold": draw(st.sampled_from([0, 1, 10])),
            "reweight_discard_under_overflow": draw(st.booleans()),
        }

    fetch_by_files = draw(st.booleans())
    loader = {
        "for_training": for_training,
        "load_range_and_fraction": (
            draw(st.sampled_from([(0, 1)] * 3 + [(0, 0.8), (0.8, 1)] * 2 + [(0.3, 0.31)])),
            draw(st.sampled_from([1, 1, 0.5])),
            draw(st.sampled_from([1, 1, 2])),
        ),
        "fetch_by_files": fetch_by_files,
        "fetch_step": draw(st.sampled_from([1, 2]))
        if fetch_by_files
        else draw(st.sampled_from([0.3, 1.0, 0.05])),
        "file_fraction": draw(st.sampled_from([1, 1, 1, 0.5])),
        "batch_size": draw(st.sampled_from([64, 7, 1])),
    }
    return Scenario(
        fmt=fmt,
        rows=rows,
        max_count=draw(st.sampled_from([5, 40, 5, 40, 1, 0])),
        dtypes=dtypes,
        special_rate=draw(st.sampled_from([0.0, 0.02, 0.0, 0.3])),
        bad_label_rate=draw(st.sampled_from([0.0, 0.0, 0.1])),
        nclass=nclass,
        config=config,
        loader=loader,
        workers=draw(st.sampled_from([0, 0, 0, 2]))
        if nfiles > 1
        else draw(st.sampled_from([0, 0, 0, 0, 0, 2])),
        batched=draw(st.booleans()),
        seed=draw(st.integers(0, 2**16)),
    )


# ---------------------------------------------------------------------------------------------
# runner


def note(msg):
    if currently_in_test_context():
        _note(msg)


def event(msg):
    if currently_in_test_context():
        _event(msg)


def _write_config(d: Path, tag: str, config: dict) -> str:
    sub = d / tag
    sub.mkdir()
    p = sub / "data.yaml"
    p.write_text(
        yaml.safe_dump({k: v for k, v in config.items() if v is not None}, sort_keys=False)
    )
    return str(p)


def _run(pkg, cfg, files, sc: Scenario):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return batches(
            pkg,
            cfg,
            files,
            batched=sc.batched and pkg == "beaver",
            n=400,
            workers=sc.workers,
            seed=sc.seed,
            **sc.loader,
        )


def check(sc: Scenario):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        files = write_files(sc, d)
        note(repr(sc))
        try:
            ref = _run("weaver", _write_config(d, "w", sc.config), files, sc)
        except Exception as e:  # noqa: BLE001
            ref, ref_err = None, e
        try:
            new = _run("beaver", _write_config(d, "b", sc.config), files, sc)
        except Exception as e:  # noqa: BLE001
            new, new_err = None, e
        if ref is None:
            note(f"weaver raised {type(ref_err).__name__}: {ref_err}")
            event(f"weaver raised {type(ref_err).__name__}: {str(ref_err)[:70]}")
            event(
                f"beaver raised {type(new_err).__name__}: {str(new_err)[:70]}"
                if new is None
                else "beaver succeeded where weaver raised"
            )
            return  # beaver may fix the crash or raise too; either way it returned
        if new is None:
            raise AssertionError(
                f"weaver yielded {len(ref)} batches but beaver raised "
                f"{type(new_err).__name__}: {new_err}"
            ) from new_err
        event(f"compared, {'no' if not ref else 'some'} batches")
        assert_same(ref, new)


@pytest.mark.timeout(max(600, 30 * EXAMPLES))
@settings(
    max_examples=EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    print_blob=True,
)
@pytest.mark.parametrize("shard", range(SHARDS))
@given(sc=scenarios())
def test_beaver_matches_weaver_on_random_scenarios(shard, sc):
    check(sc)


# Scenarios the fuzzer found: each failed before its fix. Kept as plain regression tests.
_FALLBACK = dict(
    fmt="parquet",
    rows=[60, 60],
    max_count=5,
    special_rate=0.0,
    bad_label_rate=0.0,
    nclass=2,
    workers=0,
    batched=False,
    seed=0,
    loader={
        "for_training": False,
        "load_range_and_fraction": ((0.8, 1), 1, 1),
        "fetch_by_files": True,
        "fetch_step": 1,
        "file_fraction": 1,
        "batch_size": 64,
    },
)


def _fallback_scenario(dtype, clip):
    """A group mixing a derived variable (offsets from 0) with a raw one read from the middle of
    a file (offsets from the slice): weaver standardizes it in its per-variable fallback."""
    dtypes = dict.fromkeys(JAG + FLAT, "float32") | {"p1": dtype}
    config = {
        "treename": None,
        "selection": None,
        "new_variables": {"nj0": "np.log(p0)"},
        "preprocess": {"method": "manual", "data_fraction": 0.1},
        "inputs": {
            "g0": {
                "length": 16,
                "pad_mode": "constant",
                "vars": [["nj0"], ["p1", 0.3, 0.7, *clip]],
            }
        },
        "labels": {"type": "simple", "value": ["label_0", "label_1"]},
    }
    return Scenario(dtypes=dtypes, config=config, **_FALLBACK)


@pytest.mark.parametrize("clip", [(-5.0, 5.0), (-0.5, -2.0)], ids=["clip", "min>max"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_fallback_group_standardization(dtype, clip):
    """weaver's fallback standardizes float64/int columns in float64 and clips with np.clip; beaver
    differed in the last bit (float32 arithmetic) and when min > max (if/elif clipping)."""
    check(_fallback_scenario(dtype, clip))
