"""Same results, faster: weaver workflows timed with weaver and with beaver dropped in.

Opt-in (timing needs a quiet machine): BEAVER_SPEED=1 pytest tests/weaver_compat/test_speed.py
Optional: BEAVER_SPEED_JETS (jets per file, default 20000), BEAVER_SPEED_FILES (default 8).

Each test times the part of a workflow beaver changes, with weaver's own settings, in alternating
order (weaver, beaver, beaver, weaver, ...) so neither package gets the warmer page cache, and keeps
each package's best of three rounds. It checks the results are the same and that beaver is faster by at
least `MIN_SPEEDUP` (see there: how much faster depends on the fetch size), floors under what
beaver measures so run-to-run noise doesn't fail them, but high enough that losing the fast path
does. Run it on a quiet machine: on a loaded one the timings say nothing. The measured numbers are printed (pytest -s) for the record.
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.benchmarks_data import make_jetclass_file, make_jetclass_h5, make_jetclass_root

from .conftest import require_weaver

require_weaver()
pytestmark = pytest.mark.skipif(
    os.environ.get("BEAVER_SPEED") != "1", reason="timing test: set BEAVER_SPEED=1"
)
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples" / "jetclass" / "data.yaml"  # ParT's JetClass_full.yaml
JETS = int(os.environ.get("BEAVER_SPEED_JETS", "20000"))
FILES = int(os.environ.get("BEAVER_SPEED_FILES", "8"))
MIN_SPEEDUP = {"loader": 1.3, "loader-root": 1.5, "loader-tiny": 0.95, "train": 1.2, "predict": 1.2}
# beaver speeds up the work per jet (padding, stacking, batching) and, for ROOT, the work per fetch
# (it keeps files open where weaver reopens them and re-parses the TTree metadata every fetch), so
# ROOT is faster at any fetch size. Parquet reads are the same code in both (whole row groups, then
# a slice): with fetches of thousands of jets per file (JetClass at --fetch-step 0.01: ~1000 per
# file) the per-jet work dominates; with tiny fetches out of large row groups (here 200 jets out of
# 10k) decoding the row group does, and beaver must merely not be slower.
FETCH = {"large": 0.25, "tiny": 0.01}  # of 20k-jet files: 5000 or 200 jets per file per fetch
ORDER = ("weaver", "beaver", "beaver", "weaver", "weaver", "beaver")  # 3 rounds each, alternating


@pytest.fixture(scope="module")
def jets(tmp_path_factory):
    d = tmp_path_factory.mktemp("speed")
    for i in range(FILES):
        make_jetclass_file(d / f"train_{i}.parquet", JETS, seed=i)
        make_jetclass_root(d / f"train_{i}.root", JETS, seed=i)
        make_jetclass_h5(d / f"train_{i}.h5", JETS, seed=i)
    for i in range(2):
        make_jetclass_file(d / f"test_{i}.parquet", JETS, seed=100 + i)
    return d


def report(what, w, b, unit="jets/s"):
    print(f"\n{what}: weaver {w:,.0f} {unit}, beaver {b:,.0f} {unit}: {b / w:.2f}x")


# ---------------------------------------------------------------------------------------------
# data loading exactly as weaver's train_load builds it, versus beaver's


# fork workers, as on Linux: under spawn (macOS' default) weaver's workers crash (DataConfig recursion)
FORK = {"multiprocessing_context": "fork"}


def loader(pkg, files, config, workers, fetch_step, batch_size=512):
    np.random.seed(1)
    torch.manual_seed(1)
    kw = dict(
        for_training=True,
        load_range_and_fraction=((0, 1), 1, 1),
        fetch_step=fetch_step,
        name="train",
    )
    if pkg == "weaver":
        from weaver.utils.dataset import SimpleIterDataset

        ds = SimpleIterDataset({"_": files}, str(config), **kw)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, drop_last=True, num_workers=workers,
                                           persistent_workers=False, **(FORK if workers else {}))  # fmt: skip
    from beaver.train import _make_loader
    from beaver.utils.dataset import SimpleIterDataset

    ds = SimpleIterDataset({"_": files}, str(config), **kw)
    return _make_loader(
        ds,
        batch_size,
        True,
        num_workers=workers,
        persistent_workers=False,
        **(FORK if workers else {}),
    )


def one_pass(pkg, files, config, workers, fetch_step):
    t, n, first = time.perf_counter(), 0, None
    for X, y, _ in loader(pkg, files, config, workers, fetch_step):
        first = first or X
        n += len(y["_label_"])
    return n / (time.perf_counter() - t), n, first


H5_CONFIG = """
new_variables:
   part_pt: np.hypot(part_px, part_py)
preprocess: {method: manual, data_fraction: 0.5}
inputs:
   pf_features:
      length: 128
      vars: [[part_pt, 0, 0.05], [part_deta, null], [part_dphi, null], [part_charge, null], [part_d0err, 0, 1, 0, 1]]
   pf_mask:
      length: 128
      vars: [[part_mask, null]]
labels:
   type: simple
   value: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
"""


@pytest.mark.parametrize(
    "fmt,workers,fetch",
    [("parquet", 2, "large"), ("root", 2, "large"), ("parquet", 0, "large"), ("h5", 2, "large"),
     ("parquet", 2, "tiny"), ("root", 2, "tiny")],
)  # fmt: skip
def test_data_loading_is_faster(jets, tmp_path, fmt, workers, fetch):
    files = sorted(str(p) for p in jets.glob(f"train_*.{fmt}"))
    config = tmp_path / "data.yaml"
    config.write_text(H5_CONFIG if fmt == "h5" else CONFIG.read_text())
    rates = {"weaver": [], "beaver": []}
    for pkg in ORDER:
        rate, n, first = one_pass(pkg, files, config, workers, FETCH[fetch])
        rates[pkg].append(rate)
        rates.setdefault(f"{pkg}_n", n)
        rates.setdefault(f"{pkg}_first", first)
    assert rates["weaver_n"] == rates["beaver_n"]  # same batches (contents: test_dataset.py)
    for k in rates["weaver_first"]:
        torch.testing.assert_close(
            rates["weaver_first"][k], rates["beaver_first"][k], rtol=0, atol=0
        )
    w, b = max(rates["weaver"]), max(rates["beaver"])
    report(f"loading {fmt}, {workers} workers, {fetch} fetches, {rates['weaver_n']:,} jets", w, b)
    floor = "loader-root" if fmt == "root" else "loader-tiny" if fetch == "tiny" else "loader"
    assert b / w >= MIN_SPEEDUP[floor]


# ---------------------------------------------------------------------------------------------
# the weaver command line, end to end, with a model light enough that loading is the bottleneck

LIGHT_NET = '''
import torch
from weaver.utils.logger import _logger


class PooledLinear(torch.nn.Module):
    """Mean-pooled features into a linear classifier: the cheapest real model, so the run is as
    loader-bound as PFN on a GPU."""
    def __init__(self, input_dims, num_classes):
        super().__init__()
        self.fc = torch.nn.Linear(input_dims, num_classes)

    def forward(self, points, features, lorentz_vectors, mask):
        return self.fc((features * mask).sum(-1) / mask.sum(-1).clamp(min=1))


def get_model(data_config, **kwargs):
    model = PooledLinear(len(data_config.input_dicts["pf_features"]), len(data_config.label_value))
    return model, {"input_names": list(data_config.input_names),
                   "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
                   "output_names": ["softmax"], "dynamic_axes": {}}


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
'''

RUNNER = """
import sys, numpy as np, torch
np.random.seed(0)
torch.manual_seed(0)
# weaver picks MPS on a Mac when --gpus ''; keep __wrapped__, which torch._dynamo reads
_mps = torch.backends.mps.is_available
def _no_mps():
    return False
_no_mps.__wrapped__ = getattr(_mps, '__wrapped__', _mps)
torch.backends.mps.is_available = _no_mps
import multiprocessing
multiprocessing.set_start_method("fork", force=True)  # as on Linux; weaver's workers crash under spawn
sys.argv = [{prog!r}] + {args!r}
if {prog!r} == "weaver":
    from weaver.train import main
else:
    from beaver.cli import main
main()
"""
SPEED = re.compile(r"Processed (\d+) entries in total \(avg\. speed ([\d.]+) entries/s\)")


def cli(prog, args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", RUNNER.format(prog=prog, args=args)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=1800)  # fmt: skip
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-4000:]
    return [(int(n), float(s)) for n, s in SPEED.findall(out)], out


def workdir(tmp_path, pkg, jets):
    work = tmp_path / pkg
    work.mkdir(exist_ok=True)
    text = {"net.py": LIGHT_NET, "data.yaml": CONFIG.read_text()}
    for name, t in text.items():
        (work / name).write_text(t.replace("weaver", "beaver") if pkg == "beaver" else t)
    return work


def common(jets):
    return ["--data-train", str(jets / "train_*.parquet"), "--data-test", str(jets / "test_*.parquet"),
            "--data-config", "data.yaml", "--network-config", "net.py", "--model-prefix", "out/net",
            "--batch-size", "512", "--start-lr", "1e-3", "--optimizer", "ranger", "--fetch-step", "0.25",
            "--num-workers", "2", "--gpus", ""]  # fmt: skip


def test_training_is_faster(jets, tmp_path):
    args = common(jets) + [
        "--num-epochs",
        "1",
        "--run-mode",
        "train,val",
        "--train-val-split",
        "0.9",
    ]
    rates = {"weaver": [], "beaver": []}
    counts = {}
    for pkg in ORDER:
        phases, _ = cli(pkg, args, workdir(tmp_path, pkg, jets))
        rates[pkg].append(phases[0][1])  # the training phase
        counts.setdefault(pkg, [n for n, _ in phases])
    assert counts["weaver"] == counts["beaver"]
    w, b = max(rates["weaver"]), max(rates["beaver"])
    report(f"training (weaver CLI, light model, {counts['weaver'][0]:,} jets)", w, b)
    assert b / w >= MIN_SPEEDUP["train"]


def test_prediction_is_faster(jets, tmp_path):
    rates = {"weaver": [], "beaver": []}
    for pkg in ("weaver", "beaver"):
        work = workdir(tmp_path, pkg, jets)
        cli(
            pkg,
            common(jets) + ["--num-epochs", "1", "--steps-per-epoch", "5", "--run-mode", "train"],
            work,
        )
    for pkg in ORDER:
        work = workdir(tmp_path, pkg, jets)
        args = common(jets) + ["--predict", "--model-prefix", "out/net_epoch-0_state.pt",
                               "--predict-output", "pred.parquet"]  # fmt: skip
        phases, _ = cli(pkg, args, work)
        n = sum(x[0] for x in phases)
        rates[pkg].append(n / sum(x[0] / x[1] for x in phases))
    w, b = max(rates["weaver"]), max(rates["beaver"])
    report("prediction (weaver CLI --predict, light model)", w, b)
    assert b / w >= MIN_SPEEDUP["predict"]
