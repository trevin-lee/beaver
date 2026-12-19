"""weaver workflows end to end: each one run with `weaver`, then with `beaver` after find/replace.

Every case is a weaver-core 0.5.5 workflow as a user runs it: a network file and a data config
written against weaver (ParT's example networks, plus small user-style ones for regression and the
network-file hooks) and the `weaver` command line with that workflow's flags. beaver gets the same
files with every "weaver" replaced by "beaver", the documented migration, and must leave the same
results behind:

- every checkpoint and optimizer state, tensor for tensor;
- every prediction file (parquet or ROOT), value for value;
- the same metrics and entry counts in the log;
- the same auxiliary files (preprocess.json, *.auto.yaml, monitor info, tensorboard scalars).

CPU, synchronous loaders unless a case says otherwise, fixed seeds, deterministic algorithms.
Files weaver names `weaver_*` are expected as `beaver_*`, matching the user's find/replace.
"""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import torch

from tests.benchmarks_data import make_jetclass_file, make_jetclass_h5, make_jetclass_root

from .conftest import require, require_weaver

require_weaver()
REPO = os.environ.get("BEAVER_PART_REPO")
pytestmark = require(
    bool(REPO) and Path(REPO or ".", "networks").is_dir(),
    "BEAVER_PART_REPO must point to a particle_transformer checkout",
)
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples" / "jetclass" / "data.yaml"  # ParT's JetClass_full.yaml

RUNNER = """
if {nofile!r}:  # an open-file limit like a cluster's (soft and hard, so it can't be raised)
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, ({nofile!r}, {nofile!r}))
import sys, numpy as np, torch
np.random.seed(0)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
# weaver picks MPS on a Mac when --gpus ''; keep __wrapped__, which torch._dynamo reads
_mps = torch.backends.mps.is_available
def _no_mps():
    return False
_no_mps.__wrapped__ = getattr(_mps, '__wrapped__', _mps)
torch.backends.mps.is_available = _no_mps
if {start!r}:  # DataLoader worker start method (Linux default: fork; macOS: spawn)
    import multiprocessing
    multiprocessing.set_start_method({start!r}, force=True)
sys.argv = [{prog!r}] + {args!r}
if {prog!r} == "weaver":
    from weaver.train import main
else:
    from beaver.cli import main
main()
"""


# ---------------------------------------------------------------------------------------------
# what a weaver user has on disk: network files and data configs

PN_SMALL = ["--network-option", "conv_params", "[(4, (16, 16))]",
            "--network-option", "fc_params", "[(16, 0.1)]"]  # fmt: skip
PART_SMALL = ["--network-option", "num_layers", "1", "--network-option", "num_cls_layers", "1",
              "--network-option", "embed_dims", "[16, 16, 16]",
              "--network-option", "pair_embed_dims", "[8, 8]",
              "--network-option", "num_heads", "2"]  # fmt: skip

# a regression network as users write them: weaver's logger, custom loss, scalar output
REGRESSION_NET = """
import torch
import torch.nn as nn
from weaver.utils.logger import _logger


class MassRegressor(nn.Module):
    def __init__(self, input_dims, hidden=32):
        super().__init__()
        self.phi = nn.Sequential(nn.Conv1d(input_dims, hidden, 1), nn.ReLU(), nn.Conv1d(hidden, hidden, 1))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, points, features, lorentz_vectors, mask):
        x = (self.phi(features) * mask).sum(-1)
        return self.out(x).squeeze(-1)


def get_model(data_config, **kwargs):
    model = MassRegressor(len(data_config.input_dicts["pf_features"]), **kwargs)
    _logger.info("MassRegressor with %d inputs", len(data_config.input_dicts["pf_features"]))
    model_info = {
        "input_names": list(data_config.input_names),
        "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        "output_names": ["output"],
        "dynamic_axes": {**{k: {0: "N", 2: "n_" + k.split("_")[0]} for k in data_config.input_names},
                         "output": {0: "N"}},
    }
    return model, model_info


class LogCoshLoss(torch.nn.L1Loss):
    def forward(self, input, target):
        x = input - target  # log(cosh(x)), overflow-free
        return torch.mean(x + torch.nn.functional.softplus(-2 * x) - 0.6931471805599453)


def get_loss(data_config, **kwargs):
    return LogCoshLoss()
"""

# the network-file hooks: own optimizer/scheduler (init_opt) and own train/evaluate functions
# wrapping weaver's (get_train_fn / get_evaluate_fn), on top of ParT's PFN example
HOOKS = """

import functools
from weaver.utils.nn.tools import train_classification, evaluate_classification

CALLS = {"train": 0}


def init_opt(args, model, **optimizer_options):
    opt = torch.optim.SGD(model.parameters(), lr=args.start_lr, momentum=0.9, **optimizer_options)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)


def get_train_fn(data_config, **kwargs):
    @functools.wraps(train_classification)
    def train(*args, **kw):
        CALLS["train"] += 1
        _logger.info("custom train call %d", CALLS["train"])
        return train_classification(*args, **kw)
    return train


def get_evaluate_fn(data_config, **kwargs):
    return evaluate_classification
"""

CUSTOM_FUNCTIONS = """
import numpy as np


def log_pt_over(px, py, scale):
    return np.log(np.hypot(px, py) / scale)
"""

TB_CUSTOM_FN = """
def get_tensorboard_custom_fn(tb_writer, model_output, model, epoch, i_batch, mode):
    if epoch is not None and i_batch >= 0:  # epoch is None in the test phase
        tb_writer.add_scalar(f"custom/{mode}_mean_output", model_output.float().mean().item(), 1000 * epoch + i_batch)
"""


def config_variant(name):
    text = CONFIG.read_text()
    if name == "full":
        return text
    if name == "auto":  # automatic standardization: centre/scale computed from the data
        text = text.replace("method: manual", "method: auto")
        for v in ("part_pt_log", "part_e_log", "part_logptrel", "part_logerel", "part_deltaR"):
            text = re.sub(rf"\[{v}, [^\]]*\]", v, text)
        return text
    if name == "reweight":  # flat reweighting in (sdmass, eta), all classes
        return (
            text
            + """
weights:
   use_precomputed_weights: false
   reweight_method: flat
   reweight_vars:
      jet_sdmass: [0, 40, 80, 160, 2000]
      jet_eta: [-5, -1, 0, 1, 5]
   reweight_classes: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
   class_weights: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
   reweight_threshold: 0
   reweight_discard_under_overflow: true
"""
        )
    if name == "selection":  # the operators and block scalars users write
        return text.replace(
            "selection:\n",
            "selection: >-\n   (jet_sdmass > 20) & ~(jet_nparticles < 10) | (np.abs(jet_eta) > 2.5)\n"
            "test_time_selection: >-\n   ((jet_nparticles % 2) == 0) | (jet_eta < 1.5)\n", 1)  # fmt: skip
    if (
        name == "rich"
    ):  # new_variables built from the awkward/numpy functions seen in users' configs
        text = text.replace(
            "   part_d0: np.tanh(part_d0val)\n",
            """   part_d0: np.tanh(part_d0val)
   part_ptrank: ak.argsort(ak.argsort(-part_pt, axis=1), axis=1)
   part_isCharged: ak.where(part_charge != 0, 1, 0)
   part_ptclip: np.maximum(part_pt, 1.0)
   part_d0ok: np.isfinite(part_d0val) & (np.abs(part_d0val) < 2)
   jet_leadpt: ak.fill_none(ak.firsts(part_pt), 0)
   jet_ptbin: np.searchsorted(np.array([10., 20., 40.]), ak.to_numpy(jet_leadpt))
   jet_nch: ak.sum(part_charge != 0, axis=1)
""",
        )
        text = text.replace(
            "         - [part_dphi, null]\n   pf_vectors:",
            """         - [part_dphi, null]
         - [part_ptrank, 0, 0.02]
         - [part_isCharged, null]
         - [part_ptclip, 1, 0.1]
         - [part_d0ok, null]
   pf_vectors:""",
        )
        return text.replace(
            "observers:\n", "observers:\n   - jet_leadpt\n   - jet_ptbin\n   - jet_nch\n"
        )
    if name == "custom_label":  # an integer class index (`truth_label`) instead of one-hot labels
        labels = "label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl"
        return re.sub(r"labels:.*?\n\n", "labels:\n   type: custom\n   value:\n      truth_label: "
                      f"np.argmax(np.stack([{labels}], axis=1), axis=1)\n\n", text, flags=re.S)  # fmt: skip
    if name == "reweight_ref":
        return (
            config_variant("reweight")
            .replace("reweight_method: flat", "reweight_method: ref")
            .replace("reweight_threshold: 0", "reweight_threshold: 10")
        )
    if name == "file_magic":  # a per-file label from the file name, kept as an observer
        return (
            text.replace("observers:\n", "observers:\n   - sample_id\n")
            + """
file_magic:
   sample_id:
      train_0: 0
      train_1: 1
      train_2: 2
      test_: 3
"""
        )
    if name == "monitor":
        return re.sub(r"observers:.*", "monitor_variables:\n   - jet_pt\n   - jet_sdmass\n   - jet_nparticles\n",
                      text, flags=re.S)  # fmt: skip
    if name == "custom_fn":
        return text.replace(
            "   part_pt_log: np.log(part_pt)", "   part_pt_log: log_pt_over(part_px, part_py, 1.0)"
        )
    if name == "regression":
        text = re.sub(r"labels:.*?\n\n", "labels:\n   type: custom\n   value:\n      target_mass: np.maximum(1, np.where(jet_nparticles > 50, jet_sdmass, 0.5 * jet_sdmass))\n\n",
                      text, flags=re.S)  # fmt: skip
        return text
    if (
        name == "h5"
    ):  # fixed-length arrays (zero-padded) with a stored mask: no jagged new_variables
        return """
selection:
new_variables:
   part_pt: np.hypot(part_px, part_py)
preprocess:
  method: manual
  data_fraction: 0.5
inputs:
   pf_points:
      length: 128
      vars: [[part_deta, null], [part_dphi, null]]
   pf_features:
      length: 128
      vars: [[part_pt, 0, 0.05], [part_deta, null], [part_dphi, null], [part_charge, null], [part_d0err, 0, 1, 0, 1]]
   pf_vectors:
      length: 128
      vars: [[part_px, null], [part_py, null], [part_pz, null], [part_energy, null]]
   pf_mask:
      length: 128
      vars: [[part_mask, null]]
labels:
   type: simple
   value: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
observers: [jet_pt, jet_sdmass]
"""
    raise KeyError(name)


def network_file(name):
    if name == "regression":
        return REGRESSION_NET
    if name == "hooks":
        return (
            Path(REPO, "networks", "example_PFN.py").read_text()
            + "\nfrom weaver.utils.logger import _logger\n"
            + HOOKS
        )
    if name == "PFN_custom_label":  # num_classes from --network-option, as custom-label users do
        return network_file("PFN").replace(
            "num_classes = len(data_config.label_value)",
            "num_classes = int(kwargs.get('num_classes', 10))",
        )
    return Path(REPO, "networks", f"example_{name}.py").read_text()


# ---------------------------------------------------------------------------------------------
# the workflows


@dataclasses.dataclass
class Case:
    id: str
    net: str = "PFN"
    config: str = "full"
    fmt: str = "parquet"
    args: list = dataclasses.field(default_factory=list)
    # further commands run after the first one in the same directory (resume, predict, export, ...)
    then: list = dataclasses.field(default_factory=list)
    files: dict = dataclasses.field(default_factory=dict)  # extra user files: name -> text
    exact: bool = True  # False: async prefetching, compare structure and counts only
    start: str | None = None  # multiprocessing start method for DataLoader workers
    # a weaver bug this workflow hits: weaver must fail with this error, beaver must not, and
    # beaver's results are compared with weaver's on `workaround` (Case fields), which avoids it
    weaver_fails: str | None = None
    workaround: dict = dataclasses.field(default_factory=dict)
    both_fail: str | None = None  # weaver's own limit: both must fail with this same error
    # False: weaver's own order varies run to run, so compare the jets in any order. A training
    # loader drops its last partial batch, so which jets land in it can differ too
    ordered: bool = True
    nofile: int | None = None  # RLIMIT_NOFILE for both runs


BATCH_SIZE = 64


def base_args(fmt):
    return [
        "--data-train", f"train_*.{fmt}",
        "--data-test", f"test_*.{fmt}",
        "--data-config", "data.yaml",
        "--network-config", "net.py",
        "--model-prefix", "out/net",
        "--num-epochs", "2",
        "--batch-size", str(BATCH_SIZE),
        "--start-lr", "1e-3",
        "--optimizer", "ranger",
        "--fetch-step", "0.5",
        "--num-workers", "0",
        "--gpus", "",
        "--predict-output", "pred.parquet",
    ]  # fmt: skip


BEST = ["--model-prefix", "out/net_best_epoch_state.pt"]
# weaver bug: a fetch that slices part of one parquet file crashes its numba pad kernel (one
# validation file, one file per fetch, ...); the same jets from ROOT files load fine
BUG_BROADCAST = dict(
    weaver_fails="ValueError: could not broadcast input array from shape",
    workaround={"fmt": "root"},
)
CASES = [
    # networks (ParT's examples, as published)
    Case("pfn"),
    Case("pcnn", net="PCNN"),
    Case("particlenet", net="ParticleNet", args=PN_SMALL),
    Case("part", net="ParticleTransformer", args=PART_SMALL + ["--num-epochs", "1"]),
    # input formats
    Case("root", fmt="root"),
    Case("hdf5", fmt="h5", config="h5"),
    Case("predict-output-root", args=["--predict-output", "pred.root"]),
    Case(
        "root-tree-Events",
        fmt="root",
        args=["--data-train", "ev_train_*.root", "--data-test", "ev_test_*.root"],
    ),
    Case(
        "root-tree-in-directory",
        fmt="root",
        args=["--data-train", "dir_train_*.root", "--data-test", "dir_test_*.root"],
    ),
    # data configs
    Case("auto-standardization", config="auto"),
    Case("reweighting", config="reweight"),
    Case("selection", config="selection"),
    Case("file-magic", config="file_magic"),
    Case("rich-new-variables", config="rich"),
    Case(
        "custom-integer-label",
        net="PFN_custom_label",
        config="custom_label",
        args=["--network-option", "num_classes", "10"],
    ),
    Case("reweighting-ref", config="reweight_ref"),
    Case(
        "no-remake-weights",
        config="reweight",
        args=["--num-epochs", "1"],
        then=[["--no-remake-weights", "--model-prefix", "again/net"]],
    ),
    Case(
        "custom-functions",
        config="custom_fn",
        args=["--custom-functions", "funcs.py"],
        files={"funcs.py": CUSTOM_FUNCTIONS},
    ),
    Case(
        "regression",
        net="regression",
        config="regression",
        args=["--regression-mode", "--optimizer", "adamW"],
    ),
    # data splitting and loading
    Case("separate-val", args=["--data-val", "val_*.{fmt}"], **BUG_BROADCAST),
    Case("train-val-split", args=["--train-val-split", "0.7"]),
    Case(
        "data-fraction",
        args=["--data-fraction", "0.6", "--data-fraction-val", "0.8"],
        **BUG_BROADCAST,
    ),
    Case("file-fraction", args=["--file-fraction", "0.67"]),
    Case("fetch-by-files", args=["--fetch-by-files", "--fetch-step", "1"], **BUG_BROADCAST),
    Case("data-split", args=["--data-split-num", "2"]),
    Case("in-memory", args=["--in-memory", "--steps-per-epoch", "8", "--steps-per-epoch-val", "4"]),
    Case(
        "batch-sizes",
        args=["--batch-size-val", "48", "--batch-size-test", "100", "--fetch-step-val", "0.3"],
    ),
    Case("named-train-groups", args=["--data-train", "a:train_0.parquet", "b:train_[12].parquet"]),
    Case("named-test-groups", args=["--data-test", "a:test_a.parquet", "b:test_b.parquet"]),
    Case(
        "extra-selections",
        args=[
            "--extra-selection-train",
            "jet_sdmass > 30",
            "--extra-selection-val",
            "jet_sdmass > 30",
            "--extra-selection-test",
            "jet_nparticles > 20",
        ],
    ),
    Case("cross-validation", args=["--cross-validation", "jet_nparticles%2", "--num-epochs", "1"]),
    # 2 workers over 3 parquet files: a worker with one file slices it, which crashes weaver
    Case("workers", args=["--num-workers", "2"], start="fork", **BUG_BROADCAST),
    Case("workers-root", fmt="root", args=["--num-workers", "2"], start="fork"),
    # weaver bug: under spawn (macOS, Windows) DataConfig.__getattr__ recurses in the workers
    Case(
        "workers-spawn",
        fmt="root",
        args=["--num-workers", "2"],
        start="spawn",
        weaver_fails="RecursionError",
        workaround={"start": "fork"},
    ),
    Case("copy-inputs", args=["--copy-inputs"]),
    Case(
        "steps-per-epoch",
        exact=False,
        args=["--steps-per-epoch", "8", "--steps-per-epoch-val", "4"],
    ),
    Case(
        "samples-per-epoch",
        exact=False,
        args=["--samples-per-epoch", "512", "--samples-per-epoch-val", "256"],
    ),
    # optimizers and learning-rate schedules
    *[Case(f"optimizer-{o}", args=["--optimizer", o]) for o in ("adam", "adamW", "radam")],
    Case(
        "optimizer-options",
        args=[
            "--optimizer",
            "adamW",
            "--optimizer-option",
            "weight_decay",
            "0.05",
            "--optimizer-option",
            "betas",
            "(0.9, 0.99)",
        ],
    ),
    *[
        Case(f"lr-{s.replace('+', '-')}", args=["--lr-scheduler", s, "--num-epochs", "3"])
        for s in ("none", "steps", "flat+decay")
    ],
    # these schedulers need the number of steps up front: weaver requires --steps-per-epoch
    *[
        Case(
            f"lr-{s.replace('+', '-')}",
            exact=False,
            args=[
                "--lr-scheduler",
                s,
                "--num-epochs",
                "3",
                "--steps-per-epoch",
                "8",
                "--steps-per-epoch-val",
                "4",
            ],
        )
        for s in ("flat+linear", "flat+cos", "one-cycle")
    ],
    Case(
        "lr-warmup-cos",
        exact=False,
        args=[
            "--lr-scheduler",
            "warmup+cos",
            "--warmup-steps",
            "5",
            "--steps-per-epoch",
            "8",
            "--steps-per-epoch-val",
            "4",
        ],
    ),
    Case(
        "lr-flat-cos-needs-steps",
        args=["--lr-scheduler", "flat+cos"],
        both_fail=r"TypeError: unsupported operand type\(s\) for \*: 'int' and 'NoneType'",
    ),
    # network-file hooks
    Case("network-hooks", net="hooks"),
    # checkpoints: resume, fine-tune, predict, export, cleanup
    Case("resume", args=["--num-epochs", "1"], then=[["--num-epochs", "3", "--load-epoch", "0"]]),
    Case(
        "fine-tune",
        net="ParticleNet",
        args=PN_SMALL + ["--num-epochs", "1"],
        then=[
            [
                "--network-config",
                "finetune.py",
                "--model-prefix",
                "ft/net",
                "--load-model-weights",
                "out/net_best_epoch_state.pt",
                "--exclude-model-weights",
                "mod.fc.*",
                "--num-epochs",
                "1",
                *PN_SMALL,
            ]
        ],
        files={"finetune.py": "ParticleNet_finetune"},
    ),
    Case(
        "freeze-weights",
        net="ParticleNet",
        args=PN_SMALL + ["--num-epochs", "1"],
        then=[
            [
                "--model-prefix",
                "frz/net",
                "--load-model-weights",
                "out/net_best_epoch_state.pt",
                "--freeze-model-weights",
                "edge_convs.*",
                "--num-epochs",
                "1",
            ]
        ],
    ),
    Case(
        "run-modes",
        args=["--run-mode", "train,val"],
        then=[["--run-mode", "test", *BEST, "--predict-output", "test.parquet"]],
    ),
    Case(
        "predict",
        args=["--num-epochs", "1"],
        then=[["--predict", *BEST, "--predict-output", "again.root"]],
    ),
    Case(
        "export-onnx",
        net="ParticleNet",
        args=PN_SMALL + ["--num-epochs", "1"],
        then=[["--export-onnx", "out/model.onnx", *BEST, "--onnx-opset", "17", *PN_SMALL]],
    ),
    Case("auto-clean", args=["--num-epochs", "3", "--auto-clean"]),
    # bookkeeping and tools
    Case(
        "tensorboard",
        args=["--tensorboard", "_tb", "--tensorboard-custom-fn", "tb_fn.py"],
        files={"tb_fn.py": TB_CUSTOM_FN},
    ),
    Case("log-file", args=["--log-file", "out/train.log"]),
    Case("log-abbreviated", args=["--log", "out/train.log"]),  # weaver 0.4's flag, still accepted
    Case("auto-model-prefix", args=["--model-prefix", "out/{auto}/net", "--log", "out/{auto}.log"]),
    # without a model the loop outpaces weaver's prefetch thread and weaver's own order varies
    # run to run (on Linux): the same jets must be read, in some order
    Case("io-test", config="monitor", args=["--io-test"], ordered=False),
    # --demo keeps 0.1% of each file's data per fetch: on small files no batch at all
    Case("demo", args=["--demo"], both_fail="ZeroDivisionError: division by zero"),
    Case("print", args=["--print"]),
    Case("lr-finder", args=["--lr-finder", "1e-5, 1e-1, 6"]),
    Case("use-amp-cpu", args=["--use-amp"]),  # weaver's autocast is CUDA-only: a no-op on CPU
]


# ---------------------------------------------------------------------------------------------
# running and comparing


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("jets")
    sizes = {
        "train_0": 400,
        "train_1": 300,
        "train_2": 350,
        "val_0": 250,
        "test_a": 200,
        "test_b": 150,
    }
    for i, (name, n) in enumerate(sizes.items()):
        make_jetclass_file(d / f"{name}.parquet", n, seed=i)
        make_jetclass_root(d / f"{name}.root", n, seed=i)
        make_jetclass_h5(d / f"{name}.h5", n, seed=i)
        if not name.startswith("val"):  # the tree names seen in weaver users' files
            make_jetclass_root(d / f"ev_{name}.root", n, seed=i, treename="Events")
            make_jetclass_root(d / f"dir_{name}.root", n, seed=i, treename="mmtree/tree")
    return d


# beaver runs in its own interpreter when BEAVER_PYTHON is set, e.g. a venv with beaver and none
# of weaver-core's dependencies, so a missing beaver dependency fails here instead of hiding
PYTHON = {"weaver": sys.executable, "beaver": os.environ.get("BEAVER_PYTHON", sys.executable)}


def start(prog, args, cwd, start_method=None, nofile=None):
    # hide GPUs: weaver crashes on CPU runs when CUDA is present (beaver fixes that);
    # no GUI plotting backend: --lr-finder's plot blocks on a Mac otherwise;
    # a fixed hash seed: weaver orders named file groups by iterating a set of their names
    # (utils/dataset.py), so with several groups even weaver differs run to run without it
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg",
           "PYTHONHASHSEED": "0"}  # fmt: skip
    return subprocess.Popen(
        [PYTHON[prog], "-c", RUNNER.format(prog=prog, args=args, start=start_method, nofile=nofile)],
        cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip


def finish(proc, prog, args, expect_error=None):
    out, _ = proc.communicate(timeout=900)
    if expect_error is not None:
        assert proc.returncode != 0 and re.search(expect_error, out), (
            f"{prog} {' '.join(args)} was expected to fail with {expect_error!r}:\n{out[-3000:]}"
        )
        return out
    if proc.returncode != 0:
        raise AssertionError(f"{prog} {' '.join(args)} failed:\n{out[-6000:]}")
    return out


def as_user(text, pkg):
    return text.replace("weaver", "beaver") if pkg == "beaver" else text


def setup_case(case, pkg, data, workdir):
    work = workdir
    work.mkdir()
    for f in data.iterdir():
        (work / f.name).symlink_to(f)
    inputs = {"net.py": network_file(case.net), "data.yaml": config_variant(case.config)}
    for name, text in case.files.items():
        inputs[name] = network_file(text) if name == "finetune.py" else text
    for name, text in inputs.items():
        (work / name).write_text(as_user(text, pkg))
    return work, set(inputs) | {f.name for f in data.iterdir()}


def commands(case):
    first = [a.replace("{fmt}", case.fmt) for a in base_args(case.fmt) + case.args]
    return [first] + [first + extra for extra in case.then]


def run_case(case, data, tmp_path):
    """Both packages, command by command, side by side. Returns {pkg: (workdir, inputs, logs)}.

    For a workflow that hits a weaver bug, weaver's run must fail with that bug, and the weaver
    results beaver is compared with come from the workaround (e.g. the same jets from ROOT files)."""
    if case.weaver_fails:
        work, _ = setup_case(case, "weaver", data, tmp_path / "weaver-bug")
        args = commands(case)[0]
        finish(
            start("weaver", args, work, case.start, case.nofile),
            "weaver",
            args,
            expect_error=case.weaver_fails,
        )
    runs = {
        "weaver": dataclasses.replace(case, **case.workaround) if case.weaver_fails else case,
        "beaver": case,
    }
    dirs = {pkg: setup_case(c, pkg, data, tmp_path / pkg) for pkg, c in runs.items()}
    logs = {pkg: [] for pkg in dirs}
    for i in range(len(commands(case))):
        procs = {
            pkg: (start(pkg, commands(c)[i], dirs[pkg][0], c.start, c.nofile), commands(c)[i])
            for pkg, c in runs.items()
        }
        for pkg, (proc, args) in procs.items():
            logs[pkg].append(finish(proc, pkg, args, expect_error=case.both_fail))
    return {pkg: (*dirs[pkg], logs[pkg]) for pkg in dirs}


METRIC = re.compile(
    r"(AvgLoss|AvgAcc|AvgMSE|AvgMAE|validation metric|Test metric|Evaluation metrics|^\s+- )"
)
NOISE = re.compile(r"speed|[Tt]ime|elapsed|it/s|s/it")


def metrics(log):
    """Metric lines (and processed-entry counts) with timestamps, timings and package names dropped."""
    out = []
    for line in log.splitlines():
        line = re.sub(r"^\[[^\]]*\]\s*(INFO|WARNING|ERROR)?:?\s*", "", line)
        if m := re.match(r"Processed (\d+) entries", line):
            out.append(f"processed {m[1]}")
        elif (
            METRIC.search(line) and not NOISE.search(line) and not line.lstrip().startswith("- ('")
        ):
            # (" - ('arg', value)" lines are the args dump, not metrics)
            out.append(line.replace("beaver", "weaver"))
    return out


def outputs(work, inputs):
    found = {}
    for p in sorted(work.rglob("*")):
        rel = p.relative_to(work)
        if p.is_dir() or rel.parts[0] in inputs or "__pycache__" in rel.parts or p.suffix == ".pyc":
            continue
        key = re.sub(r"\d{8}-\d{6}_", "<auto>_", str(rel).replace("beaver", "weaver"))
        if rel.parts[0] == "runs":  # tensorboard: runs/<date>_<host><comment>/events.out...
            key = "runs/" + p.name.split(".")[0]
        found.setdefault(key, []).append(p)
    return found


def assert_same_tensors(a, b, what):
    assert type(a) is type(b), what
    if isinstance(a, dict):
        assert list(a) == list(b), what
        for k in a:
            assert_same_tensors(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same_tensors(x, y, f"{what}[{i}]")
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, msg=what)
    else:
        assert a == b, what


def same_arrays(a, b, what, ordered=True):
    assert a.fields == b.fields, what
    if not ordered:
        # whole rows as multisets: the same number of jets, all but less than a batch the same
        assert len(a) == len(b), what
        rows = [Counter(zip(*(ak.to_numpy(t[k]).tolist() for k in t.fields))) for t in (a, b)]
        differ = sum((rows[0] - rows[1]).values())
        assert differ < BATCH_SIZE, f"{what}: {differ} of {len(a)} jets differ"
        return
    for k in a.fields:
        x, y = ak.to_numpy(ak.flatten(a[k], axis=None)), ak.to_numpy(ak.flatten(b[k], axis=None))
        np.testing.assert_array_equal(x, y, err_msg=f"{what}:{k}")


def tb_scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(path))
    acc.Reload()
    return {t: [(e.step, e.value) for e in acc.Scalars(t)] for t in acc.Tags()["scalars"]}


def compare_file(pw, pb, exact, ordered=True):
    what = str(pw)
    if pw.suffix == ".pt":
        sw = torch.load(pw, map_location="cpu", weights_only=False)
        sb = torch.load(pb, map_location="cpu", weights_only=False)
        if exact:
            assert_same_tensors(sw, sb, what)
        else:
            assert list(sw) == list(sb), what
    elif pw.suffix == ".parquet":
        a, b = ak.from_parquet(pw), ak.from_parquet(pb)
        same_arrays(a, b, what, ordered) if exact else (a.fields == b.fields or pytest.fail(what))
    elif pw.suffix == ".root":
        import uproot

        a, b = uproot.open(pw)["Events"].arrays(), uproot.open(pb)["Events"].arrays()
        same_arrays(a, b, what, ordered) if exact else (a.fields == b.fields or pytest.fail(what))
    elif pw.suffix in (".json", ".yaml", ".log", ".txt"):
        tw, tb = pw.read_text(), pb.read_text()
        if pw.suffix == ".log":
            tw, tb = metrics(tw), metrics(tb)
        if exact:
            assert tw == as_user(tb, "weaver"), what
    elif pw.name.startswith("events.out"):
        if exact:
            assert tb_scalars(pw) == tb_scalars(pb), what
    elif pw.suffix == ".onnx":
        ort = pytest.importorskip("onnxruntime")
        sw, sb = ort.InferenceSession(str(pw)), ort.InferenceSession(str(pb))
        rng = np.random.default_rng(0)
        feed = {}
        for i in sw.get_inputs():
            shape = [d if isinstance(d, int) else 7 for d in i.shape]
            feed[i.name] = rng.normal(size=shape).astype(np.float32)
        for x, y in zip(sw.run(None, feed), sb.run(None, feed), strict=True):
            np.testing.assert_array_equal(x, y, err_msg=what)
    # anything else (lr_finder.png, ...): existence, checked by the caller


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_workflow(case, data, tmp_path):
    check_workflow(case, data, tmp_path)


def check_workflow(case, data, tmp_path):
    """Run `case` with both packages on the files in `data` and compare everything."""
    res = run_case(case, data, tmp_path)
    (ww, inputs, wlogs), (bw, _, blogs) = res["weaver"], res["beaver"]
    if case.both_fail:  # same failure, and the same metrics up to it
        assert metrics(wlogs[0]) == metrics(blogs[0])
        return
    assert "beaver: batched data loading" in "".join(blogs) or case.id in ("print", "export-onnx")

    for i, (lw, lb) in enumerate(zip(wlogs, blogs, strict=True)):
        mw, mb = metrics(lw), metrics(lb)
        if case.exact:
            assert mw == mb, f"command {i}: metrics differ"
        else:  # same phases, same number of entries per phase
            assert [m for m in mw if m.startswith("processed")] == [
                m for m in mb if m.startswith("processed")
            ]

    fw, fb = outputs(ww, inputs), outputs(bw, inputs)
    assert sorted(fw) == sorted(fb), "different output files"
    if case.id not in ("print", "lr-finder"):  # the rest leave checkpoints or arrays to compare
        assert any(k.endswith((".pt", ".parquet", ".root")) for k in fw), (
            f"nothing compared: {sorted(fw)}"
        )
    for key in fw:
        assert len(fw[key]) == len(fb[key]), key
        for pw, pb in zip(fw[key], fb[key], strict=True):
            compare_file(pw, pb, case.exact, case.ordered)
