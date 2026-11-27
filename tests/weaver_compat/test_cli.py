"""End to end: the `beaver` command with weaver's arguments reproduces `weaver` exactly.

ParT's example network config is used as-is for weaver and with "weaver" replaced by "beaver" for
beaver (what a user does with find/replace). Both commands run on the same files with the same
seeds (CPU, synchronous loaders); every checkpoint, optimizer state and prediction must be identical.
"""

import os
import subprocess
import sys
from pathlib import Path

import awkward as ak
import pytest
import torch

from tests.benchmarks_data import make_jetclass_file

from .conftest import require, require_weaver

require_weaver()
REPO = os.environ.get("BEAVER_PART_REPO")
pytestmark = require(
    bool(REPO) and Path(REPO or ".", "networks").is_dir(),
    "BEAVER_PART_REPO must point to a particle_transformer checkout",
)
ROOT = Path(__file__).resolve().parents[2]

RUNNER = """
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
sys.argv = [{prog!r}] + {args!r}
if {prog!r} == "weaver":
    from weaver.train import main
else:
    from beaver.cli import main
main()
"""

SMALL_PART = [
    ("num_layers", "1"),
    ("num_cls_layers", "1"),
    ("embed_dims", "[32, 32, 32]"),
    ("pair_embed_dims", "[16, 16]"),
    ("num_heads", "2"),
]


def run(prog, args, cwd):
    # CPU comparison; hide GPUs because weaver crashes on CPU runs when CUDA is present
    # (torch.cuda.max_memory_allocated(cpu) after each epoch; beaver fixes that)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", RUNNER.format(prog=prog, args=args)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise AssertionError(f"{prog} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}")
    return proc


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("jc")
    for i, n in enumerate([900, 700, 800]):
        make_jetclass_file(d / f"train_{i}.parquet", n, seed=i)
    make_jetclass_file(d / "test_0.parquet", 500, seed=10)
    return d


def setup_pkg(tmp_path, pkg, data):
    work = tmp_path / pkg
    work.mkdir()
    net = Path(REPO, "networks", "example_ParticleTransformer.py").read_text()
    cfg = (ROOT / "examples" / "jetclass" / "data.yaml").read_text()
    if pkg == "beaver":
        net, cfg = net.replace("weaver", "beaver"), cfg.replace("weaver", "beaver")
    (work / "net.py").write_text(net)
    (work / "data.yaml").write_text(cfg)
    args = [
        "--data-train",
        str(data / "train_*.parquet"),
        "--data-test",
        str(data / "test_*.parquet"),
        "--data-config",
        "data.yaml",
        "--network-config",
        "net.py",
        "--model-prefix",
        "out/net",
        "--num-epochs",
        "2",
        "--batch-size",
        "64",
        "--start-lr",
        "1e-3",
        "--optimizer",
        "ranger",
        "--fetch-step",
        "0.5",
        "--num-workers",
        "0",
        "--gpus",
        "",
        "--predict-output",
        "pred.parquet",
    ]
    for k, v in SMALL_PART:
        args += ["--network-option", k, v]
    return work, args


def assert_same_tensors(a, b, what):
    assert type(a) is type(b), what
    if isinstance(a, dict):
        assert a.keys() == b.keys(), what
        for k in a:
            assert_same_tensors(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same_tensors(x, y, f"{what}[{i}]")
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=what)
    else:
        assert a == b, what


def test_train_validate_predict_identical(data, tmp_path):
    runs = {pkg: setup_pkg(tmp_path, pkg, data) for pkg in ("weaver", "beaver")}
    logs = {pkg: run(pkg, args, work) for pkg, (work, args) in runs.items()}
    out = logs["beaver"].stdout + logs["beaver"].stderr
    for loader in ("train", "val", "test_"):  # the fast path was really used
        assert f"beaver: batched data loading for {loader}" in out

    w, b = runs["weaver"][0] / "out", runs["beaver"][0] / "out"
    names = sorted(p.name for p in w.glob("*.pt"))
    assert "net_best_epoch_state.pt" in names and "net_epoch-1_optimizer.pt" in names
    assert names == sorted(p.name for p in b.glob("*.pt"))
    for name in names:
        sw = torch.load(w / name, map_location="cpu", weights_only=False)
        sb = torch.load(b / name, map_location="cpu", weights_only=False)
        assert_same_tensors(sw, sb, name)

    pw = ak.from_parquet(w / "predict_output" / "pred.parquet")
    pb = ak.from_parquet(b / "predict_output" / "pred.parquet")
    assert pw.fields == pb.fields and len(pw) == 500
    assert ak.to_list(pw) == ak.to_list(pb)


def test_predict_and_onnx_export_identical(data, tmp_path):
    pytest.importorskip("onnx")
    runs = {pkg: setup_pkg(tmp_path, pkg, data) for pkg in ("weaver", "beaver")}
    for pkg, (work, args) in runs.items():
        train_args = [a for a in args]
        train_args[train_args.index("2")] = "1"  # one epoch is enough here
        run(pkg, train_args, work)
        predict = train_args + ["--predict", "--predict-output", "again.parquet"]
        predict[predict.index("out/net")] = "out/net_best_epoch_state.pt"
        run(pkg, predict, work)
        export = [
            "--data-config",
            "data.yaml",
            "--network-config",
            "net.py",
            "--model-prefix",
            "out/net_best_epoch_state.pt",
            "--export-onnx",
            "out/model.onnx",
        ]
        for k, v in SMALL_PART:
            export += ["--network-option", k, v]
        run(pkg, export, work)

    w, b = runs["weaver"][0] / "out", runs["beaver"][0] / "out"
    pw = ak.from_parquet(w / "predict_output" / "again.parquet")
    pb = ak.from_parquet(b / "predict_output" / "again.parquet")
    assert ak.to_list(pw) == ak.to_list(pb)
    assert (w / "model.onnx").exists() and (b / "model.onnx").exists()
    assert (w / "preprocess.json").read_text() == (b / "preprocess.json").read_text()
