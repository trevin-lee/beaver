"""Damaged inputs and interrupted runs end in a clear error or a correct result, never a hang.

Each loading scenario runs in its own interpreter with a hard time limit, so a hang fails the test
instead of stalling the suite. "Clear" means the error names the problem: the bad file, or the
selection that left nothing to load.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.benchmarks_data import make_jetclass_file, make_jetclass_h5, make_jetclass_root

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (ROOT / "examples" / "jetclass" / "data.yaml").read_text()
# fixed-length arrays with a stored mask, as weaver's HDF5 users store jets
H5_CONFIG = """
selection:
new_variables:
   part_pt: np.hypot(part_px, part_py)
preprocess:
  method: manual
  data_fraction: 0.5
inputs:
   pf_features:
      length: 128
      vars: [[part_pt, 0, 0.05], [part_deta, null], [part_dphi, null]]
   pf_mask:
      length: 128
      vars: [[part_mask, null]]
labels:
   type: simple
   value: [label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl]
observers: [jet_pt]
"""
N = 300  # jets per file
TIMEOUT = 150  # generous: spawned workers on a busy CI runner; a hang never finishes at all

LOAD = """
import json, os, signal, sys
import numpy as np, torch
from beaver.utils.dataset import SimpleIterDataset

o = json.loads(sys.argv[1])
np.random.seed(1)
torch.manual_seed(1)
kw = dict(o["kw"])
kw["load_range_and_fraction"] = (tuple(kw.pop("range", (0, 1))), 1, 1)
batched = o.get("batched", False)
ds = SimpleIterDataset({"_": o["files"]}, o["config"], batch_size=32,
                       **kw, **({"yield_batches": True} if batched else {}))
ds.drop_last = False  # batched mode: count every jet, as the per-sample loader below does
loader = torch.utils.data.DataLoader(
    ds, batch_size=None if batched else 32, num_workers=o["workers"],
    multiprocessing_context=o.get("start") if o["workers"] else None)
it = iter(loader)
n = 0
try:
    for i, b in enumerate(it):
        n += len(b[1]["_label_"])
        if i == 3 and o.get("then"):
            exec(o["then"])
        if i + 1 >= o.get("max_batches", 10**9):
            break
except Exception:
    if not o.get("report"):
        raise
    # torch's SIGCHLD handler raises again whenever a worker exits after one has died: that can cut
    # the traceback short or empty the output at interpreter exit. Report the error, then leave.
    import traceback
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    traceback.print_exc(file=sys.stdout)
    sys.stdout.flush()
    for w in it._workers:
        w.kill()
    os._exit(1)
print("ENTRIES", n)
"""


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    d = tmp_path_factory.mktemp("good")
    files = {}
    for fmt, make in (
        ("parquet", make_jetclass_file),
        ("root", make_jetclass_root),
        ("h5", make_jetclass_h5),
    ):
        files[fmt] = []
        for i in range(3):
            p = d / f"good_{i}.{fmt}"
            make(p, N, seed=i)
            files[fmt].append(str(p))
    return files


def load(tmp_path, files, workers=0, config=CONFIG, env=None, **opts):
    """Iterate a SimpleIterDataset over `files` in a fresh interpreter: (returncode, output, entries)."""
    cfg = tmp_path / "data.yaml"
    cfg.write_text(config)
    opts = {"files": [str(f) for f in files], "config": str(cfg), "workers": workers, **opts}
    opts.setdefault("kw", {"for_training": True, "fetch_step": 0.5})
    proc = subprocess.run(
        [sys.executable, "-c", LOAD, json.dumps(opts)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), **(env or {})},
        capture_output=True,
        text=True,
        timeout=TIMEOUT,  # a hang raises TimeoutExpired: the test fails, the suite goes on
    )
    out = proc.stdout + proc.stderr
    entries = [int(line.split()[1]) for line in out.splitlines() if line.startswith("ENTRIES")]
    return proc.returncode, out, entries[0] if entries else None


def damage(kind, fmt, good, path):
    data = Path(good[fmt][0]).read_bytes()
    if kind == "empty":
        data = b""
    elif kind == "truncated":
        data = data[: len(data) // 2]
    elif kind == "garbage":
        data = os.urandom(len(data))
    elif kind == "other-format":  # e.g. a Parquet file named .root
        data = Path(good["parquet" if fmt != "parquet" else "root"][0]).read_bytes()
    path.write_bytes(data)
    return path


KINDS = ["empty", "truncated", "garbage", "other-format"]


@pytest.mark.parametrize("fmt", ["parquet", "root", "h5"])
@pytest.mark.parametrize("kind", KINDS)
def test_unreadable_file_is_skipped_and_named(kind, fmt, good, tmp_path):
    bad = damage(kind, fmt, good, tmp_path / f"broken.{fmt}")
    files = [good[fmt][0], bad, *good[fmt][1:]]
    config = H5_CONFIG if fmt == "h5" else CONFIG
    rc, out, entries = load(tmp_path, files, config=config)
    assert rc == 0, out[-3000:]
    assert entries == 3 * N  # every jet of the readable files, none twice
    assert "broken." in out  # the log says which file was skipped


@pytest.mark.parametrize("start", ["fork", "spawn"])
@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_unreadable_file_with_workers(start, batched, good, tmp_path):
    if start == "fork" and not hasattr(os, "fork"):
        pytest.skip("needs fork()")
    bad = damage("garbage", "root", good, tmp_path / "broken.root")
    files = [good["root"][0], bad, *good["root"][1:]]
    rc, out, entries = load(tmp_path, files, workers=2, start=start, batched=batched)
    assert rc == 0, out[-3000:]
    assert entries == 3 * N


@pytest.mark.parametrize(
    "kw",
    [
        {"for_training": True, "fetch_step": 0.5},
        {"for_training": False, "fetch_by_files": True, "fetch_step": 1},
        {"for_training": True, "fetch_step": 0.5, "infinity_mode": True, "async_load": False},
        {"for_training": True, "fetch_step": 1.0, "in_memory": True},
    ],
    ids=["train", "test", "infinity", "in-memory"],
)
def test_no_readable_file_fails_fast(kw, tmp_path):
    files = [tmp_path / f"broken_{i}.parquet" for i in range(3)]
    for f in files:
        f.write_bytes(b"")
    rc, out, _ = load(tmp_path, files, kw=kw)
    assert rc != 0 and "Zero entries loaded when reading files" in out and "broken_" in out


@pytest.fixture(scope="module")
def no_pass(tmp_path_factory, good):
    """A file none of whose jets pass `jet_pt > 100` (the others all do)."""
    import awkward as ak

    jets = ak.from_parquet(good["parquet"][1])
    jets["jet_pt"] = jets["jet_pt"] * 0
    path = tmp_path_factory.mktemp("nopass") / "no_pass.parquet"
    ak.to_parquet(jets, path)
    return str(path)


SELECT = CONFIG.replace("selection:\n", "selection: jet_pt > 100\n", 1)
NOTHING = CONFIG.replace("selection:\n", "selection: jet_pt < 0\n", 1)


@pytest.mark.parametrize(
    "kw,workers",
    [
        ({"for_training": True, "fetch_by_files": True, "fetch_step": 1}, 0),
        ({"for_training": False, "fetch_by_files": True, "fetch_step": 1}, 2),
        ({"for_training": True, "fetch_step": 0.25}, 2),
        ({"for_training": True, "fetch_step": 1.0, "in_memory": True, "max_batches": 30}, 2),
    ],
    ids=["by-files", "by-files-workers", "fraction-workers", "in-memory-workers"],
)
def test_file_with_no_selected_jet_is_skipped(kw, workers, good, no_pass, tmp_path):
    """weaver crashes (ValueError: not enough values to unpack) on a fetch the selection empties."""
    files = [good["parquet"][0], no_pass, good["parquet"][2]]
    kw = dict(kw)
    max_batches = kw.pop("max_batches", None)  # in-memory mode repeats forever, as weaver's does
    opts = {"max_batches": max_batches} if max_batches else {}
    rc, out, entries = load(tmp_path, files, workers=workers, config=SELECT, kw=kw, **opts)
    assert rc == 0, out[-3000:]
    assert entries == (30 * 32 if max_batches else 2 * N)


@pytest.mark.parametrize("workers", [0, 2])
def test_selection_that_keeps_nothing(workers, good, tmp_path):
    finite = {"for_training": True, "fetch_step": 0.5}
    rc, out, entries = load(tmp_path, good["parquet"], workers=workers, config=NOTHING, kw=finite)
    assert rc == 0 and entries == 0, out[-3000:]  # an empty epoch
    # infinity mode refetches forever: it must stop with an error instead of spinning
    endless = {**finite, "infinity_mode": True}
    rc, out, _ = load(tmp_path, good["parquet"], workers=workers, config=NOTHING, kw=endless)
    assert rc != 0 and "No entries passed the selection" in out, out[-3000:]


def test_worker_whose_files_select_nothing_in_infinity_mode(good, no_pass, tmp_path):
    """The DataLoader takes batches from its workers in turn: one spinning worker stalls them all."""
    files = [good["parquet"][0], no_pass]  # worker 1 gets only `no_pass`
    kw = {"for_training": True, "fetch_step": 0.5, "infinity_mode": True}
    rc, out, _ = load(tmp_path, files, workers=2, config=SELECT, kw=kw, max_batches=200)
    assert rc != 0 and "No entries passed the selection" in out and "no_pass" in out


@pytest.mark.parametrize("keep_open", ["1", "0"])
@pytest.mark.parametrize("action", ["delete", "truncate", "overwrite"])
@pytest.mark.parametrize("workers", [0, 2])
def test_file_damaged_mid_epoch(action, keep_open, workers, good, tmp_path):
    files = []
    for i, f in enumerate(good["root"]):
        files.append(tmp_path / f"f{i}.root")
        files[-1].write_bytes(Path(f).read_bytes())
    victim = str(files[1])
    then = {
        "delete": f"os.remove({victim!r})",
        "truncate": f"os.truncate({victim!r}, os.path.getsize({victim!r}) // 3)",
        "overwrite": f"f = open({victim!r}, 'r+b'); f.seek(4096); f.write(os.urandom(8192)); f.close()",
    }[action]
    kw = {"for_training": True, "fetch_step": 0.1}
    rc, out, _ = load(
        tmp_path,
        files,
        workers=workers,
        kw=kw,
        then=then,
        env={"BEAVER_KEEP_FILES_OPEN": keep_open},
    )
    # weaver's behaviour, in time: the file is skipped, or a worker left with nothing names it
    assert rc == 0 or "f1.root" in out, out[-3000:]


@pytest.mark.parametrize("batched", [False, True], ids=["samples", "batched"])
def test_killed_worker_is_reported(batched, good, tmp_path):
    kw = {"for_training": True, "fetch_step": 0.1}
    then = "os.kill(it._workers[0].pid, signal.SIGKILL)"  # what the OOM killer does
    rc, out, _ = load(
        tmp_path, good["parquet"], workers=2, kw=kw, then=then, batched=batched, report=True
    )
    # a hang would raise TimeoutExpired in load(). PyTorch's message depends on where the parent is
    # when the worker dies ("exited unexpectedly", "Connection reset by peer", or an EOFError
    # mid-transfer), so only the error itself is checked.
    assert rc == 1 and "Traceback" in out and "ENTRIES" not in out, out[-3000:]


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_checkpoint_write_cut_short_keeps_the_old_file(error, tmp_path):
    from beaver.train import _write_atomic

    path = tmp_path / "net_best_epoch_state.pt"
    path.write_bytes(b"previous best")

    def write(tmp):
        Path(tmp).write_bytes(b"half of the new")
        raise error

    with pytest.raises(type(error)):
        _write_atomic(write, str(path))
    assert path.read_bytes() == b"previous best"
    assert os.listdir(tmp_path) == [path.name]  # no partial file left behind

    _write_atomic(lambda tmp: Path(tmp).write_bytes(b"new best"), str(path))
    assert path.read_bytes() == b"new best"
    assert os.listdir(tmp_path) == [path.name]


# ---------------------------------------------------------------------------------------------
# distributed training: 2 CPU ranks (gloo) under torchrun, through the command line

NET = """
import torch

class Net(torch.nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = torch.nn.Linear(n_in, n_out)

    def forward(self, points, features, lorentz_vectors, mask):
        return self.fc((features * mask).sum(-1))

def get_model(data_config, **kwargs):
    return Net(len(data_config.input_dicts["pf_features"]), len(data_config.label_value)), {}

def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
"""

DDP_RUN = """
import json, os, sys
import beaver.train as t

if os.environ.get("NO_FIX"):  # weaver's loop: each rank stops when its own data runs out
    class Each:
        def __init__(self, loader, dev):
            self.loader = loader
        def __getattr__(self, name):
            return getattr(self.loader, name)
        def __iter__(self):
            return iter(self.loader)
    t._StopTogether = Each
if os.environ.get("FAIL_RANK") == os.environ["RANK"]:
    stop_together = t._StopTogether.__iter__
    def failing(self):
        for i, batch in enumerate(stop_together(self)):
            if i == 2:
                raise RuntimeError("rank failed on purpose")
            yield batch
    t._StopTogether.__iter__ = failing
sys.argv = ["beaver"] + json.loads(sys.argv[1])
from beaver.cli import main
main()
"""


ARGS = ["--data-train", "train_*.parquet", "--data-test", "test_*.parquet",
        "--data-config", "data.yaml", "--network-config", "net.py", "--model-prefix", "out/net",
        "--num-epochs", "2", "--batch-size", "32", "--fetch-step", "0.5", "--num-workers", "0",
        "--gpus", "", "--predict-output", "pred.parquet"]  # fmt: skip


def workdir(tmp_path, train_files):
    for i, f in enumerate(train_files):
        (tmp_path / f"train_{i}.parquet").symlink_to(f)
    (tmp_path / "test_0.parquet").symlink_to(train_files[0])
    (tmp_path / "data.yaml").write_text(CONFIG)
    (tmp_path / "net.py").write_text(NET)


def ddp(tmp_path, train_files, timeout, env=None):
    import socket

    workdir(tmp_path, train_files)
    (tmp_path / "run.py").write_text(DDP_RUN)
    args = ARGS + ["--backend", "gloo"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torchrun = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_addr",
        "127.0.0.1",
    ]
    log = tmp_path / "log.txt"
    with open(log, "w") as f:  # a file, not a pipe: ranks left running can't hold the test up
        proc = subprocess.Popen(
            [*torchrun, "--master_port", str(port), "run.py", json.dumps(args)],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT / "src"),
                "OMP_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
                # gloo otherwise binds to the interface the hostname resolves to, which on CI's
                # macOS runners is unreachable, so the ranks never connect
                "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
                **(env or {}),
            },
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)  # torchrun starts each rank in its own process group
            proc.wait()
            rc = None  # hung
    return rc, log.read_text()


def _kill_tree(pid):
    children = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    for child in children.split():
        _kill_tree(int(child))
    try:
        os.kill(pid, 9)
    except ProcessLookupError:
        pass


ddp_only = pytest.mark.skipif(
    not __import__("torch").distributed.is_gloo_available(), reason="needs torch.distributed gloo"
)
# On GitHub's macOS runners (virtual machines) the gloo ranks never connect, even pinned to the
# loopback interface, and time out with no output; the same tests pass on macOS hardware and on
# Linux CI, which runs them.
no_macos_ci = pytest.mark.skipif(
    sys.platform == "darwin" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="gloo ranks can't connect on GitHub's macOS runners",
)


@ddp_only
@no_macos_ci
def test_ddp_ranks_with_uneven_data_finish(good, tmp_path):
    """3 files on 2 ranks: rank 0 reads 2, rank 1 reads 1, so rank 1 runs out of batches first."""
    rc, out = ddp(tmp_path, good["parquet"], timeout=TIMEOUT)
    assert rc == 0, out[-4000:]
    assert (tmp_path / "out" / "predict_output" / "pred.parquet").exists()


@ddp_only
def test_ddp_uneven_data_hangs_without_the_fix(good, tmp_path):
    rc, out = ddp(tmp_path, good["parquet"], timeout=45, env={"NO_FIX": "1"})
    assert rc != 0  # None: hung (gloo waits 30 minutes, NCCL 10)


@ddp_only
@no_macos_ci
def test_ddp_rank_that_fails_stops_the_run(good, tmp_path):
    rc, out = ddp(tmp_path, good["parquet"], timeout=TIMEOUT, env={"FAIL_RANK": "1"})
    assert rc not in (0, None) and "rank failed on purpose" in out


# ---------------------------------------------------------------------------------------------
# checkpoints: a save cut short by a full disk or Ctrl-C

CLI_RUN = """
import json, os, shutil, sys
import torch

fault = os.environ.get("FAULT", "")
copy2, save = shutil.copy2, torch.save

def failing_copy2(src, dst, *args, **kwargs):
    if fault == "disk-full" and "best_epoch_state" in str(dst):
        data = open(src, "rb").read()
        open(dst, "wb").write(data[: len(data) // 2])
        raise OSError(28, "No space left on device")
    return copy2(src, dst, *args, **kwargs)

def interrupted_save(obj, f, *args, **kwargs):
    if fault == "ctrl-c" and "_epoch-1_state.pt" in str(f):
        save(obj, f, *args, **kwargs)
        os.truncate(f, os.path.getsize(f) // 2)
        raise KeyboardInterrupt
    return save(obj, f, *args, **kwargs)

shutil.copy2, torch.save = failing_copy2, interrupted_save
prog = sys.argv[1]
sys.argv = [prog] + json.loads(sys.argv[2])
if prog == "weaver":
    from weaver.train import main
else:
    from beaver.cli import main
main()
"""


def cli(tmp_path, extra, prog="beaver", fault=""):
    proc = subprocess.run(
        [sys.executable, "-c", CLI_RUN, prog, json.dumps(ARGS + extra)],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "FAULT": fault,
        },
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    return proc.returncode, proc.stdout + proc.stderr


def unreadable_checkpoints(tmp_path):
    import torch

    bad = []
    for f in sorted((tmp_path / "out").glob("*.pt")):
        try:
            torch.load(f, map_location="cpu")
        except Exception:
            bad.append(f.name)
    return bad


BEST = ["--model-prefix", "out/net_best_epoch_state.pt"]


def disk_full_while_saving_the_best(tmp_path, good, prog="beaver"):
    workdir(tmp_path, good["parquet"])
    rc, out = cli(tmp_path, ["--num-epochs", "1"], prog)
    assert rc == 0, out[-3000:]
    # resumed, epoch 1 is the run's first validation, so always a new best: its copy fails
    rc, out = cli(tmp_path, ["--load-epoch", "0"], prog, fault="disk-full")
    assert rc != 0 and "No space left on device" in out, out[-3000:]
    return unreadable_checkpoints(tmp_path)


def test_disk_full_while_saving_the_best_checkpoint(good, tmp_path):
    assert disk_full_while_saving_the_best(tmp_path, good) == []  # the previous best is intact
    assert not list((tmp_path / "out").glob("*.partial"))
    rc, out = cli(tmp_path, ["--predict", *BEST])
    assert rc == 0, out[-3000:]


def test_ctrl_c_while_saving_a_checkpoint(good, tmp_path):
    workdir(tmp_path, good["parquet"])
    rc, out = cli(tmp_path, ["--num-epochs", "3"], fault="ctrl-c")
    assert rc != 0 and "KeyboardInterrupt" in out
    assert unreadable_checkpoints(tmp_path) == []
    # resuming from the epoch that wasn't saved names the missing file ...
    rc, out = cli(tmp_path, ["--num-epochs", "3", "--load-epoch", "1"])
    assert rc != 0 and "net_epoch-1_state.pt" in out
    # ... and the one before it resumes
    rc, out = cli(tmp_path, ["--num-epochs", "3", "--load-epoch", "0"])
    assert rc == 0, out[-3000:]
