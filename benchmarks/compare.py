"""Side-by-side benchmark of beaver's training/inference infrastructure: python vs rust backends.

    python benchmarks/compare.py [--files 8] [--jets-per-file 50000] [--workers 2] [--out results.md]

Each component runs on identical inputs with both backends (best of --repeat):
  read          parquet -> columns for one fetch (fetch_step of every file)
  derive        new_variables + selection (JetClass config)
  pad/stack     standardize/clip/pad/stack + shuffle of all input groups
  fetch         read + derive + pad/stack (what one DataLoader worker does per fetch)
  loader        end-to-end DataLoader throughput (jets/s delivered to the training loop)
  metrics       accuracy/AUC/rejection on a 10-class prediction set
  quantiles     auto-standardization percentiles
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from beaver.config.data_config import DataConfig  # noqa: E402
from beaver.data import BeaverDataset, FileReader  # noqa: E402
from beaver.data.kernels import VarParams, _native, finalize_group  # noqa: E402
from beaver.data.preprocess import derive_and_select, finalize  # noqa: E402
from tests.benchmarks_data import make_jetclass_file  # noqa: E402

BACKENDS = ("python", "rust")


def best(fn, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def loader_rate(cfg, files, backend, mode, workers, fetch_step, passes, total_jets) -> float:
    """Jets/s delivered to the consumer, measured over ``passes`` full passes of the data."""
    from beaver.data import ThreadedLoader

    os.environ["BEAVER_BACKEND"] = backend
    ds = BeaverDataset(
        cfg, files, batch_size=512, fetch_step=fetch_step, infinite=True, backend=backend
    )
    if mode == "threads":
        loader = ThreadedLoader(ds, prefetch=16)
    else:
        nw = workers if mode == "processes" else 0
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=None,
            num_workers=nw,
            persistent_workers=nw > 0,
            prefetch_factor=4 if nw else None,
        )
    it = iter(loader)
    next(it)  # start-up (worker spawn) is excluded
    batches = int(passes * total_jets / 512)
    t = time.perf_counter()
    n = sum(len(next(it)[1]) for _ in range(batches))
    rate = n / (time.perf_counter() - t)
    if hasattr(it, "close"):
        it.close()
    del it, loader
    return rate


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--jets-per-file", type=int, default=50_000)
    ap.add_argument(
        "--fetch-step", type=float, default=0.25, help="fraction of each file read per fetch"
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--passes", type=float, default=2.0, help="full data passes per loader measurement"
    )
    ap.add_argument("--metric-jets", type=int, default=2_000_000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=str, default=None, help="also write a markdown table here")
    args = ap.parse_args()
    if _native is None:
        sys.exit("beaver_native is not installed: pip install ./native")

    cfg = DataConfig.from_yaml(ROOT / "examples" / "jetclass" / "data.yaml")
    branches = sorted(cfg.get_load_branches())
    rows: list[tuple[str, str, float, float, str]] = []  # name, detail, python, rust, unit

    with tempfile.TemporaryDirectory() as d:
        files = []
        for i in range(args.files):
            p = Path(d) / f"jc_{i}.parquet"
            make_jetclass_file(p, args.jets_per_file, seed=i)
            files.append(str(p))
        reader = FileReader()
        take = int(args.jets_per_file * args.fetch_step)
        reads = [(f, 0, take) for f in files]
        n_fetch = take * len(files)
        detail = f"{n_fetch:,} jets from {len(files)} files"

        tables = {b: reader.read_many(reads, branches, backend=b) for b in BACKENDS}
        t = {
            b: best(lambda b=b: reader.read_many(reads, branches, backend=b), args.repeat)
            for b in BACKENDS
        }
        rows.append(("read parquet", detail, t["python"], t["rust"], "s"))

        t = {
            b: best(
                lambda b=b: derive_and_select(tables[b], cfg.new_variables, cfg.selection, b),
                args.repeat,
            )
            for b in BACKENDS
        }
        rows.append(
            (
                "new_variables + selection",
                f"{len(cfg.new_variables)} expressions",
                t["python"],
                t["rust"],
                "s",
            )
        )

        derived = {
            b: derive_and_select(tables[b], cfg.new_variables, cfg.selection, b) for b in BACKENDS
        }
        perm = np.random.default_rng(0).permutation(n_fetch)

        def pad_all(b):
            for g in cfg.inputs.values():
                params = [
                    VarParams(v.center, v.scale, v.min, v.max, v.pad_value) for v in g.variables
                ]
                finalize_group(
                    derived[b], g.variable_names, params, g.length, g.pad_mode, b, row_order=perm
                )

        nvars = sum(len(g.variables) for g in cfg.inputs.values())
        t = {b: best(lambda b=b: pad_all(b), args.repeat) for b in BACKENDS}
        rows.append(
            ("standardize/pad/stack + shuffle", f"{nvars} vars x 128", t["python"], t["rust"], "s")
        )

        def fetch(b):
            rng = np.random.default_rng(0)
            finalize(reader.read_many(reads, branches, backend=b), cfg, backend=b, rng=rng)

        t = {b: best(lambda b=b: fetch(b), args.repeat) for b in BACKENDS}
        rows.append(("full fetch (one worker)", detail, t["python"], t["rust"], "s"))

        total = args.jets_per_file * len(files)
        modes = (
            ("single", "single process"),
            ("processes", f"{args.workers} worker processes"),
            ("threads", "prefetch thread"),
        )
        for mode, label in modes:
            r = {
                b: loader_rate(
                    cfg, files, b, mode, args.workers, args.fetch_step, args.passes, total
                )
                for b in BACKENDS
            }
            rows.append(
                (
                    f"DataLoader: {label}",
                    f"{args.passes:g} passes, batch 512",
                    r["python"],
                    r["rust"],
                    "jets/s",
                )
            )

    from beaver.training.metrics import classification_metrics

    rng = np.random.default_rng(1)
    labels = rng.integers(0, 10, args.metric_jets)
    logits = rng.normal(size=(args.metric_jets, 10)) + 2.0 * np.eye(10)[labels]
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    t = {}
    for b in BACKENDS:
        os.environ["BEAVER_BACKEND"] = b
        t[b] = best(lambda: classification_metrics(labels, probs), max(1, args.repeat - 1))
    rows.append(
        (
            "metrics (acc, AUC, 18 rejections)",
            f"{args.metric_jets:,} jets x 10 classes",
            t["python"],
            t["rust"],
            "s",
        )
    )

    vals = rng.normal(size=20_000_000)
    t = {
        "python": best(lambda: np.percentile(vals, [16, 50, 84]), args.repeat),
        "rust": best(lambda: _native.quantiles(vals, [0.16, 0.5, 0.84]), args.repeat),
    }
    rows.append(("auto-standardization quantiles", "20M values", t["python"], t["rust"], "s"))

    cpu = platform.processor() or platform.machine()
    header = (
        f"beaver infrastructure: python vs rust | {platform.system()} {cpu}, {os.cpu_count()} cores, "
        f"rayon threads {_native.num_threads()}, torch {torch.__version__}"
    )
    lines = [
        header,
        "",
        "| component | workload | python | rust | speedup |",
        "|---|---|---|---|---|",
    ]
    for name, det, py, rs, unit in rows:
        if unit == "s":
            lines.append(
                f"| {name} | {det} | {py * 1e3:,.1f} ms | {rs * 1e3:,.1f} ms | **{py / rs:.1f}x** |"
            )
        else:
            lines.append(
                f"| {name} | {det} | {py:,.0f} {unit} | {rs:,.0f} {unit} | **{rs / py:.1f}x** |"
            )
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
