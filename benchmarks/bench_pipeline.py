"""Time each stage of one data fetch on synthetic JetClass-shaped parquet.

python benchmarks/bench_pipeline.py [--jets 200000] [--backend python|rust]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import awkward as ak
import numpy as np

from beaver.config.data_config import DataConfig
from beaver.data.expr import build_new_variables
from beaver.data.kernels import VarParams, finalize_group
from beaver.data.preprocess import apply_selection, build_labels
from beaver.data.reader import FileReader

ROOT = Path(__file__).resolve().parent.parent
LABELS = [
    "label_QCD",
    "label_Hbb",
    "label_Hcc",
    "label_Hgg",
    "label_H4q",
    "label_Hqql",
    "label_Zqq",
    "label_Wqq",
    "label_Tbqq",
    "label_Tbl",
]


def make_file(path: Path, n: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    counts = rng.integers(5, 110, n)
    tot = counts.sum()

    def jag(x):
        return ak.unflatten(ak.Array(x.astype(np.float32)), counts)

    pt = rng.exponential(20, tot) + 0.5
    eta, phi = rng.normal(0, 0.2, tot), rng.normal(0, 0.2, tot)
    cols = {
        "part_px": jag(pt * np.cos(phi)),
        "part_py": jag(pt * np.sin(phi)),
        "part_pz": jag(pt * np.sinh(eta)),
        "part_energy": jag(pt * np.cosh(eta)),
        "part_deta": jag(eta),
        "part_dphi": jag(phi),
        "part_charge": jag(rng.integers(-1, 2, tot)),
    }
    for k in ("d0val", "d0err", "dzval", "dzerr"):
        cols[f"part_{k}"] = jag(rng.normal(size=tot))
    for k in ("isChargedHadron", "isNeutralHadron", "isPhoton", "isElectron", "isMuon"):
        cols[f"part_{k}"] = jag(rng.integers(0, 2, tot))
    cols["jet_pt"] = ak.sum(cols["part_px"], axis=1) * 0 + 600.0
    cols["jet_energy"] = ak.sum(cols["part_energy"], axis=1)
    lab = rng.integers(0, 10, n)
    for i, name in enumerate(LABELS):
        cols[name] = (lab == i).astype(np.float32)
    ak.to_parquet(ak.Array(cols), path, row_group_size=10_000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jets", type=int, default=200_000)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    cfg = DataConfig.from_yaml(ROOT / "examples" / "jetclass" / "data.yaml")
    branches = sorted(cfg.get_load_branches())
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "jets.parquet"
        make_file(f, args.jets)
        reader = FileReader()
        times: dict[str, list[float]] = {}

        @contextmanager
        def timed(name: str):
            t = time.perf_counter()
            yield
            times.setdefault(name, []).append(time.perf_counter() - t)

        perm = np.random.default_rng(0).permutation(args.jets)
        for _ in range(args.repeat):
            with timed("read parquet"):
                table = reader.read(f, branches)
            with timed("new_variables"):
                table = build_new_variables(dict(table), cfg.new_variables)
            with timed("selection"):
                table = apply_selection(table, cfg.selection)
            with timed("labels"):
                build_labels(table, cfg)
            for name, g in cfg.inputs.items():
                params = [
                    VarParams(v.center, v.scale, v.min, v.max, v.pad_value) for v in g.variables
                ]
                with timed(f"finalize+shuffle {name} ({len(params)}x{g.length})"):
                    finalize_group(
                        table,
                        g.variable_names,
                        params,
                        g.length,
                        g.pad_mode,
                        args.backend,
                        row_order=perm,
                    )

    total = sum(min(v) for v in times.values())
    print(f"{args.jets:,} jets, backend={args.backend or 'auto'}; best of {args.repeat}")
    for k, v in times.items():
        print(f"  {k:34s} {min(v) * 1e3:9.1f} ms  {100 * min(v) / total:5.1f}%")
    print(f"  {'total':34s} {total * 1e3:9.1f} ms  -> {args.jets / total:,.0f} jets/s per process")


if __name__ == "__main__":
    main()
