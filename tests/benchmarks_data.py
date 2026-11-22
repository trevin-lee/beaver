"""Synthetic JetClass-shaped parquet files (shared by tests and benchmarks)."""

from pathlib import Path

import awkward as ak
import numpy as np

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


def make_jetclass_file(path: Path, n: int, seed: int = 0) -> None:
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
    cols["jet_eta"] = rng.normal(0, 1, n).astype(np.float32)
    cols["jet_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    cols["jet_nparticles"] = counts.astype(np.float32)
    cols["jet_sdmass"] = rng.exponential(80, n).astype(np.float32)
    for k in ("tau1", "tau2", "tau3", "tau4"):
        cols[f"jet_{k}"] = rng.uniform(0, 0.5, n).astype(np.float32)
    lab = rng.integers(0, 10, n)
    for i, name in enumerate(LABELS):
        cols[name] = (lab == i).astype(np.float32)
    ak.to_parquet(ak.Array(cols), path, row_group_size=10_000)
