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


def make_jetclass_root(
    path: Path, n: int, seed: int = 0, treename: str = "tree", basket: int = 200
) -> None:
    """The same jets as `make_jetclass_file(path.with_suffix(".parquet"), n, seed)`, as a TTree
    (`treename` may include a directory, e.g. "mmtree/tree").

    Laid out like the real JetClass files: LZ4(4) and baskets of `basket` jets (JetClass's
    particle branches hold ~195 jets, ~30 kB, per basket). One `extend` would write a single
    zlib basket per branch, so a fetch of a few hundred jets would decompress the whole branch,
    which no real file makes either package do."""
    import uproot

    table = _jets(path, n, seed)
    with uproot.recreate(path, compression=uproot.LZ4(4)) as f:
        # a classic TTree like JetClass's (uproot >= 5.7 writes an RNTuple for f["tree"] = ...)
        tree = f.mktree(treename, {k: table[k].type.content for k in table.fields})
        for start in range(0, n, basket):
            tree.extend({k: table[k][start : start + basket] for k in table.fields})


def make_jetclass_h5(path: Path, n: int, seed: int = 0, length: int = 128) -> None:
    """The same jets as an HDF5 file of fixed-length arrays (how weaver's HDF5 users store them):
    particle variables zero-padded to `length`, plus `part_mask`."""
    import tables

    table = _jets(path, n, seed)
    with tables.open_file(str(path), "w") as f:
        for k in table.fields:
            col = table[k]
            if col.ndim == 2:
                col = ak.fill_none(ak.pad_none(col, length, clip=True), 0)
            f.create_array(f.root, k, ak.to_numpy(col).astype(np.float32))
        mask = ak.fill_none(ak.pad_none(ak.ones_like(table["part_px"]), length, clip=True), 0)
        f.create_array(f.root, "part_mask", ak.to_numpy(mask).astype(np.float32))


def _jets(path, n, seed):
    pq = Path(path).with_suffix(".parquet")
    if not pq.exists():
        make_jetclass_file(pq, n, seed=seed)
    return ak.from_parquet(pq)
