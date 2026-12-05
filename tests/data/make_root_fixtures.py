"""Write the small ROOT files tests/test_root_native.py reads, with ROOT itself (PyROOT).

uproot can't write std::vector branches, ROOT's other compression algorithms or embedded baskets,
so these come from ROOT: `python tests/data/make_root_fixtures.py` in an environment with PyROOT
(e.g. an LCG view), then `python tests/data/make_root_fixtures.py embedded` for the
file with embedded baskets (it exits without closing the file, as a crashed writer would). Deterministic: the same ROOT version writes the same files.
"""

import array
import os
import random
import sys

import ROOT

N = 300
ALGOS = {"zlib": 101, "lz4": 404, "zstd": 505, "lzma": 207, "none": 0}


def fill(path, compression, embedded=False):
    f = ROOT.TFile(path, "RECREATE", "", compression)
    t = ROOT.TTree("tree", "beaver ROOT reader fixture")
    rng = random.Random(7)
    vecs = {
        "vf": ROOT.std.vector("float")(),
        "vd": ROOT.std.vector("double")(),
        "vi": ROOT.std.vector("int")(),
        "vs": ROOT.std.vector("short")(),
        "vl": ROOT.std.vector("Long64_t")(),
        "vu": ROOT.std.vector("unsigned int")(),
        "vc": ROOT.std.vector("char")(),
        "vb": ROOT.std.vector("bool")(),
    }
    for k, v in vecs.items():
        t.Branch(k, v)
    flat = {
        "f": ("f", "F"),
        "d": ("d", "D"),
        "i": ("i", "I"),
        "l": ("q", "L"),
        "s": ("h", "S"),
        "u": ("I", "i"),
        "c": ("b", "B"),
        "uc": ("B", "b"),
        "o": ("B", "O"),
    }
    bufs = {}
    for k, (code, leaf) in flat.items():
        bufs[k] = array.array(code, [0])
        t.Branch(k, bufs[k], f"{k}/{leaf}")
    n = array.array("i", [0])
    arr = array.array("f", [0.0] * 64)
    fixed = array.array("f", [0.0] * 3)
    t.Branch("n", n, "n/I")
    t.Branch("arr", arr, "arr[n]/F")
    t.Branch("fixed", fixed, "fixed[3]/F")
    for b in t.GetListOfBranches():
        b.SetBasketSize(1024)  # many baskets per branch
    for e in range(N):
        m = rng.choice([0, 0, 1, 2, 3, 5, 8, 13])
        for k, v in vecs.items():
            v.clear()
            for j in range(m):
                x = rng.gauss(0, 100)
                v.push_back(
                    bool(j % 2) if k == "vb" else (x if k in ("vf", "vd") else int(x) % 120)
                )
        for k, b in bufs.items():
            x = rng.gauss(0, 1000)
            b[0] = (
                bool(e % 3)
                if k == "o"
                else (
                    x if k in ("f", "d") else abs(int(x)) % 120 if k in ("c", "uc", "u") else int(x)
                )
            )
        n[0] = m
        for j in range(m):
            arr[j] = rng.random()
        for j in range(3):
            fixed[j] = e + j
        t.Fill()
    if embedded:
        # a writer that died after an AutoSave: the baskets still in memory were saved inside the
        # TBranch metadata ("embedded"), and the file was never closed
        t.AutoSave("SaveSelf")
        f.Flush()
        os._exit(0)
    f.Write()
    f.Close()


if __name__ == "__main__":
    if sys.argv[1:] == ["embedded"]:
        fill("embedded.root", 404, embedded=True)
    for name, algo in ALGOS.items():
        fill(f"vectors_{name}.root", algo)
