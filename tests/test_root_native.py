"""beaver_native's ROOT basket reader must return exactly what uproot's tree.arrays returns."""

import shutil
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from beaver.data import root
from beaver.utils.data import fileio

uproot = pytest.importorskip("uproot")
pytestmark = pytest.mark.skipif(not root.available(), reason="beaver_native.read_root not built")

DATA = Path(__file__).parent / "data"
ALGOS = ["zlib", "lz4", "zstd", "none"]
VECTORS = ["vf", "vd", "vi", "vs", "vl", "vu", "vc", "vb"]
FLAT = ["f", "d", "i", "l", "s", "u", "c", "uc", "o"]
ALL = VECTORS + FLAT + ["n", "arr", "fixed"]
RANGES = [
    None,
    (0, 300),
    (0, 1),
    (17, 211),
    (100, 101),
    (299, 300),
    (150, 150),
    (-50, None),
    (250, 1000),
    (None, 40),
    (310, 400),
]


def same(a, b):
    """Same fields, same layout, and bit-identical values and offsets."""
    assert a.fields == b.fields
    assert a.layout.form == b.layout.form
    assert len(a) == len(b)
    for k in a.fields:
        x, y = a[k], b[k]
        if x.ndim > 1 and isinstance(x.layout, ak.contents.ListOffsetArray):
            assert np.array_equal(ak.to_numpy(ak.num(x)), ak.to_numpy(ak.num(y))), k
            x, y = ak.flatten(x), ak.flatten(y)
        u, v = ak.to_numpy(x), ak.to_numpy(y)
        assert u.dtype == v.dtype, k
        assert np.array_equal(u.view(np.uint8), v.view(np.uint8)), k


def rust_read(tree, names, rng, specs=None):
    start, stop = rng if rng is not None else (None, None)
    return root.read(tree, names, start, stop, {} if specs is None else specs)


def uproot_read(tree, names, rng):
    start, stop = rng if rng is not None else (None, None)
    return tree.arrays(names, entry_start=start, entry_stop=stop)


@pytest.mark.parametrize("algo", ALGOS)
def test_root_written_files_match_uproot(algo):
    with uproot.open(DATA / f"vectors_{algo}.root") as f:
        tree = f["tree"]
        specs = {}
        for rng in RANGES:
            same(rust_read(tree, ALL, rng, specs), uproot_read(tree, ALL, rng))
        assert not specs.get(root._FAILED)
        # every branch but the fixed-size array goes through Rust
        assert [k for k, s in specs.items() if s is None] == ["fixed"]
        assert {specs[k][5] for k in VECTORS} == {10} and specs["arr"][5] == 0


def test_unsupported_compression_falls_back_to_uproot():
    with uproot.open(DATA / "vectors_lzma.root") as f:
        tree, specs = f["tree"], {}
        for rng in RANGES[:4]:
            same(rust_read(tree, ALL, rng, specs), uproot_read(tree, ALL, rng))
        assert specs[root._FAILED]


def test_embedded_baskets_fall_back_to_uproot():
    with uproot.open(DATA / "embedded.root") as f:
        tree, specs = f["tree"], {}
        for rng in RANGES:
            same(rust_read(tree, ALL, rng, specs), uproot_read(tree, ALL, rng))
        assert all(specs[k] is None for k in ALL)


def test_field_order_follows_the_request():
    names = ["fixed", "o", "vf", "arr", "n", "d"]
    with uproot.open(DATA / "vectors_zstd.root") as f:
        out = rust_read(f["tree"], names, (3, 90))
        assert out.fields == names
        same(out, uproot_read(f["tree"], names, (3, 90)))


def test_corrupt_basket_raises_like_uproot(tmp_path):
    bad = tmp_path / "bad.root"
    shutil.copy(DATA / "vectors_lz4.root", bad)
    with uproot.open(bad) as f:
        seek = int(f["tree"]["vf"].member("fBasketSeek")[3])
        size = int(f["tree"]["vf"].member("fBasketBytes")[3])
    with open(bad, "r+b") as fh:  # flip a byte inside basket 3's LZ4 payload
        fh.seek(seek + size - 20)
        b = fh.read(1)
        fh.seek(seek + size - 20)
        fh.write(bytes([b[0] ^ 0xFF]))
    with uproot.open(bad) as f:
        tree = f["tree"]
        with pytest.raises(ValueError) as want:
            uproot_read(tree, ["vf"], None)
        specs = {}
        with pytest.raises(ValueError) as got:
            rust_read(tree, ["vf"], None, specs)
        assert specs[root._FAILED]
        assert "checksum" in str(want.value) and "checksum" in str(got.value)
        # the baskets before the bad one still read
        same(rust_read(tree, ["vf"], (0, 5), {}), uproot_read(tree, ["vf"], (0, 5)))


DTYPES = [
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float32",
    "float64",
    "bool",
]


@pytest.mark.parametrize("compression", [uproot.ZLIB(4), uproot.LZ4(1), uproot.ZSTD(3), None])
def test_uproot_written_files_match_uproot(tmp_path, compression):
    """Counted arrays and flat branches of every dtype, written in several baskets."""
    rng = np.random.default_rng(3)
    path = tmp_path / "t.root"
    types = {}
    for dt in DTYPES:
        types[f"flat_{dt}"] = dt
        types[f"jag_{dt}"] = f"var * {dt}"
    with uproot.recreate(path, compression=compression) as f:
        tree = f.mktree("tree", types)
        for n in [0, 1, 37, 500, 3, 260]:  # one basket per extend, including empty ones
            counts = rng.integers(0, 9, n)
            chunk = {}
            for dt in DTYPES:
                vals = rng.normal(0, 200, n + counts.sum())
                if dt == "bool":
                    vals = vals > 0
                elif dt.startswith("u"):
                    vals = np.abs(vals)
                chunk[f"flat_{dt}"] = vals[:n].astype(dt)
                chunk[f"jag_{dt}"] = ak.unflatten(vals[n:].astype(dt), counts)
            tree.extend(chunk)
    with uproot.open(path) as f:
        tree = f["tree"]
        names = tree.keys()
        specs = {}
        for r in [None, (0, 801), (1, 2), (38, 540), (500, 801), (37, 38), (800, 801)]:
            same(rust_read(tree, names, r, specs), uproot_read(tree, names, r))
        assert all(specs[k] is not None for k in names)


def test_read_files_match_with_and_without_rust(tmp_path, monkeypatch):
    """End to end through weaver's _read_files: several files, fetch ranges, kept-open trees."""
    from tests.test_root_reading import BRANCHES, make_root

    files = [make_root(tmp_path / f"jc_{i}.root", n, seed=i) for i, n in enumerate([700, 300])]
    files.append(str(DATA / "vectors_lz4.root"))
    ranges = [(0, 0.1), (0.1, 0.35), (0.35, 0.36), (0.5, 1), None]
    out = {}
    for mode in ["uproot", "rust"]:
        monkeypatch.setenv("BEAVER_ROOT_READER", mode)
        fileio._OPEN_TREES.clear()
        out[mode] = [fileio._read_files(files[:2], BRANCHES, r) for r in ranges]
        out[mode] += [fileio._read_files(files[2:], ["vf", "o", "arr"], r) for r in ranges]
    for entry in fileio._OPEN_TREES.values():
        entry[0].close()
    fileio._OPEN_TREES.clear()
    for a, b in zip(out["uproot"], out["rust"], strict=True):
        same(a, b)


def test_reader_setting(monkeypatch):
    monkeypatch.delenv("BEAVER_BACKEND", raising=False)
    monkeypatch.setenv("BEAVER_ROOT_READER", "auto")
    assert root.enabled()
    monkeypatch.setenv("BEAVER_BACKEND", "weaver")
    assert not root.enabled()
    monkeypatch.setenv("BEAVER_ROOT_READER", "rust")
    assert root.enabled()
    monkeypatch.setenv("BEAVER_ROOT_READER", "uproot")
    assert not root.enabled()
    monkeypatch.setenv("BEAVER_ROOT_READER", "fast")
    with pytest.raises(ValueError):
        root.enabled()


@pytest.mark.parametrize("algo", ["none", "zstd", "zlib"])
def test_bit_flips_raise_or_match_uproot(tmp_path, algo):
    """A damaged basket must end in a Python exception or uproot's own result, never a crash."""
    rng = np.random.default_rng(11)
    src = DATA / f"vectors_{algo}.root"
    with uproot.open(src) as f:
        t = f["tree"]
        baskets = [
            (int(s), int(n))
            for k in ALL
            for s, n in zip(
                t[k].member("fBasketSeek")[: t[k].num_baskets],
                t[k].member("fBasketBytes")[: t[k].num_baskets],
            )
        ]
    blob = src.read_bytes()
    for i in range(40):
        seek, size = baskets[rng.integers(len(baskets))]
        data = bytearray(blob)
        data[seek + int(rng.integers(size))] ^= 1 << int(rng.integers(8))
        bad = tmp_path / f"bad{i}.root"
        bad.write_bytes(bytes(data))
        with uproot.open(bad) as f:
            tree = f["tree"]
            try:
                want = uproot_read(tree, ALL, None)
            except Exception:
                want = None
            try:
                got = rust_read(tree, ALL, None)
            except Exception:
                got = None
            if want is None:
                assert got is None
            else:
                assert got is not None
                same(got, want)


def concat_uproot(paths, names, ranges):
    parts = []
    for p, r in zip(paths, ranges, strict=True):
        with uproot.open(p) as f:
            parts.append(uproot_read(f["tree"], names, r))
    return ak.concatenate(parts)


def test_read_many_joins_files_like_concatenate():
    paths = [DATA / f"vectors_{a}.root" for a in ["zlib", "lz4", "zstd", "none", "lz4"]]
    names = [n for n in ALL if n != "fixed"]
    for ranges in [
        [None] * 5,
        [(0, 10), (290, 300), (5, 5), (100, 220), (0, 1)],
        [(13, 77), None, (0, 300), (299, 300), (40, 41)],
    ]:
        files = [uproot.open(p) for p in paths]
        try:
            got = root.read_many([f["tree"] for f in files], names, ranges, [{} for _ in files])
        finally:
            for f in files:
                f.close()
        same(got, concat_uproot(paths, names, ranges))


def test_read_many_declines_what_it_cannot_decode(tmp_path):
    def attempt(paths, names):
        files = [uproot.open(p) for p in paths]
        try:
            trees = [f["tree"] for f in files]
            return root.read_many(trees, names, [None] * len(trees), [{} for _ in trees])
        finally:
            for f in files:
                f.close()

    lz4, lzma = DATA / "vectors_lz4.root", DATA / "vectors_lzma.root"
    assert attempt([lz4, lz4], ["vf", "fixed"]) is None  # a branch uproot must read
    assert attempt([lz4, lzma], ["vf", "o"]) is None  # a file Rust can't decompress
    assert attempt([lz4, DATA / "embedded.root"], ["vf"]) is None
    other = tmp_path / "other.root"  # "vf" as std::vector<double> in one file: a different type
    with uproot.recreate(other) as f:
        f.mktree("tree", {"vf": "var * float64"})
        f["tree"].extend({"vf": ak.Array([[1.0, 2.0], [3.0]])})
    assert attempt([lz4, other], ["vf"]) is None


def test_read_files_takes_one_pass_and_falls_back(monkeypatch):
    calls = []
    real = root._native.read_root_many

    def spy(jobs):
        calls.append(len(jobs))
        return real(jobs)

    monkeypatch.setattr(root._native, "read_root_many", spy, raising=False)
    monkeypatch.setenv("BEAVER_ROOT_READER", "rust")
    names = ["vf", "vi", "o", "arr"]
    paths = [str(DATA / f"vectors_{a}.root") for a in ["zlib", "lz4", "zstd"]]
    for files in [paths, paths + [str(DATA / "vectors_lzma.root")]]:
        fileio._OPEN_TREES.clear()
        calls.clear()
        got = fileio._read_files(files, names, (0.1, 0.6))
        want = concat_uproot(files, names, [(30, 180)] * len(files))
        same(got, want)
        assert calls == [len(files)]  # one call for the whole fetch (it fails over to per-file)
    for entry in fileio._OPEN_TREES.values():
        entry[0].close()
    fileio._OPEN_TREES.clear()


native_meta = pytest.mark.skipif(
    not hasattr(root._native, "root_tree_meta"), reason="beaver_native.root_tree_meta not built"
)


def write_uproot_tree(path, compression):
    """Flat and counted branches of every dtype in uneven baskets, including empty ones."""
    rng = np.random.default_rng(5)
    with uproot.recreate(path, compression=compression) as f:
        tree = f.mktree("tree", {**{f"f_{d}": d for d in DTYPES}, "j": "var * float32"})
        for n in [0, 9, 300, 1]:
            counts = rng.integers(0, 5, n)
            tree.extend(
                {
                    **{f"f_{d}": rng.integers(0, 100, n).astype(d) for d in DTYPES},
                    "j": ak.unflatten(rng.normal(size=counts.sum()).astype("f4"), counts),
                }
            )
    return path


def metadata_files(tmp_path):
    files = [DATA / f"vectors_{a}.root" for a in ALGOS]
    for c in [uproot.ZLIB(4), uproot.LZ4(1), uproot.ZSTD(3), None]:
        files.append(write_uproot_tree(tmp_path / f"u_{type(c).__name__}.root", c))
    return [str(f) for f in files]


@native_meta
def test_native_metadata_matches_uproot(tmp_path):
    """Entries, branch order and every branch's spec, or the lack of one, as uproot reads them."""
    files = metadata_files(tmp_path)
    for path, tree in zip(files, root.open_trees(files), strict=True):
        assert tree is not None, path
        with uproot.open(path) as f:
            ref = f["tree"]
            assert tree.num_entries == ref.num_entries
            assert tree.keys() == ref.keys()
            for name in ref.keys():
                want, got = root.branch_spec(ref[name]), tree.specs[name]
                assert (want is None) == (got is None), (path, name)
                if want is not None:
                    for a, b in zip(want[:3], got[:3], strict=True):
                        assert np.array_equal(a, b), (path, name)
                    assert want[3:] == got[3:], (path, name)
        tree.close()


@native_meta
def test_native_tree_declines_what_uproot_must_open(tmp_path):
    junk = tmp_path / "junk.root"
    junk.write_bytes(b"root" + bytes(200))
    paths = [
        str(DATA / "vectors_lzma.root"),  # TTree object compressed with XZ
        str(DATA / "embedded.root"),  # baskets inside the TBranch metadata
        str(junk),
        str(tmp_path / "missing.root"),
        "root://host//remote.root",
    ]
    assert root.open_trees(paths) == [None] * len(paths)
    assert root.open_trees([str(DATA / "vectors_zlib.root")], "nope") == [None]
    with pytest.raises(uproot.KeyInFileError):  # the same error as before, from uproot
        fileio._open_tree(str(DATA / "vectors_zlib.root"), "nope")
    fileio._OPEN_TREES.clear()


@native_meta
def test_native_tree_opens_uproot_only_when_needed(monkeypatch):
    monkeypatch.setenv("BEAVER_ROOT_READER", "rust")
    fileio._OPEN_TREES.clear()
    path = str(DATA / "vectors_zstd.root")
    with uproot.open(path) as f:
        ref = f["tree"]
        want = ref.arrays(filter_name=VECTORS + FLAT + ["arr"], entry_start=30, entry_stop=150)
        fixed = ref.arrays(filter_name=["fixed", "vf"], entry_start=30, entry_stop=150)
        globbed = ref.keys(filter_name=["v*", "/^f/"])
    got = fileio._read_root(path, VECTORS + FLAT + ["arr"], load_range=(0.1, 0.5))
    tree = fileio._OPEN_TREES[(path, None)][1]
    assert isinstance(tree, root.NativeTree) and tree._tree is None
    same(got, want)
    same(fileio._read_root(path, ["fixed", "vf"], load_range=(0.1, 0.5)), fixed)
    assert tree._tree is not None  # "fixed" needs uproot
    assert tree.keys(filter_name=["v*", "/^f/"]) == globbed
    fileio._OPEN_TREES[(path, None)][0].close()
    fileio._OPEN_TREES.clear()


@native_meta
def test_corrupt_metadata_never_crashes(tmp_path):
    """Flipped bytes in the file header, the key list and the TTree object, and truncations: the
    parser returns metadata or declines (and uproot takes the file), never raises or panics."""
    src = DATA / "vectors_none.root"
    data = src.read_bytes()
    with uproot.open(src) as f:
        k = f.key("tree")
        tree_at, tree_len = k.fSeekKey, k.fNbytes
    rng = np.random.default_rng(11)
    paths = []
    for i in range(300):
        buf = bytearray(data)
        lo, hi = [(0, 100), (len(data) - 400, len(data)), (tree_at, tree_at + tree_len)][i % 3]
        for at in rng.integers(lo, hi, rng.integers(1, 4)):
            buf[at] ^= 1 << int(rng.integers(0, 8))
        paths.append(tmp_path / f"flip{i}.root")
        paths[-1].write_bytes(bytes(buf))
    for n in list(range(0, 400, 7)) + list(range(tree_at, tree_at + tree_len, 97)):
        paths.append(tmp_path / f"cut{n}.root")
        paths[-1].write_bytes(data[:n])
    metas = root._native.root_tree_meta([str(p) for p in paths], None)
    assert len(metas) == len(paths)
    assert all((m is None) != (err is None) for m, err in metas)
