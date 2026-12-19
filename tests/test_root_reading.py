"""beaver keeps ROOT files open between fetches; it must read exactly what reopening reads."""

import multiprocessing as mp

import awkward as ak
import pytest

from beaver.data import root
from beaver.utils.data import fileio
from tests.benchmarks_data import make_jetclass_file

uproot = pytest.importorskip("uproot")

BRANCHES = ["part_px", "part_py", "part_pz", "part_energy", "part_deta", "jet_pt", "label_QCD"]


def make_root(path, n, seed):
    pq = path.with_suffix(".parquet")
    make_jetclass_file(pq, n, seed=seed)
    table = ak.from_parquet(pq)
    with uproot.recreate(path) as f:
        # a classic TTree like JetClass's (uproot >= 5.7 writes an RNTuple for f["tree"] = ...)
        tree = f.mktree("tree", {k: table[k].type.content for k in table.fields})
        tree.extend({k: table[k] for k in table.fields})
    return str(path)


@pytest.fixture(scope="module")
def root_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("root")
    return [make_root(d / f"jc_{i}.root", n, seed=i) for i, n in enumerate([700, 500, 900, 300])]


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    fileio._OPEN_TREES.clear()
    yield
    for entry in fileio._OPEN_TREES.values():
        entry[0].close()
    fileio._OPEN_TREES.clear()


def read(files, ranges, keep_open, monkeypatch, branches=BRANCHES):
    monkeypatch.setenv("BEAVER_KEEP_FILES_OPEN", "1" if keep_open else "0")
    return [fileio._read_files(files, branches, r) for r in ranges]


RANGES = [(0, 0.1), (0.1, 0.35), (0.35, 0.36), (0.5, 1), None]


def test_kept_open_reads_match_reopening(root_files, monkeypatch):
    ref = read(root_files, RANGES, False, monkeypatch)
    new = read(root_files, RANGES, True, monkeypatch)
    assert len(fileio._OPEN_TREES) == len(root_files)
    for a, b in zip(ref, new, strict=True):
        assert a.fields == b.fields  # same field order as filter_name
        assert ak.to_list(a) == ak.to_list(b)


def test_patterns_still_match_like_filter_name(root_files, monkeypatch):
    pattern = ["part_p*", "jet_pt"]
    (a,) = read(root_files, [(0, 0.5)], False, monkeypatch, pattern)
    (b,) = read(root_files, [(0, 0.5)], True, monkeypatch, pattern)
    assert a.fields == b.fields and ak.to_list(a) == ak.to_list(b)


def test_open_file_cap_evicts_oldest(root_files, monkeypatch):
    monkeypatch.setattr(fileio, "_max_open_files", lambda: 2)
    ref = read(root_files, RANGES, False, monkeypatch)
    new = read(root_files, RANGES, True, monkeypatch)
    assert len(fileio._OPEN_TREES) == 2
    assert [ak.to_list(x) for x in ref] == [ak.to_list(x) for x in new]


def test_max_open_files_setting_caps_the_cache(root_files, monkeypatch):
    monkeypatch.setenv("BEAVER_MAX_OPEN_FILES", "1")
    ref = read(root_files, RANGES, False, monkeypatch)
    new = read(root_files, RANGES, True, monkeypatch)
    assert len(fileio._OPEN_TREES) == 1
    assert [ak.to_list(x) for x in ref] == [ak.to_list(x) for x in new]
    monkeypatch.setenv("BEAVER_MAX_OPEN_FILES", "many")
    with pytest.raises(ValueError, match="BEAVER_MAX_OPEN_FILES"):
        fileio._max_open_files()


def _child_reads(files, out):
    out.put((len(fileio._OPEN_TREES), ak.to_list(fileio._read_files(files, BRANCHES, (0, 0.2)))))


def test_forked_worker_opens_its_own_handles(root_files, monkeypatch):
    monkeypatch.setenv("BEAVER_KEEP_FILES_OPEN", "1")
    parent = ak.to_list(fileio._read_files(root_files, BRANCHES, (0, 0.2)))
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    p = ctx.Process(target=_child_reads, args=(root_files, out))
    p.start()
    n_inherited, child = out.get(timeout=60)
    p.join(30)
    assert n_inherited == len(root_files)  # inherited the dict...
    assert child == parent  # ...but reopened in the child (pid check) and read the same


def test_kept_open_files_hold_no_arrays(root_files):
    # weaver closes the file after each read; a kept-open file must not keep what it returned
    # (uproot's default array cache would hold up to 100 MB per file, i.e. ~100 GB over JetClass)
    for start in (0.0, 0.25, 0.5):
        for f in root_files:
            fileio._read_root(f, BRANCHES, load_range=(start, start + 0.25))
    for f, tree, *_ in fileio._OPEN_TREES.values():
        if isinstance(tree, root.NativeTree):  # uproot opens it only if a branch needs it
            assert tree.uproot().file.array_cache is None
            continue
        assert f.file.array_cache is None
        assert tree.file.array_cache is None
