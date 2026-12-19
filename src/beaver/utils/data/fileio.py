# Vendored from weaver-core 0.5.5 (79f4316), weaver/utils/data/fileio.py
# MIT License, Copyright (c) 2020 Huilin Qu. https://github.com/hqucms/weaver-core
# Only import paths are changed (weaver -> beaver), plus changes marked `beaver`; keep in sync with
# upstream.

import collections
import math
import os
import awkward as ak
import tqdm
import traceback
from .tools import _concat
from ..logger import _logger, warn_n_times
from ...data import root as _root  # beaver


def _read_hdf5(filepath, branches, load_range=None):
    import tables

    tables.set_blosc_max_threads(4)
    with tables.open_file(filepath) as f:
        outputs = {k: getattr(f.root, k)[:] for k in branches}
    if load_range is None:
        load_range = (0, 1)
    start = math.trunc(load_range[0] * len(outputs[branches[0]]))
    stop = max(start + 1, math.trunc(load_range[1] * len(outputs[branches[0]])))
    for k, v in outputs.items():
        outputs[k] = v[start:stop]
    return ak.Array(outputs)


# beaver: keep ROOT files open between fetches. A fetch reads a small slice of every file
# (--fetch-step 0.01 reopens each file 100 times per pass), and reopening re-parses the file and
# TTree metadata each time; on JetClass that was over half of the read time. Handles are per
# process (DataLoader workers open their own) and capped below the open-file limit (LRU).
# Each kept tree holds its basket index in memory (~1.5 MB for a JetClass file, 52 branches x 500
# baskets), so BEAVER_MAX_OPEN_FILES can cap the count lower to bound memory.
# BEAVER_KEEP_FILES_OPEN=0 restores weaver's open-per-fetch behaviour. Same rows, same arrays.
# beaver: on kept-open trees, plain numeric branches are decoded by beaver_native's basket reader
# (beaver/data/root.py); BEAVER_ROOT_READER=uproot reads them with uproot as before.
# beaver: their TTree metadata is parsed in Rust too (root.NativeTree, all files of a fetch at
# once); uproot opens a file only when one of its branches or the file itself needs it.
_OPEN_TREES = collections.OrderedDict()  # (path, treename) -> [file, tree, {branches: names}, {branch: Rust spec}]
_OPEN_TREES_PID = None


def _keep_files_open():
    return os.environ.get("BEAVER_KEEP_FILES_OPEN", "1") != "0"


def _max_open_files():
    """BEAVER_MAX_OPEN_FILES if set, else half the open-file limit (raising the soft limit toward
    the hard one, as macOS starts at 256)."""
    cap = os.environ.get("BEAVER_MAX_OPEN_FILES")
    if cap:
        try:
            return max(1, int(cap))
        except ValueError:
            raise ValueError(f"BEAVER_MAX_OPEN_FILES must be an integer, got {cap!r}") from None
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = 8192 if hard == resource.RLIM_INFINITY else min(hard, 8192)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            soft = want
        if soft == resource.RLIM_INFINITY:
            soft = 8192
    except Exception:
        soft = 1024
    return max(8, min(4096, soft // 2))


def _find_treename(f, filepath):
    treenames = set([k.split(";")[0] for k, v in f.items() if getattr(v, "classname", "") == "TTree"])
    if len(treenames) == 1:
        return treenames.pop()
    raise RuntimeError(
        "Need to specify `treename` as more than one trees are found in file %s: %s"
        % (filepath, str(treenames))
    )


def _forget_parent_trees():
    global _OPEN_TREES_PID
    if _OPEN_TREES_PID != os.getpid():  # forked: the parent's handles are not ours to reuse
        _OPEN_TREES.clear()
        _OPEN_TREES_PID = os.getpid()


def _open_tree(filepath, treename):
    import uproot

    _forget_parent_trees()
    key = (filepath, treename)
    entry = _OPEN_TREES.get(key)
    if entry is not None:
        _OPEN_TREES.move_to_end(key)
        return entry
    (tree,) = _root.open_trees([filepath], treename)  # beaver: metadata parsed in Rust
    if tree is not None:
        return _keep_open(key, [tree, tree, {}, tree.specs])
    # no array cache: uproot's default keeps up to 100 MB of already-returned arrays per open file,
    # which weaver never sees (it closes the file) but would grow to ~100 MB x files per worker here
    f = uproot.open(filepath, array_cache=None)
    try:
        tree = f[treename if treename is not None else _find_treename(f, filepath)]
    except Exception:
        f.close()
        raise
    return _keep_open(key, [f, tree, {}, {}])


def _keep_open(key, entry):
    _OPEN_TREES[key] = entry
    while len(_OPEN_TREES) > _max_open_files():
        _OPEN_TREES.popitem(last=False)[1][0].close()
    return entry


def _open_trees(filelist, treename):
    """beaver: the trees of a fetch's files not open yet, their metadata parsed in one parallel
    Rust pass (the rest are opened one by one by _open_tree, as before)."""
    _forget_parent_trees()
    todo = list(dict.fromkeys(f for f in filelist if (f, treename) not in _OPEN_TREES))
    if len(todo) < 2:
        return
    for filepath, tree in zip(todo, _root.open_trees(todo, treename)):
        if tree is not None:
            _keep_open((filepath, treename), [tree, tree, {}, tree.specs])


def _exact_branch_names(entry, branches):
    """The names `filter_name=branches` selects, resolved once per tree: reading them by exact
    name skips uproot's pattern matching on every call. None when that is not equivalent."""
    key = tuple(branches)
    if key not in entry[2]:
        names = entry[1].keys(filter_name=branches)
        flat = all(n.isidentifier() for n in names)
        entry[2][key] = list(names) if flat else None
    return entry[2][key]


def _read_root(filepath, branches, load_range=None, treename=None, branch_magic=None):
    if branch_magic is None and _keep_files_open():
        entry = _open_tree(filepath, treename)
        tree = entry[1]
        if load_range is not None:
            start = math.trunc(load_range[0] * tree.num_entries)
            stop = max(start + 1, math.trunc(load_range[1] * tree.num_entries))
        else:
            start, stop = None, None
        names = _exact_branch_names(entry, branches)
        if names is not None:
            if _root.enabled():  # beaver: baskets decoded in parallel in Rust
                return _root.read(tree, names, start, stop, entry[3])
            return tree.arrays(names, entry_start=start, entry_stop=stop)
        return tree.arrays(filter_name=branches, entry_start=start, entry_stop=stop)
    return _read_root_reopen(filepath, branches, load_range, treename, branch_magic)


def _read_root_many(filelist, branches, load_ranges, treename):
    """beaver: all files of a fetch decoded in one Rust call and returned joined, which skips
    concatenating one array per file. None when that path doesn't apply; the caller then reads the
    files one by one, as weaver does (and logs the errors as weaver does)."""
    trees, specs, ranges, names = [], [], [], None
    try:
        _open_trees(filelist, treename)
        for filepath, load_range in zip(filelist, load_ranges):
            entry = _open_tree(filepath, treename)
            n = _exact_branch_names(entry, branches)
            if n is None or not n or (names is not None and n != names):
                return None
            names = n
            tree = entry[1]
            if load_range is not None:
                start = math.trunc(load_range[0] * tree.num_entries)
                stop = max(start + 1, math.trunc(load_range[1] * tree.num_entries))
            else:
                start, stop = None, None
            trees.append(tree)
            specs.append(entry[3])
            ranges.append((start, stop))
    except Exception:
        return None
    return _root.read_many(trees, names, ranges, specs)


def _read_root_reopen(filepath, branches, load_range=None, treename=None, branch_magic=None):
    import uproot

    with uproot.open(filepath) as f:
        if treename is None:
            treenames = set(
                [k.split(";")[0] for k, v in f.items() if getattr(v, "classname", "") == "TTree"]
            )
            if len(treenames) == 1:
                treename = treenames.pop()
            else:
                raise RuntimeError(
                    "Need to specify `treename` as more than one trees are found in file %s: %s"
                    % (filepath, str(treenames))
                )
        tree = f[treename]
        if load_range is not None:
            start = math.trunc(load_range[0] * tree.num_entries)
            stop = max(start + 1, math.trunc(load_range[1] * tree.num_entries))
        else:
            start, stop = None, None
        if branch_magic is not None:
            branch_dict = {}
            for name in branches:
                decoded_name = name
                for src, tgt in branch_magic.items():
                    if src in decoded_name:
                        decoded_name = decoded_name.replace(src, tgt)
                branch_dict[name] = decoded_name
            outputs = tree.arrays(
                filter_name=list(branch_dict.values()),
                entry_start=start,
                entry_stop=stop,
            )
            for name, decoded_name in branch_dict.items():
                if name != decoded_name:
                    outputs[name] = outputs[decoded_name]
        else:
            outputs = tree.arrays(filter_name=branches, entry_start=start, entry_stop=stop)
    return outputs


def _read_awkd(filepath, branches, load_range=None):
    import awkward0

    with awkward0.load(filepath) as f:
        outputs = {k: f[k] for k in branches}
    if load_range is None:
        load_range = (0, 1)
    start = math.trunc(load_range[0] * len(outputs[branches[0]]))
    stop = max(start + 1, math.trunc(load_range[1] * len(outputs[branches[0]])))
    for k, v in outputs.items():
        outputs[k] = ak.from_awkward0(v[start:stop])
    return ak.Array(outputs)


def _read_parquet(filepath, branches, load_range=None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(filepath)
    meta = pf.metadata
    n_rg = meta.num_row_groups

    if load_range is not None and n_rg > 1:
        total = meta.num_rows
        start_row = math.trunc(load_range[0] * total)
        stop_row = max(start_row + 1, math.trunc(load_range[1] * total))
        # find which row groups overlap [start_row, stop_row)
        rg_indices = []
        row_offset = 0
        for i in range(n_rg):
            rg_rows = meta.row_group(i).num_rows
            rg_end = row_offset + rg_rows
            if rg_end > start_row and row_offset < stop_row:
                rg_indices.append(i)
            row_offset = rg_end
        tbl = pf.read_row_groups(rg_indices, columns=branches)
        outputs = ak.from_arrow(tbl)
        # trim to exact range within the selected row groups
        rg0_start = sum(meta.row_group(i).num_rows for i in range(rg_indices[0]))
        local_start = start_row - rg0_start
        local_stop = local_start + (stop_row - start_row)
        if local_start > 0 or local_stop < len(outputs):
            outputs = outputs[local_start:local_stop]
    else:
        tbl = pf.read(columns=branches)
        outputs = ak.from_arrow(tbl)
        if load_range is not None:
            start = math.trunc(load_range[0] * len(outputs))
            stop = max(start + 1, math.trunc(load_range[1] * len(outputs)))
            outputs = outputs[start:stop]
    return outputs


def _read_files(
    filelist,
    branches,
    load_ranges=None,
    show_progressbar=False,
    file_magic=None,
    **kwargs,
):
    branches = list(branches)
    table = []
    iterable = tqdm.tqdm(filelist) if show_progressbar else filelist

    # check `load_ranges`:
    #  - None: load all entries for all files
    #  - (start, end): the same range for all files
    #  - a list/tuple of (start, end): different range for each file
    if load_ranges is None:
        load_ranges = (None,) * len(filelist)
    else:
        if any(isinstance(x, (list, tuple)) for x in load_ranges):
            assert len(load_ranges) == len(filelist)
        else:
            load_ranges = (load_ranges,) * len(filelist)
    assert all(r is None or (len(r) == 2 and 0 <= r[0] < r[1] <= 1) for r in load_ranges)

    # beaver: a fetch of kept-open ROOT files is decoded in one parallel pass when it can be
    if (
        filelist
        and file_magic is None
        and kwargs.get("branch_magic") is None
        and not show_progressbar
        and _keep_files_open()
        and _root.enabled()
        and all(os.path.splitext(f)[1] == ".root" for f in filelist)
    ):
        joined = _read_root_many(filelist, branches, load_ranges, kwargs.get("treename"))
        if joined is not None:
            if len(joined) == 0:
                raise RuntimeError(
                    f"Zero entries loaded when reading files {filelist} with `load_ranges`={load_ranges}."
                )
            return joined

    for filepath, load_range in zip(iterable, load_ranges):
        if load_range is not None and load_range[0] >= load_range[1]:
            continue
        ext = os.path.splitext(filepath)[1]
        if ext not in (".h5", ".root", ".awkd", ".parquet"):
            raise RuntimeError("File %s of type `%s` is not supported!" % (filepath, ext))
        try:
            if ext == ".h5":
                a = _read_hdf5(filepath, branches, load_range=load_range)
            elif ext == ".root":
                a = _read_root(
                    filepath,
                    branches,
                    load_range=load_range,
                    treename=kwargs.get("treename", None),
                    branch_magic=kwargs.get("branch_magic", None),
                )
            elif ext == ".awkd":
                a = _read_awkd(filepath, branches, load_range=load_range)
            elif ext == ".parquet":
                a = _read_parquet(filepath, branches, load_range=load_range)
        except Exception as e:
            a = None
            _logger.error("When reading file %s:", filepath)
            _logger.error(traceback.format_exc())
        if a is not None and file_magic is not None:
            import re

            for var, value_dict in file_magic.items():
                if var in a.fields:
                    warn_n_times(
                        f"Var `{var}` already defined in the arrays "
                        f"but will be OVERWRITTEN by file_magic {value_dict}."
                    )
                a[var] = 0
                for fn_pattern, value in value_dict.items():
                    if re.search(fn_pattern, filepath):
                        a[var] = value
                        break
        if a is not None:
            table.append(a)
    table = _concat(table)  # ak.Array

    if len(table) == 0:
        raise RuntimeError(
            f"Zero entries loaded when reading files {filelist} with `load_ranges`={load_ranges}."
        )
    return table


def _write_root(file, table, treename="Events", compression=-1, step=1048576):
    import uproot

    if compression == -1:
        compression = uproot.LZ4(4)
    with uproot.recreate(file, compression=compression) as fout:
        tree = fout.mktree(treename, {k: table[k].type for k in table.fields})
        start = 0
        while start < len(table[table.fields[0]]) - 1:
            tree.extend({k: table[k][start : start + step] for k in table.fields})
            start += step
