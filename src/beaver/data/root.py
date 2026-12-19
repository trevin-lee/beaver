"""Read ROOT TTree branches with beaver_native's parallel basket decoder.

``open_trees`` parses each file's TTree and branch metadata in Rust (``NativeTree``); uproot opens
a file only when something needs it: a branch type the decoder doesn't handle, a name pattern,
or a file the parser declines (other class versions, subdirectories, embedded baskets...).
For each branch it can, beaver passes the basket locations to ``beaver_native.read_root``, which
reads, decompresses, byte-swaps and slices the baskets in parallel without the GIL, and builds the
same awkward array ``tree.arrays`` returns.

The decoder handles plain numeric branches: flat (``float``, ``int``, ``bool``...), counted C arrays
(``float[n]``) and ``std::vector`` of a number, compressed with ZLIB, LZ4 or ZSTD, in a local file.
uproot reads everything else as before: other branch types, embedded baskets, XZ, remote files.
If the decoder rejects a file, that file goes back to uproot for good.

``BEAVER_ROOT_READER=auto|rust|uproot`` (default ``auto``: Rust when beaver-hep-native provides it
and ``BEAVER_BACKEND`` is not ``weaver``).
"""

from __future__ import annotations

import os

import awkward as ak
import numpy as np

try:  # optional native extension
    import beaver_native as _native
except ImportError:  # pragma: no cover - exercised when the extension is absent
    _native = None

_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_FAILED = "__beaver_rust_failed__"
_PATTERN_CHARS = frozenset("*?[")


def available() -> bool:
    return _native is not None and hasattr(_native, "read_root")


def enabled() -> bool:
    mode = os.environ.get("BEAVER_ROOT_READER", "auto").lower()
    if mode == "uproot":
        return False
    if mode == "rust":
        if not available():
            raise ImportError(
                "BEAVER_ROOT_READER=rust needs beaver-hep-native with read_root "
                "(pip install -U beaver-hep-native)"
            )
        return True
    if mode != "auto":
        raise ValueError(f"BEAVER_ROOT_READER must be auto, rust or uproot, got {mode!r}")
    return available() and os.environ.get("BEAVER_BACKEND", "auto").lower() != "weaver"


def _plain(dt) -> bool:
    """A big-endian (or 1-byte) number that uproot only byte-swaps into its native dtype."""
    import uproot

    if type(dt) is not uproot.AsDtype:
        return False
    f, t = dt.from_dtype, dt.to_dtype
    return (
        f.subdtype is None and f.kind in "biuf" and f.itemsize in _UINT and t == f.newbyteorder("=")
    )


def branch_spec(branch):
    """What ``read_root`` needs to decode ``branch``, or None if uproot should read it."""
    import uproot

    interp = branch.interpretation
    if type(interp) is uproot.AsJagged and _plain(interp.content):
        jagged, header, dt = True, int(interp.header_bytes), interp.content
    elif _plain(interp):
        jagged, header, dt = False, 0, interp
    else:
        return None
    if branch.embedded_baskets:
        return None
    n = branch.num_baskets
    entries = np.asarray(branch.entry_offsets, dtype=np.int64)
    if len(entries) != n + 1:
        return None
    return (
        np.ascontiguousarray(branch.member("fBasketSeek")[:n], dtype=np.int64),
        np.ascontiguousarray(branch.member("fBasketBytes")[:n], dtype=np.int64),
        entries,
        dt.from_dtype.itemsize,
        jagged,
        header,
        dt.to_dtype,
    )


def _path(tree):
    return tree.file_path if isinstance(tree, NativeTree) else tree.file.file_path


class NativeTree:
    """A TTree whose metadata beaver_native read. Covers what reading needs (``num_entries``,
    ``keys`` by exact names, a spec per branch); anything else opens the file with uproot once,
    with no array cache, and goes to its tree."""

    def __init__(self, path, name, num_entries, branches):
        self.file_path = path
        self.name = name
        self.num_entries = num_entries
        self._names = [b for b, _ in branches]
        self.specs = {
            b: None if s is None else (*s[:6], np.dtype(s[6])) for b, s in branches
        }  # branch_spec's tuples, for read() / read_many()
        self._file = self._tree = None

    def uproot(self):
        if self._tree is None:
            import uproot

            f = uproot.open(self.file_path, array_cache=None)
            try:
                self._tree = f[self.name]
            except Exception:
                f.close()
                raise
            self._file = f
        return self._tree

    def keys(self, filter_name=None):
        names = [filter_name] if isinstance(filter_name, str) else filter_name
        if names is None:
            return list(self._names)
        if all(
            isinstance(n, str) and not n.startswith("/") and not _PATTERN_CHARS & set(n)
            for n in names
        ):
            wanted = set(names)  # uproot's glob match on a name without wildcards: equality
            return [n for n in self._names if n in wanted]
        return self.uproot().keys(filter_name=filter_name)

    def arrays(self, *args, **kwargs):
        return self.uproot().arrays(*args, **kwargs)

    def __getitem__(self, name):
        return self.uproot()[name]

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = self._tree = None


def open_trees(paths, treename=None):
    """A ``NativeTree`` per path, or None where the file should be opened with uproot (not local,
    or not something the Rust parser reads); the metadata of all files parsed in parallel."""
    out = [None] * len(paths)
    if not (enabled() and hasattr(_native, "root_tree_meta")):
        return out
    local = [i for i, p in enumerate(paths) if os.path.isfile(p)]
    if not local:
        return out
    metas = _native.root_tree_meta([paths[i] for i in local], treename)
    for i, (meta, _why) in zip(local, metas, strict=True):
        if meta is not None:
            out[i] = NativeTree(paths[i], *meta)
    return out


def _entry_range(num_entries, start, stop):
    """uproot's handling of entry_start / entry_stop: None, negative and out-of-range values."""
    start = 0 if start is None else int(start)
    stop = num_entries if stop is None else int(stop)
    if start < 0:
        start += num_entries
    if stop < 0:
        stop += num_entries
    start = min(max(start, 0), num_entries)
    stop = min(max(stop, start), num_entries)
    return start, stop


def _record(names, cols, specs, length):
    contents = []
    for name, (values, offsets) in zip(names, cols, strict=True):
        content = ak.contents.NumpyArray(values.view(specs[name][6]))
        if offsets is not None:
            content = ak.contents.ListOffsetArray(ak.index.Index64(offsets), content)
        contents.append(content)
    return ak.contents.RecordArray(contents, list(names), length=length)


def read_many(trees, names, ranges, specs_list):
    """``ak.concatenate([tree.arrays(names, entry_start=a, entry_stop=b) ...])`` over several
    open trees, all baskets of all files decoded in one parallel pass.

    Returns None, having read nothing, unless every branch of every file can be decoded in Rust
    and has the same type in every file; the caller then reads the files one by one.
    """
    jobs, kinds = [], None
    for tree, rng, specs in zip(trees, ranges, specs_list, strict=True):
        start, stop = (None, None) if rng is None else rng
        path = _path(tree)
        if specs.get(_FAILED) or not os.path.isfile(path):
            return None
        for name in names:
            if name not in specs:
                specs[name] = branch_spec(tree[name])
        mine = [specs[n] for n in names]
        if any(s is None for s in mine):
            return None
        k = [(s[3], s[4], s[6]) for s in mine]
        if kinds is None:
            kinds = k
        elif k != kinds:
            return None
        start, stop = _entry_range(tree.num_entries, start, stop)
        jobs.append((path, [s[:6] for s in mine], start, stop))
    try:
        cols = _native.read_root_many(jobs)
    except ValueError:
        return None  # reading the files one by one finds the bad one and leaves it to uproot
    length = sum(stop - start for _, _, start, stop in jobs)
    return ak.Array(_record(names, cols, specs_list[0], length))


def read(tree, names, entry_start, entry_stop, specs):
    """``tree.arrays(names, entry_start=..., entry_stop=...)``, decoding what it can in Rust.

    ``specs`` caches each branch's spec (or None) for this open tree, and whether the decoder
    gave up on the file.
    """
    path = _path(tree)
    if specs.get(_FAILED) or not os.path.isfile(path):
        return tree.arrays(names, entry_start=entry_start, entry_stop=entry_stop)
    for name in names:
        if name not in specs:
            specs[name] = branch_spec(tree[name])
    native = [n for n in names if specs[n] is not None]
    if not native:
        return tree.arrays(names, entry_start=entry_start, entry_stop=entry_stop)
    start, stop = _entry_range(tree.num_entries, entry_start, entry_stop)
    try:
        cols = _native.read_root(path, [specs[n][:6] for n in native], start, stop)
    except ValueError:
        specs[_FAILED] = True  # uproot will raise if the file is really broken
        return tree.arrays(names, entry_start=entry_start, entry_stop=entry_stop)

    contents = dict(zip(native, _record(native, cols, specs, stop - start).contents, strict=True))
    rest = [n for n in names if specs[n] is None]
    if rest:
        other = tree.arrays(rest, entry_start=start, entry_stop=stop)
        for name in rest:
            contents[name] = other[name].layout
    record = ak.contents.RecordArray([contents[n] for n in names], list(names), length=stop - start)
    return ak.Array(record)
