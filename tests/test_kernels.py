"""Fused pad/stack kernels, run against every available backend (python reference, rust).

The IndexedArray tests are ported from weaver-core test/test_indexed_array_offsets.py
(MIT License, Copyright (c) 2020 Huilin Qu).
"""

import awkward as ak
import numpy as np
import pytest

from beaver.data.kernels import (
    VarParams,
    available_backends,
    finalize_group,
    get_content_and_offsets,
    pad,
    pad_and_stack,
    repeat_pad,
)

BACKENDS = available_backends()


def make_jagged(rows, rng):
    flat = (
        np.concatenate([rng.random(n).astype(np.float32) for n in rows])
        if sum(rows)
        else np.zeros(0, np.float32)
    )
    return ak.unflatten(ak.Array(flat), np.asarray(rows, dtype=np.int64))


def select_from_record(arr, mask):
    """``arr[mask]`` with the IndexedArray wrapping that ``table[mask]['x']`` produces."""
    return ak.Array({"x": arr})[mask]["x"]


def reference(contents, offsets, params, length, wrap):
    """Straightforward per-element loop: the spec every backend must match."""
    nrows = len(offsets) - 1
    out = np.zeros((nrows, len(contents), length), np.float32)
    big = np.finfo(np.float32).max
    for i in range(nrows):
        a, b = offsets[i], offsets[i + 1]
        n = b - a
        for v, (c, p) in enumerate(zip(contents, params)):
            for j in range(length):
                if wrap:
                    if n == 0:
                        out[i, v, j] = 0.0
                        continue
                    x = np.float32(c[a + j % n])
                elif j < n:
                    x = np.float32(c[a + j])
                else:
                    out[i, v, j] = p.pad_value
                    continue
                if p.center is not None:
                    x = np.float32((x - np.float32(p.center)) * np.float32(p.scale))
                    x = min(max(x, np.float32(p.min)), np.float32(p.max))
                if np.isnan(x):
                    x = 0.0
                elif np.isposinf(x):
                    x = big
                elif np.isneginf(x):
                    x = -big
                out[i, v, j] = x
    return out


class TestContentAndOffsets:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.rows = [3, 5, 0, 7, 2, 4, 6, 1]
        self.arr = make_jagged(self.rows, rng)
        self.mask = np.array([True, False, True, True, False, True, False, True])
        self.expected_rows = [r for r, m in zip(self.rows, self.mask) if m]

    def test_plain_list_offset_returns_true_offsets(self):
        content, offsets = get_content_and_offsets(self.arr)
        assert len(offsets) - 1 == len(self.rows)
        assert int(offsets[-1]) == sum(self.rows)
        assert content.shape[0] == sum(self.rows)

    def test_indexed_array_returns_filtered_offsets(self):
        selected = select_from_record(self.arr, self.mask)
        assert isinstance(
            selected.layout, (ak.contents.IndexedArray, ak.contents.IndexedOptionArray)
        )
        content, offsets = get_content_and_offsets(selected)
        np.testing.assert_array_equal(np.diff(offsets), self.expected_rows)
        assert content.shape[0] == sum(self.expected_rows)

    def test_sliced_array_offsets_start_at_zero(self):
        content, offsets = get_content_and_offsets(self.arr[3:6])
        assert offsets[0] == 0 and len(content) == offsets[-1] == sum(self.rows[3:6])

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_pad_after_selection(self, backend):
        selected = select_from_record(self.arr, self.mask)
        out = pad(selected, 8, value=-1.0, backend=backend)
        assert out.shape == (len(self.expected_rows), 8)
        for i, n in enumerate(self.expected_rows):
            np.testing.assert_array_equal(out[i, n:], -1.0)
            np.testing.assert_allclose(out[i, :n], np.asarray(selected[i])[:8])

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_repeat_pad_after_selection(self, backend):
        selected = select_from_record(self.arr, self.mask)
        out = repeat_pad(selected, 8, backend=backend)
        for i, n in enumerate(self.expected_rows):
            row = np.asarray(selected[i])
            expected = np.zeros(8, np.float32) if n == 0 else row[np.arange(8) % n]
            np.testing.assert_allclose(out[i], expected, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
class TestFusedPadAndStack:
    def test_mixed_wrappers_after_selection(self, backend):
        rng = np.random.default_rng(1)
        rows = [4, 0, 6, 3, 9, 2, 5]
        mask = np.array([True, True, False, True, True, False, True])
        expected_rows = [r for r, m in zip(rows, mask) if m]
        selected = ak.Array({"a": make_jagged(rows, rng), "b": make_jagged(rows, rng)})[mask]
        table = {"a": selected["a"], "b": selected["b"], "c": make_jagged(expected_rows, rng)}
        out = finalize_group(
            table, ["a", "b", "c"], [VarParams()] * 3, 10, "constant", backend=backend
        )
        assert out.shape == (len(expected_rows), 3, 10)
        for i, n in enumerate(expected_rows):
            np.testing.assert_array_equal(out[i, :, n:], 0.0)

    def test_different_offsets_same_total_are_not_mixed(self, backend):
        # same row count and total content but different row lengths: must not share offsets
        rng = np.random.default_rng(2)
        table = {"a": make_jagged([1, 3, 2], rng), "b": make_jagged([2, 1, 3], rng)}
        out = finalize_group(table, ["a", "b"], [VarParams()] * 2, 4, "constant", backend=backend)
        for v, name in enumerate(["a", "b"]):
            for i in range(3):
                row = np.asarray(table[name][i])
                np.testing.assert_allclose(out[i, v, : len(row)], row)
                np.testing.assert_array_equal(out[i, v, len(row) :], 0.0)
        # the per-variable fallback must apply the same row permutation to every variable
        order = np.array([2, 0, 1])
        shuffled = finalize_group(
            table, ["a", "b"], [VarParams()] * 2, 4, "constant", backend=backend, row_order=order
        )
        np.testing.assert_array_equal(shuffled, out[order])

    @pytest.mark.parametrize("wrap", [False, True])
    def test_matches_reference_loop(self, backend, wrap):
        rng = np.random.default_rng(3)
        rows = list(rng.integers(0, 40, size=300)) + [0, 0, 130]
        offsets = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
        contents = [rng.normal(0, 3, offsets[-1]).astype(np.float32) for _ in range(4)]
        contents[1][::7] = np.nan
        contents[2][::11] = np.inf
        contents[2][5::13] = -np.inf
        params = [
            VarParams(1.7, 0.7),
            VarParams(None, 1.0, pad_value=-2.0),
            VarParams(None),
            VarParams(0.0, 1.0, 0.0, 1.0, pad_value=3.0),
        ]
        out = pad_and_stack(
            contents, offsets, params, 128, "wrap" if wrap else "constant", backend=backend
        )
        np.testing.assert_allclose(
            out, reference(contents, offsets, params, 128, wrap), rtol=1e-6, atol=1e-6
        )
        assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("wrap", [False, True])
    def test_row_order_equals_permuting_output(self, backend, wrap):
        rng = np.random.default_rng(5)
        rows = rng.integers(0, 30, 200)
        offsets = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
        contents = [rng.normal(size=offsets[-1]).astype(np.float32) for _ in range(3)]
        params = [VarParams(0.5, 2.0), VarParams(), VarParams(pad_value=7.0)]
        mode = "wrap" if wrap else "constant"
        full = pad_and_stack(contents, offsets, params, 32, mode, backend=backend)
        order = np.concatenate([rng.permutation(200), [3, 3, 199]])  # permutation + repeats
        got = pad_and_stack(contents, offsets, params, 32, mode, backend=backend, row_order=order)
        np.testing.assert_array_equal(got, full[order])

    def test_invalid_row_order_rejected(self, backend):
        offsets = np.array([0, 2, 3], np.int64)
        with pytest.raises((ValueError, IndexError)):
            pad_and_stack(
                [np.ones(3, np.float32)],
                offsets,
                [VarParams()],
                4,
                backend=backend,
                row_order=np.array([0, 5]),
            )

    def test_empty_input(self, backend):
        out = pad_and_stack(
            [np.zeros(0, np.float32)], np.zeros(1, np.int64), [VarParams()], 5, backend=backend
        )
        assert out.shape == (0, 1, 5)

    def test_scalar_group(self, backend):
        table = {"pt": ak.Array([1.0, np.nan, 3.0]), "eta": np.array([0.5, 1.0, np.inf])}
        out = finalize_group(
            table, ["pt", "eta"], [VarParams(1.0, 2.0), VarParams()], None, "constant", backend
        )
        np.testing.assert_allclose(out[:, 0], [0.0, 0.0, 4.0])
        assert out.shape == (3, 2) and np.isfinite(out).all()


def test_backends_agree_on_large_input():
    if len(BACKENDS) < 2:
        pytest.skip("rust backend not installed")
    rng = np.random.default_rng(4)
    rows = rng.integers(1, 120, size=20000)
    offsets = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    contents = [rng.normal(size=offsets[-1]).astype(np.float32) for _ in range(17)]
    params = [VarParams(0.2, 4.0)] * 17
    for mode in ("constant", "wrap"):
        a = pad_and_stack(contents, offsets, params, 128, mode, backend="weaver")
        b = pad_and_stack(contents, offsets, params, 128, mode, backend="rust")
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", ["constant", "wrap"])
@pytest.mark.parametrize("keep_inf", [False, True])
def test_backends_agree_bit_for_bit_on_edge_cases(mode, keep_inf):
    """NaN, +-inf, empty rows, pad values, row_order, and offsets covering only part of the
    content (a fetch from the middle of a file, with buffer past the last offset)."""
    if len(BACKENDS) < 2:
        pytest.skip("rust backend not installed")
    rng = np.random.default_rng(5)
    rows = rng.integers(0, 40, size=3000)
    rows[::7] = 0
    offsets = 1000 + np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    contents = []
    for _ in range(4):
        c = rng.normal(size=int(offsets[-1]) + 500).astype(np.float32)
        c[::17], c[3::19], c[5::23] = np.nan, np.inf, -np.inf
        contents.append(c)
    params = [
        VarParams(),
        VarParams(0.3, 2.0, -4.0, 4.0, pad_value=-1.0),
        VarParams(None, 1.0, pad_value=7.0),
        VarParams(-0.1, 0.5),
    ]
    order = rng.permutation(len(rows))[:2000]
    for row_order in (None, order):
        a, b = (
            pad_and_stack(contents, offsets, params, 32, mode, b, row_order, keep_inf)
            for b in ("weaver", "rust")
        )
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif("rust" not in BACKENDS, reason="needs beaver_native")
@pytest.mark.parametrize("mode", ["constant", "wrap"])
def test_recycled_output_buffers_hold_no_stale_values(mode):
    """The Rust kernel reuses freed outputs' memory; every value of a reused buffer is rewritten."""
    import gc

    rng = np.random.default_rng(9)
    kept = []
    for i in range(30):
        n = int(rng.integers(150, 260))  # sizes close enough for buffers to be reused
        counts = rng.integers(0, 20, n)
        if i % 3 == 0:
            counts[:] = 0  # all padding: stale values would show through
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        contents = [rng.normal(0, 4, offsets[-1]).astype(np.float32) for _ in range(3)]
        params = [
            VarParams(center=0.2, scale=1.5, pad_value=float(rng.choice([0.0, -0.0, 2.5]))),
            VarParams(center=None, pad_value=0.0),
            VarParams(center=-1.0, scale=0.7, min=-1, max=1, pad_value=0.0),
        ]
        got = pad_and_stack(contents, offsets, params, 16, mode, "rust")
        want = pad_and_stack(contents, offsets, params, 16, mode, "weaver")
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), i
        if i % 5 == 0:  # a view keeps its buffer out of the pool
            kept.append((got[: n // 2], want[: n // 2].copy()))
        del got
        gc.collect()
    for view, want in kept:  # untouched by the later calls
        assert np.array_equal(view.view(np.uint32), want.view(np.uint32))
