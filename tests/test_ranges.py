"""Load-range helpers. Ported from weaver-core test/test_dataset_ranges.py (MIT, (c) 2020 Huilin Qu)."""

import math

import numpy as np
import pytest

from beaver.data.ranges import draw_load_ranges, split_load_range, to_entries


@pytest.mark.parametrize(
    "load_range,fetch_step",
    [
        ((0.7345173024982788, 0.7442323024982789), 0.009715),
        ((0.09771905011393996, 0.10568705011393996), 0.007968),
        ((0.14914521904107697, 0.15158921904107697), 0.002444),
    ],
)
def test_restart_offsets_do_not_create_empty_chunks(load_range, fetch_step):
    assert split_load_range(load_range, fetch_step) == [load_range]


def test_preserves_real_final_partial_chunk():
    load_range = (0.44973246208507933, 0.4622994620850793)
    ranges = split_load_range(load_range, 0.01)
    assert len(ranges) == 2
    assert ranges[0][0] == load_range[0] and ranges[-1][1] == load_range[1]
    assert all(a < b for a, b in ranges)
    assert math.isclose(ranges[0][1] - ranges[0][0], 0.01)


def test_non_positive_step_loads_the_full_range():
    assert split_load_range((0.2, 0.7), 0) == [(0.2, 0.7)]
    assert split_load_range((0.2, 0.7), -1) == [(0.2, 0.7)]


def test_without_shuffle_takes_the_start_of_the_range():
    assert draw_load_ranges((0.25, 0.75), 0.5, shuffle=False) == [(0.25, 0.5)]


def test_full_fraction_is_one_range():
    assert draw_load_ranges((0, 1), 1, shuffle=True) == [(0, 1)]


def test_slices_stay_inside_the_range_and_keep_their_length():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        ranges = draw_load_ranges((0.2, 0.8), 0.1, shuffle=True, rng=rng)
        assert len(ranges) in (1, 2)
        assert all(0.2 <= a < b <= 0.8 for a, b in ranges)
        assert math.isclose(sum(b - a for a, b in ranges), 0.06, abs_tol=1e-12)
        if len(ranges) == 2:
            assert (ranges[0][1], ranges[1][0]) == (0.8, 0.2)


def test_every_event_is_equally_likely():
    rng = np.random.default_rng(2)
    n, hits = 1000, np.zeros(1000)
    for _ in range(20000):
        for a, b in draw_load_ranges((0, 1), 0.1, shuffle=True, rng=rng):
            hits[math.trunc(a * n) : math.trunc(b * n)] += 1
    assert np.all(np.abs(hits / 20000 - 0.1) < 0.01)


def test_split_chunks_tile_the_file_exactly():
    n = 500_000
    bounds = [to_entries(r, n) for r in split_load_range((0.0, 1.0), 0.01)]
    assert bounds[0][0] == 0 and bounds[-1][1] == n
    assert all(b0[1] == b1[0] for b0, b1 in zip(bounds, bounds[1:]))


@pytest.mark.parametrize("d", [1, 2, 3, 5, 7, 12])
def test_split_plan_matches_weavers_elementwise_loop(d):
    from beaver.utils.dataset import _n_div_d_sep

    for n in range(1, 60):
        weaver = np.array(
            [[np.clip(n * di / d - ni, 0, 1) for ni in range(n)] for di in range(d + 1)]
        )
        ours = _n_div_d_sep(n, d)
        assert ours.dtype == weaver.dtype and ours.shape == weaver.shape
        assert np.array_equal(ours, weaver), (n, d)
