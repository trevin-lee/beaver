"""Fractional load-range helpers.

Ported from weaver-core (MIT License, Copyright (c) 2020 Huilin Qu).
"""

from __future__ import annotations

import math

import numpy as np


def split_load_range(
    load_range: tuple[float, float], fetch_step: float
) -> list[tuple[float, float]]:
    """Split ``load_range`` into ``fetch_step``-sized pieces without roundoff-sized chunks."""
    start, end = load_range
    if fetch_step <= 0:
        return [(start, end)]
    tol = 8 * math.ulp(max(abs(start), abs(end), abs(fetch_step), 1.0))
    ranges = []
    while end - start > tol:
        nxt = end if end - start <= fetch_step + tol else start + fetch_step
        ranges.append((start, nxt))
        start = nxt
    return ranges


def draw_load_ranges(
    load_range: tuple[float, float], load_frac: float, shuffle: bool, rng=np.random
) -> list[tuple[float, float]]:
    """The part of ``load_range`` to read in one pass, as 1 or 2 (start, end) ranges.

    Without shuffling it is the first ``load_frac`` of the range. With shuffling the start is
    uniform over the whole range and the slice wraps past the end, so every event is equally likely.
    """
    start, end = load_range
    interval = (end - start) * load_frac
    if not shuffle:
        return [(start, start + interval)]
    if load_frac >= 1:
        return [(start, end)]
    offset = rng.uniform(start, end)
    if offset + interval <= end:
        return [(offset, offset + interval)]
    ranges = [(offset, end), (start, start + (offset + interval - end))]
    tol = 8 * math.ulp(max(abs(start), abs(end), 1.0))
    return [(a, b) for a, b in ranges if b - a > tol]


def to_entries(frac_range: tuple[float, float], num_entries: int) -> tuple[int, int]:
    """Convert a fractional range to integer entry bounds."""
    a, b = frac_range
    return int(round(a * num_entries)), int(round(b * num_entries))
