"""Window-free slice of one stream: own-unit gaps, standardized values, dyadic details.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Every quantity is in the stream's own units: gaps in units of the stream's median positive
gap u, values in units of its robust scale s = 1.4826 * MAD around the median. Positions
are item indices. Nothing here takes or returns a time unit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
BOOL = npt.NDArray[np.bool_]

TIE_ULPS = 4.0
MAD_TO_SD = 1.4826
FLOOR_Z = 64.0 * float(np.finfo(np.float64).eps)
DETECTOR_LEVELS = (1, 2)


@dataclass(frozen=True)
class GapSlice:
    """Gap part. Items closer than the tie quantum share one cell (count kept)."""

    n_items: int
    cell_start: I64
    counts: I64
    g: F64
    lg: F64
    u: float
    quantum: float
    floor: float
    tie: BOOL


@dataclass(frozen=True)
class ValueSlice:
    """Value part: z = (x - c) / s; constant channels are flagged and give z = 0."""

    z: F64
    center: float
    scale: float
    constant: bool


def gap_slice(t: F64) -> GapSlice:
    """Own-unit gaps of a non-decreasing clock array (at least two distinct values)."""
    tt = np.asarray(t, np.float64)
    n = int(tt.size)
    if n < 2 or not np.all(np.isfinite(tt)):
        raise ValueError("gap slice needs at least two finite clock values")
    d = np.diff(tt)
    if np.any(d < 0):
        raise ValueError("clock values must be non-decreasing")
    q = TIE_ULPS * float(np.spacing(np.max(np.abs(tt))))
    tie = np.concatenate([np.zeros(1, np.bool_), d <= q])
    start = np.flatnonzero(~tie).astype(np.int64)
    if start.size < 2:
        raise ValueError("gap slice needs at least two distinct clock values")
    counts = np.diff(np.append(start, np.int64(n))).astype(np.int64)
    dc = np.diff(tt[start])
    u = float(np.median(dc))
    g = dc / u
    return GapSlice(n, start, counts, g, np.log(g), u, q, (q / u) ** 2, tie)


def value_slice(x: F64) -> ValueSlice:
    """Robust standardization; requires finite values (absent items are split off upstream)."""
    v = np.asarray(x, np.float64)
    if v.size < 2 or not np.all(np.isfinite(v)):
        raise ValueError("value slice needs at least two finite values")
    c = float(np.median(v))
    s = MAD_TO_SD * float(np.median(np.abs(v - c)))
    if not s > 0.0:
        return ValueSlice(np.zeros(v.size, np.float64), c, 0.0, True)
    return ValueSlice((v - c) / s, c, s, False)


def stored_levels(n: int, m0: int) -> list[int]:
    """Dyadic levels j = 1..J kept in a slice, J = floor(log2(n / m0)) (at least level 1)."""
    top = int(math.floor(math.log2(max(n, 2) / max(m0, 1))))
    return list(range(1, max(top, 1) + 1))


def haar_details(z: F64, j: int) -> F64:
    """Non-overlapping Haar details at level j (block length L = 2**j) on the grid from item 0:
    d_k = mean(z[2kL + L : 2kL + 2L]) - mean(z[2kL : 2kL + L])."""
    L = 1 << j
    k = z.size // (2 * L)
    if k == 0:
        return np.zeros(0, np.float64)
    m = np.asarray(z[: k * 2 * L], np.float64).reshape(k, 2, L).mean(axis=2)
    return np.asarray(m[:, 1] - m[:, 0], np.float64)


def item_of_gap(gs: GapSlice, positions: list[int]) -> list[int]:
    """Gap-sequence change positions (first gap of the new segment) as stream item indices."""
    return [int(gs.cell_start[p]) for p in positions]
