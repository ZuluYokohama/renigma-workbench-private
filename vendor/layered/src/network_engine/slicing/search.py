"""Penalised optimal partitioning on a slice (Killick, Fearnhead and Eckley 2012).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Every position is an item index; nothing here has a time unit. A cost is a callable
cost(starts, end) giving the cost of each segment [start, end) for an int64 array of
starts. Costs are constrained Gaussian log-likelihoods (variance floored), so they are
superadditive up to a declared slack; pruning uses that slack and is deferred by the
minimum segment length, which keeps the search exact.
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

NEVER = np.iinfo(np.int64).max


class SegmentCost(Protocol):
    """Cost of segments [a, b) of one slice part."""

    n: int
    slack: float

    def __call__(self, a: I64, b: int) -> F64: ...


def _cumsum0(v: F64) -> F64:
    out = np.zeros(v.size + 1, np.float64)
    np.cumsum(v, out=out[1:])
    return out


def _floored_nll(k: F64, var: F64, floor: float) -> F64:
    """k * (log s2 + var / s2) with s2 = max(var, floor): exact minimum over s2 >= floor."""
    v = np.maximum(var, 0.0)
    s2 = np.maximum(v, floor)
    return np.asarray(k * (np.log(s2) + v / s2), np.float64)


class GaussCost:
    """Mean-and-variance Gaussian cost on a sequence (log own-unit gaps)."""

    def __init__(self, v: F64, floor: float) -> None:
        w = np.asarray(v, np.float64)
        c = w - float(np.mean(w)) if w.size else w
        self.n = int(w.size)
        self.floor = float(floor)
        self.slack = 0.0
        self._s1 = _cumsum0(c)
        self._s2 = _cumsum0(c * c)

    def __call__(self, a: I64, b: int) -> F64:
        k = (b - a).astype(np.float64)
        m = (self._s1[b] - self._s1[a]) / k
        var = (self._s2[b] - self._s2[a]) / k - m * m
        return _floored_nll(k, var, self.floor)


class ScaleCost:
    """Per-level variance cost on overlapping Haar details.

    Each detail is attributed to the segment holding its last item, so the cost is a sum
    over items and exactly additive (no pruning slack). Level L contributes
    (k_L / (2 L)) * (log s2_L + var_L / s2_L), k_L = details ending in the segment;
    1 / (2 L) counts them as the non-overlapping details they average.
    """

    def __init__(self, z: F64, levels: list[int], floor: float) -> None:
        x = np.asarray(z, np.float64)
        self.n = int(x.size)
        self.floor = float(floor)
        self.slack = 0.0
        self.levels = [int(v) for v in levels]
        s = _cumsum0(x)
        self._e: list[F64] = []
        self._c: list[F64] = []
        for L in self.levels:
            d = np.zeros(self.n, np.float64)
            ok = np.zeros(self.n, np.float64)
            i = np.arange(2 * L - 1, self.n)
            d[i] = (s[i + 1] - 2.0 * s[i + 1 - L] + s[i + 1 - 2 * L]) / L
            ok[i] = 1.0
            self._e.append(_cumsum0(d * d))
            self._c.append(_cumsum0(ok))

    def __call__(self, a: I64, b: int) -> F64:
        out = np.zeros(a.size, np.float64)
        for L, e, c in zip(self.levels, self._e, self._c, strict=True):
            k = c[b] - c[a]
            kk = np.where(k > 0, k, 1.0)
            var = (e[b] - e[a]) / kk
            out += np.where(k > 0, _floored_nll(kk, var, self.floor) / (2 * L), 0.0)
        return out


class RelationCost:
    """Regression of zy on zx with intercept; cost k * (log s2 + rss / (k s2))."""

    def __init__(self, zx: F64, zy: F64, floor: float) -> None:
        x = np.asarray(zx, np.float64)
        y = np.asarray(zy, np.float64)
        self.n = int(x.size)
        self.floor = float(floor)
        self.slack = 0.0
        self._sx, self._sy = _cumsum0(x), _cumsum0(y)
        self._sxx, self._syy, self._sxy = _cumsum0(x * x), _cumsum0(y * y), _cumsum0(x * y)

    def stats(self, a: I64, b: int) -> tuple[F64, F64, F64, F64]:
        """(k, Sxx_c, Syy_c, Sxy_c): centred sums over [a, b)."""
        k = (b - a).astype(np.float64)
        sx, sy = self._sx[b] - self._sx[a], self._sy[b] - self._sy[a]
        sxx = self._sxx[b] - self._sxx[a] - sx * sx / k
        syy = self._syy[b] - self._syy[a] - sy * sy / k
        sxy = self._sxy[b] - self._sxy[a] - sx * sy / k
        return k, sxx, syy, sxy

    def __call__(self, a: I64, b: int) -> F64:
        k, sxx, syy, sxy = self.stats(a, b)
        rss = syy - np.where(sxx > 0, sxy * sxy / np.where(sxx > 0, sxx, 1.0), 0.0)
        return _floored_nll(k, rss / k, self.floor)


def min_segment(n: int, p: int) -> int:
    """m0 = max(2p + 2, ceil(log2 n)) items."""
    return max(2 * p + 2, math.ceil(math.log2(max(n, 2))))


def penalty(multiplier: float, p: int, n: int) -> float:
    """beta = multiplier * p * log(n): a count-based (BIC-type) penalty."""
    return float(multiplier) * p * math.log(max(n, 2))


def grid_step(n: int) -> int:
    """Dyadic pre-aggregation step: 1 (every item is a candidate) up to EXACT_POSITIONS items,
    else the smallest power of two keeping at most EXACT_POSITIONS candidate positions."""
    if n <= EXACT_POSITIONS:
        return 1
    return 1 << math.ceil(math.log2(n / EXACT_POSITIONS))


EXACT_POSITIONS = 2048


def positions(n: int, stride: int) -> I64:
    """Candidate change positions 0, stride, 2 stride, ..., n (n always included); stride is an item count."""
    p = np.arange(0, n, max(1, stride), dtype=np.int64)
    return np.append(p, np.int64(n))


def optimal_partition(cost: SegmentCost, beta: float, m0: int, pos: I64 | None = None) -> list[int]:
    """Exact minimiser of sum(cost) + beta * changes over segments of >= m0 items whose
    ends lie on `pos` (default: every item). Pruning (K = slack) is deferred by m0 items.

    Returns the change positions (first item of each new segment), ascending.
    """
    p = positions(cost.n, 1) if pos is None else np.asarray(pos, np.int64)
    if cost.n < 2 * m0:
        return []
    f = np.full(p.size, np.inf)
    f[0] = -beta
    last = np.zeros(p.size, np.int64)
    cand = np.zeros(1, np.int64)
    kill = np.full(1, NEVER, np.int64)
    nxt = 1
    for t in range(1, p.size):
        if p[t] < m0:
            continue
        nxt, cand, kill = _admit(p, int(p[t]) - m0, (nxt, cand, kill), m0)
        live = kill > p[t]
        cand, kill = cand[live], kill[live]
        v = f[cand] + cost(p[cand], int(p[t]))
        j = int(np.argmin(v))
        f[t] = v[j] + beta
        last[t] = cand[j]
        kill = np.where((kill == NEVER) & (v - cost.slack > f[t]), np.int64(p[t] + m0), kill)
    return [int(p[i]) for i in _backtrack(last, p.size - 1)]


def _admit(p: I64, upto: int, st: tuple[int, I64, I64], m0: int) -> tuple[int, I64, I64]:
    """Add positions p[nxt..] <= upto that can end a legal prefix (p >= m0) as candidates."""
    nxt, cand, kill = st
    hi = int(np.searchsorted(p, upto, side="right"))
    if hi > nxt:
        new = np.arange(nxt, hi, dtype=np.int64)
        new = new[p[new] >= m0]
        cand = np.concatenate([cand, new])
        kill = np.concatenate([kill, np.full(new.size, NEVER, np.int64)])
        nxt = hi
    return nxt, cand, kill


def _backtrack(last: I64, end: int) -> list[int]:
    out: list[int] = []
    t = end
    for _ in range(end + 1):
        if t <= 0:
            break
        t = int(last[t])
        if t > 0:
            out.append(t)
    return sorted(out)


def search(cost: SegmentCost, beta: float, m0: int) -> list[int]:
    """Changes of one slice part: exact on every item up to EXACT_POSITIONS items; else exact on the
    dyadic grid, then exact again on the grid plus every item within NEAR_STEPS grid steps of each
    grid change (so a change between grid points is placed at its item, never split in two)."""
    step = grid_step(cost.n)
    grid = positions(cost.n, step)
    ch = optimal_partition(cost, beta, m0, grid)
    if step == 1 or not ch:
        return ch
    r = NEAR_STEPS * step
    near = [np.arange(max(c - r, 0), min(c + r, cost.n) + 1, dtype=np.int64) for c in ch]
    return optimal_partition(cost, beta, m0, np.unique(np.concatenate([grid, *near])))


NEAR_STEPS = 2
