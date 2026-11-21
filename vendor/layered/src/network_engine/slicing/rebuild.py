"""Rebuild metrics: how well a slice and its segments describe the stream (design 2.3).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

All metrics are dimensionless: counts over n, log2 energy ratios, variance ratios in the
stream's own scale, relative coefficient errors. Relation segments are summarised by their
sufficient statistics in z units, so a relation can be rebuilt from its stored block alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .slice import TIE_ULPS

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


def bounds(n: int, changes: list[int]) -> list[tuple[int, int]]:
    """Segments [a, b) of 0..n split at the change items."""
    cuts = [0, *sorted(int(c) for c in changes), n]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def r_count(t: F64, changes: list[int]) -> float:
    """max_i |N_hat(t_i) - i| / n, N_hat linear in time between each segment's first and last item.

    Deviations within the clock's own resolution (one tie quantum, TIE_ULPS ulps of max |t|, in
    items) are not measurable and count as 0.
    """
    tt = np.asarray(t, np.float64)
    n = int(tt.size)
    q = TIE_ULPS * float(np.spacing(np.max(np.abs(tt)))) if n else 0.0
    worst = 0.0
    for a, b in bounds(n, changes):
        i = np.arange(a, b, dtype=np.float64)
        span = float(tt[b - 1] - tt[a])
        if b - a < 2 or not span > 0.0:
            nh = np.full(i.size, 0.5 * (a + b - 1), np.float64)
            res = 0.0
        else:
            nh = a + (tt[a:b] - tt[a]) / span * (b - 1 - a)
            res = q / span * (b - 1 - a)
        dev = float(np.max(np.abs(nh - i)))
        worst = max(worst, dev if dev > res else 0.0)
    return worst / n


def r_scale(details: dict[int, F64], n: int, changes: list[int]) -> float:
    """max_j |log2 E_hat_j - log2 E_j| over stored levels with nonzero energy (see module docstring)."""
    worst = 0.0
    for j, d in sorted(details.items()):
        L2 = 2 << j  # support 2 L = 2**(j + 1) items
        e_all = float(np.mean(d * d)) if d.size else 0.0
        if not e_all > 0.0:
            continue
        num, den = 0.0, 0.0
        for a, b in bounds(n, changes):
            k0, k1 = -(-a // L2), b // L2
            if k1 > k0:
                num += (b - a) * float(np.mean(d[k0:k1] ** 2))
                den += b - a
        if den > 0 and num > 0:
            worst = max(worst, abs(math.log2(num / den) - math.log2(e_all)))
    return worst


def r_value(z: F64, changes: list[int]) -> float:
    """Residual variance of z around its per-segment means (z has unit robust scale)."""
    zz = np.asarray(z, np.float64)
    ss = 0.0
    for a, b in bounds(int(zz.size), changes):
        seg = zz[a:b]
        ss += float(np.sum((seg - np.mean(seg)) ** 2))
    return ss / zz.size


@dataclass(frozen=True)
class RelationSegments:
    """Per-segment sums in z units: columns k, sx, sy, sxx, syy, sxy (raw, uncentred)."""

    starts: I64
    stats: F64
    sx_scale: float
    sy_scale: float


def relation_segments(zx: F64, zy: F64, changes: list[int], scales: tuple[float, float]) -> RelationSegments:
    """Sufficient statistics of y on x for every relation segment."""
    x, y = np.asarray(zx, np.float64), np.asarray(zy, np.float64)
    seg = bounds(int(x.size), changes)
    st = np.zeros((len(seg), 6), np.float64)
    for r, (a, b) in enumerate(seg):
        xa, ya = x[a:b], y[a:b]
        st[r] = (b - a, xa.sum(), ya.sum(), (xa * xa).sum(), (ya * ya).sum(), (xa * ya).sum())
    return RelationSegments(np.array([a for a, _ in seg], np.int64), st, float(scales[0]), float(scales[1]))


def relation_fit(rs: RelationSegments) -> dict[str, F64]:
    """Per segment: intercept and slope (z units), slope in stream units, residual variance (z),
    weight (fraction of zy variance explained), presence score k*log(Syy/RSS) - log k."""
    k, sx, sy, sxx, syy, sxy = (rs.stats[:, c] for c in range(6))
    cxx, cyy, cxy = sxx - sx * sx / k, syy - sy * sy / k, sxy - sx * sy / k
    b = np.where(cxx > 0, cxy / np.where(cxx > 0, cxx, 1.0), 0.0)
    a = (sy - b * sx) / k
    rss = np.maximum(cyy - b * cxy, 0.0)
    w = np.where(cyy > 0, 1.0 - rss / np.where(cyy > 0, cyy, 1.0), 0.0)
    pres = k * np.log(np.where(rss > 0, cyy / np.where(rss > 0, rss, 1.0), np.inf)) - np.log(k)
    return {"a": a, "b": b, "g": b * rs.sy_scale / rs.sx_scale, "resid_var": rss / k, "weight": w, "presence": pres}


def residual_energy(stats_row: F64, a: float, b: float) -> float:
    """Per-item energy of y - a - b x on a segment, from its raw sums."""
    k, sx, sy, sxx, syy, sxy = (float(v) for v in stats_row)
    e = syy - 2 * a * sy - 2 * b * sxy + k * a * a + 2 * a * b * sx + b * b * sxx
    return max(e, 0.0) / k


def energy_drift(rs: RelationSegments) -> float:
    """Residual energy of the first segment's model on the second segment, over its own residual energy."""
    if rs.stats.shape[0] < 2:
        return float("nan")
    f = relation_fit(rs)
    a0, b0 = float(f["a"][0]), float(f["b"][0])
    own = residual_energy(rs.stats[0], a0, b0)
    after = residual_energy(rs.stats[1], a0, b0)
    return after / own if own > 0 else float("inf")


def r_relation(rs: RelationSegments, g_true: list[float]) -> list[float | None]:
    """|g_hat - g_true| / |g_true| per segment (None where g_true is 0)."""
    g = relation_fit(rs)["g"]
    return [abs(float(gh) - gt) / abs(gt) if gt != 0 else None for gh, gt in zip(g.tolist(), g_true, strict=True)]
