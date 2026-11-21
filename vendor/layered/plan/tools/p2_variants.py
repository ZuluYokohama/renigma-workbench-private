"""P2 candidate detector variants (tuning only; never imported by src/ or tests/). SYNTHETIC data only.

Each variant has the engine signature regime_changes(x, t_mid, g, m=5, delta_min=0.0, z=6.0) and the
engine output keys. V0 reproduces the locked engine detector exactly. Order of PREFERENCE is the
pre-registered selection order (simplest first, then the more conservative z). No recursion; bounded loops.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

Detector = Callable[..., dict[str, Any]]
PREFERENCE = ("V1", "V2_z6", "V2_z5", "V2_z4", "V3_z6", "V3_z5", "V3_z4", "V4_z6", "V4_z5", "V4_z4")


def kappa(g: int, m: int, step_model: bool) -> float:
    """Analytic sd of the statistic in units of the per-point noise sd (independent noise)."""
    sxx = m * (m * m - 1) / 12.0
    d = g + m
    return float(np.sqrt(2.0 / m + d * d / (2.0 * sxx if step_model else sxx)))


def noise(x: Any, lag: int) -> float:
    """1.4826 * median |second difference at the given lag| / sqrt(6)."""
    if len(x) <= 2 * lag:
        return 0.0
    d2 = x[2 * lag:] - 2 * x[lag:-lag] + x[:-2 * lag]
    return float(1.4826 * np.median(np.abs(d2)) / np.sqrt(6))


def stat_linear(x: Any, g: int, m: int) -> Any:
    n = len(x)
    c = np.full(n, np.nan)
    for k in range(m, n - g - m + 1):
        idx = np.arange(k - m, k)
        p = np.polyfit(idx, x[k - m:k], 1)
        c[k] = x[k + g:k + g + m].mean() - np.polyval(p, k + g + (m - 1) / 2)
    return c


def stat_step(x: Any, g: int, m: int) -> Any:
    """Least-squares step size: x_i = a + b i + delta [i in after], fitted on before and after segments."""
    n = len(x)
    c = np.full(n, np.nan)
    for k in range(m, n - g - m + 1):
        i = np.r_[np.arange(k - m, k), np.arange(k + g, k + g + m)].astype(float)
        a = np.column_stack([np.ones(2 * m), i - k, np.r_[np.zeros(m), np.ones(m)]])
        y = np.r_[x[k - m:k], x[k + g:k + g + m]]
        c[k] = np.linalg.lstsq(a, y, rcond=None)[0][2]
    return c


def clusters(c: Any, thr: float, g: int, m: int) -> list[list[int]]:
    hit = np.nonzero(np.abs(np.nan_to_num(c)) >= thr)[0]
    out: list[list[int]] = []
    cur: list[int] = []
    for k in hit:
        if cur and k - cur[-1] > g + m:
            out.append(cur)
            cur = []
        cur.append(int(k))
    if cur:
        out.append(cur)
    return out


def place(c: Any, cl: list[int], first_run: bool) -> int:
    """argmax |c| over the cluster, or over its first same-sign run (the true response precedes the overshoot)."""
    run = cl
    if first_run:
        s0 = np.sign(c[cl[0]])
        stop = next((j for j, k in enumerate(cl) if np.sign(c[k]) != s0), len(cl))
        run = cl[:stop]
    return run[int(np.argmax(np.abs(c[run])))]


def build(stat: str, lag_g: bool, scaled: bool, first_run: bool, z_fixed: float | None) -> Detector:
    def det(x: Any, t_mid: Any, g: int, m: int = 5, delta_min: float = 0.0, z: float = 6.0) -> dict[str, Any]:
        xa = np.asarray(x, float)
        zz = z if z_fixed is None else z_fixed
        s = noise(xa, g if lag_g else 1)
        thr = max(delta_min, zz * s * (kappa(g, m, stat == "step") if scaled else 1.0))
        c = stat_step(xa, g, m) if stat == "step" else stat_linear(xa, g, m)
        out = []
        for cl in clusters(c, thr, g, m):
            k = place(c, cl, first_run)
            out.append({"index": int(k), "t_rel": float((t_mid[k - 1] + t_mid[k + g]) / 2), "size": float(c[k])})
        return {"noise": float(s), "threshold": float(thr), "statistic": c.tolist(), "changes": out}
    return det


def make(name: str) -> Detector:
    if name == "V0":
        return build("linear", False, False, False, None)
    if name == "V1":
        return build("linear", False, False, True, None)
    fam, _, zs = name.partition("_z")
    if fam not in ("V2", "V3", "V4") or zs not in ("6", "5", "4"):
        raise SystemExit(f"unknown variant {name}")
    stat = "step" if fam == "V4" else "linear"
    return build(stat, fam in ("V3", "V4"), True, True, float(zs))
