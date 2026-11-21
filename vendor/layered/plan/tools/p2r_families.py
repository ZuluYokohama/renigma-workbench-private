"""P2R synthetic test families (SYNTHETIC data only; generator ranges as observed in the P2 suite).

Each family returns plain arrays plus the truth the P2R criteria judge against.
The two base generators reproduce tests/core/run_preregistered.py pair_stream and
scaling_events (seed replaced; event times kept as float instead of 1e-9 ticks).
Generator constants (0.01 sampling, 100 s / 150 s change times, rates) are the
suite's observed ranges; the detector never sees them. No recursion; bounded loops.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
Family = dict[str, Any]


def pair_arrays(gfun: Callable[[F64], F64], seed: int, walk_after: float | None,
                horizon: float) -> tuple[F64, F64, F64]:
    rng = np.random.default_rng(seed)
    t = np.r_[0.0, np.cumsum(0.01 * rng.uniform(0.9, 1.1, int(horizon / 0.01) + 50))]
    t = t[t <= horizon]
    x = rng.normal(size=len(t))
    if walk_after is not None:
        k = t >= walk_after
        x[k] = 0.1 * np.cumsum(rng.normal(size=int(k.sum())))
    y = gfun(t) * x + 0.1 * rng.normal(size=len(t))
    return t, x, y


def scaling_times(seed: int, regime: bool) -> F64:
    rng = np.random.default_rng(seed)
    p = np.cumsum(rng.exponential(1 / 20, 20 * 300 + 500))
    p = p[p < (150 if regime else 300)]
    if regime:
        grid = np.arange(0, 150, 0.037)
        q = 150 + grid + rng.normal(0, 0.001, len(grid))
        p = np.sort(np.r_[p, q[q < 300]])
    return np.asarray(p, np.float64)


def _first(t: F64, t0: float) -> int:
    return int(np.searchsorted(t, t0, side="left"))


def _pair_family(name: str, gfun: Callable[[F64], F64], seed: int, walk_after: float | None, horizon: float,
                 t0: float | None, expect: dict[str, int], g_true: list[float]) -> Family:
    t, x, y = pair_arrays(gfun, seed, walk_after, horizon)
    i0 = _first(t, t0) if t0 is not None else None
    return {"family": name, "t": t, "x": x, "y": y, "expect": expect, "i_true": i0, "g_true": g_true}


def family(name: str, seed: int) -> Family:
    """The ten P2R families. 'expect' = exact change count per slice part that is run."""
    if name == "C30w_relation_abrupt":
        return _pair_family(name, lambda t: np.where(t < 100, 1.5, 0.0), seed, None, 200.0, 100.0,
                            {"gaps": 0, "scale": 0, "relation": 1}, [1.5, 0.0])
    if name == "C32w_gap_regularity":
        p = scaling_times(seed, True)
        return {"family": name, "t": p, "x": None, "y": None, "expect": {"gaps": 1},
                "i_true": _first(p, 150.0), "g_true": []}
    if name == "C36w_agree":
        return _pair_family(name, lambda t: np.where(t < 150, 1.0, 2.0), seed, 150.0, 300.0, 150.0,
                            {"gaps": 0, "scale": 1, "relation": 1}, [1.0, 2.0])
    if name == "C36w_relation_only":
        return _pair_family(name, lambda t: np.where(t < 150, 1.0, 2.0), seed, None, 300.0, 150.0,
                            {"gaps": 0, "scale": 0, "relation": 1}, [1.0, 2.0])
    if name == "C36w_scale_only":
        return _pair_family(name, np.ones_like, seed, 150.0, 300.0, 150.0,
                            {"gaps": 0, "scale": 1, "relation": 0}, [1.0])
    if name == "N1_stationary_poisson":
        p = scaling_times(seed, False)
        return {"family": name, "t": p, "x": None, "y": None, "expect": {"gaps": 0}, "i_true": None, "g_true": []}
    if name == "N2_white_noise":
        rng = np.random.default_rng(seed)
        t = np.arange(30000, dtype=np.float64) * 0.01
        return {"family": name, "t": t, "x": rng.normal(size=len(t)), "y": None,
                "expect": {"gaps": 0, "scale": 0}, "i_true": None, "g_true": [], "value_ratio_true": 1.0}
    if name == "N3_random_walk":
        f = _pair_family(name, np.ones_like, seed, 0.0, 300.0, None, {"gaps": 0, "scale": 0}, [])
        f["y"] = None
        return f
    if name == "N4_constant_relation":
        return _pair_family(name, lambda t: np.full_like(t, 1.5), seed, None, 200.0, None,
                            {"gaps": 0, "scale": 0, "relation": 0}, [1.5])
    if name == "N5_irregular_sampling_white":
        rng = np.random.default_rng(seed)
        t = np.cumsum(rng.exponential(0.01, 30000))
        return {"family": name, "t": t, "x": rng.normal(size=len(t)), "y": None,
                "expect": {"gaps": 0, "scale": 0}, "i_true": None, "g_true": [], "value_ratio_true": 1.0}
    raise KeyError(name)


CHANGE = ("C30w_relation_abrupt", "C32w_gap_regularity", "C36w_agree", "C36w_relation_only", "C36w_scale_only")
NO_CHANGE = ("N1_stationary_poisson", "N2_white_noise", "N3_random_walk", "N4_constant_relation",
             "N5_irregular_sampling_white")
ALL = CHANGE + NO_CHANGE
