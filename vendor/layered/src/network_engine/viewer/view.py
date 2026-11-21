"""View-only settings: rolling summaries for drawing, and slice segments as overlays.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Windows live here only. They are display settings in the user's chosen axis unit and never
feed any detector: change detection is window-free (network_engine.slicing).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ViewWindow:
    """Rolling-summary window for display: width and step in the axis unit named by 'unit'."""

    width: float
    step: float
    unit: str = "axis unit"

    def __post_init__(self) -> None:
        if not (self.width > 0 and 0 < self.step <= self.width):
            raise ValueError("view window needs 0 < step <= width")


def rolling(t: F64, x: F64, view: ViewWindow, max_windows: int = 100000) -> dict[str, Any]:
    """Count, mean and standard deviation of x per view window [t0, t0 + width), for drawing only."""
    tt, xx = np.asarray(t, np.float64), np.asarray(x, np.float64)
    if tt.size == 0:
        return {"view": vars(view), "t_mid": [], "count": [], "mean": [], "std": []}
    k = min(int(np.floor((tt[-1] - tt[0]) / view.step)) + 1, max_windows)
    t0 = tt[0] + view.step * np.arange(k, dtype=np.float64)
    lo = np.searchsorted(tt, t0, side="left")
    hi = np.searchsorted(tt, t0 + view.width, side="left")
    c = np.r_[0.0, np.cumsum(xx)]
    c2 = np.r_[0.0, np.cumsum(xx * xx)]
    cnt = (hi - lo).astype(np.float64)
    safe = np.where(cnt > 0, cnt, 1.0)
    mean = (c[hi] - c[lo]) / safe
    var = np.maximum((c2[hi] - c2[lo]) / safe - mean * mean, 0.0)
    mean[cnt == 0] = np.nan
    var[cnt == 0] = np.nan
    return {"view": vars(view), "t_mid": (t0 + 0.5 * view.width).tolist(), "count": cnt.astype(np.int64).tolist(),
            "mean": mean.tolist(), "std": np.sqrt(var).tolist()}


def segment_overlay(t: F64, changes: list[int]) -> list[dict[str, float]]:
    """Slice segments as [start, end] spans on the drawing axis (from item indices)."""
    tt = np.asarray(t, np.float64)
    cuts = [0, *sorted(int(c) for c in changes), int(tt.size)]
    return [{"start": float(tt[a]), "end": float(tt[b - 1])} for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
