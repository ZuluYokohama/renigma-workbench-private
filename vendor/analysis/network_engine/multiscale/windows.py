"""Dyadic observation windows and causal rolling moving average aggregators.

Operational Technical Guide:
Multi-scale search across 8 dyadic observation windows:
L in {1s, 2s, 4s, 8s, 16s, 32s, 64s, 128s} where L_k = 2^k seconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

DYADIC_SCALES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DYADIC_SCALE_LABELS: tuple[str, ...] = ("1s", "2s", "4s", "8s", "16s", "32s", "64s", "128s")


def scale_to_label(scale: int) -> str:
    """Convert integer scale in seconds to standard dyadic label (e.g. 128 -> '128s')."""
    return f"{int(scale)}s"


def label_to_scale(label: str) -> int:
    """Parse standard dyadic scale label to integer seconds (e.g. '128s' -> 128)."""
    clean = label.strip().lower()
    if clean.endswith("s"):
        clean = clean[:-1]
    return int(clean)


def boxcar_smooth(series: np.ndarray, window_size: int) -> np.ndarray:
    """Causal rolling moving-average / boxcar smoothing.

    For any time series x(t), the causal boxcar-filtered representation at scale L is:
        x_bar_L(t) = (1 / min(t + 1, L)) * sum_{tau=0}^{min(t, L-1)} x(t - tau)

    Parameters:
        series: 1D or 2D (time x features) input array.
        window_size: observation window duration in samples (L >= 1).

    Returns:
        Smoothed array of identical shape and float64 dtype without future leakage.
    """
    arr = np.asarray(series, dtype=float)
    if arr.size == 0 or window_size <= 1:
        return arr.copy()

    n = len(arr)
    w = min(int(window_size), n)
    if w <= 1:
        return arr.copy()

    # Cumulative sum along time axis (axis 0)
    ret = np.cumsum(arr, axis=0, dtype=float)

    if arr.ndim == 1:
        # ret[w:] - ret[:-w] gives the sliding window sum of length w
        window_sums = ret[w:] - ret[:-w]
        prefix = ret[: w - 1] / np.arange(1, w, dtype=float)
        smoothed = np.concatenate([ret[w - 1 : w] / w, window_sums / w])
        return np.concatenate([prefix, smoothed])
    else:
        # Multidimensional (N, d)
        window_sums = ret[w:] - ret[:-w]
        denoms = np.arange(1, w, dtype=float)[:, None]
        prefix = ret[: w - 1] / denoms
        smoothed = np.vstack([ret[w - 1 : w] / float(w), window_sums / float(w)])
        return np.vstack([prefix, smoothed])


@dataclass(frozen=True)
class DyadicWindowAggregator:
    """Aggregates time-series into 8 dyadic rolling smoothed windows."""
    scales: tuple[int, ...] = DYADIC_SCALES

    def aggregate_series(self, series: np.ndarray) -> dict[int, np.ndarray]:
        """Produce smoothed series for each dyadic scale."""
        return {scale: boxcar_smooth(series, scale) for scale in self.scales}

    def aggregate_dataset(self, data: Mapping[str, np.ndarray]) -> dict[int, dict[str, np.ndarray]]:
        """Produce full scale -> {channel: smoothed_series} nested mapping."""
        aggregated: dict[int, dict[str, np.ndarray]] = {scale: {} for scale in self.scales}
        for ch, arr in data.items():
            for scale in self.scales:
                aggregated[scale][ch] = boxcar_smooth(arr, scale)
        return aggregated
