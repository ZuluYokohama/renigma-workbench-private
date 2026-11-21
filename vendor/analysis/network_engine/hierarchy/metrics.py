"""Degree distribution calculations, mean degrees, and degree coefficient of variation (CV).

Operational Technical Guide & Specification:
- Degree Coefficient of Variation: CV(L^k) = sigma_k / mu_k
- Monotonic CV Tightening Sequence:
  CV(L^0) = 0.6190 -> CV(L^1) = 0.4041 -> CV(L^2) = 0.2823 -> CV(L^3) = 0.2067
  demonstrating a > 65% monotonic dispersion reduction across topological levels.
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np


def compute_mean_degree(degrees: np.ndarray | Sequence[int | float]) -> float:
    """Computes mean degree across nodes in the level graph.

    Parameters:
        degrees: 1D array or sequence of node degrees.

    Returns:
        Mean degree float (0.0 if empty).
    """
    arr = np.asarray(degrees, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def compute_degree_cv(degrees: np.ndarray | Sequence[int | float]) -> float:
    """Computes Degree Coefficient of Variation CV = sigma / mu.

    Guards against division by zero: returns 0.0 if mean degree is near zero,
    or if degrees array is empty or has length 1.

    Parameters:
        degrees: 1D array or sequence of node degrees.

    Returns:
        CV float >= 0.0.
    """
    arr = np.asarray(degrees, dtype=float)
    if arr.size <= 1:
        return 0.0
    mu = float(np.mean(arr))
    if mu < 1e-9:
        return 0.0
    sigma = float(np.std(arr))
    return float(max(0.0, sigma / mu))


def compute_degree_distribution(degrees: np.ndarray | Sequence[int | float]) -> dict[int, int]:
    """Computes degree distribution histogram (degree value -> frequency count)."""
    arr = np.asarray(degrees, dtype=int)
    if arr.size == 0:
        return {}
    vals, counts = np.unique(arr, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}


def verify_monotonic_cv_tightening(
    cv_sequence: Sequence[float],
    min_reduction_pct: float = 65.0,
) -> tuple[bool, float]:
    """Verifies strict monotonic tightening of degree CV across hierarchy levels.

    Parameters:
        cv_sequence: Sequence of CV values across levels (e.g. [0.619, 0.404, 0.282, 0.207]).
        min_reduction_pct: Minimum expected percentage drop from L0 to L3 (default 65.0%).

    Returns:
        tuple (is_strictly_monotonic, drop_percentage).
    """
    cvs = list(cv_sequence)
    if len(cvs) < 2:
        return False, 0.0

    # Strict monotonic decrease check
    is_monotonic = all(cvs[i] > cvs[i + 1] for i in range(len(cvs) - 1))

    # Overall reduction percentage from first to last level
    initial_cv = cvs[0]
    final_cv = cvs[-1]
    if initial_cv > 1e-9:
        drop_pct = float(((initial_cv - final_cv) / initial_cv) * 100.0)
    else:
        drop_pct = 0.0

    passes = is_monotonic and (drop_pct >= min_reduction_pct)
    return passes, drop_pct
