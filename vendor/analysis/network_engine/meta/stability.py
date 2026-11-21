"""Split-half cross-validation stability and recursive halving (Feature 23)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence, Tuple
import numpy as np


def rank_corr(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Spearman edge-rank correlation with average ranks for ties (F23).

    Exact parity with equation_graph/policy.py.
    """
    va = np.asarray(a, dtype=float).ravel()
    vb = np.asarray(b, dtype=float).ravel()
    if len(va) != len(vb):
        raise ValueError(f"Vectors must have same length, got {len(va)} and {len(vb)}")
    if len(va) < 2:
        return 1.0 if len(va) == 1 else 0.0

    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):
            idx = (v == val)
            if idx.sum() > 1:
                r[idx] = r[idx].mean()
        return r

    ra = _ranks(va)
    rb = _ranks(vb)
    sa = ra.std()
    sb = rb.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    val = float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))
    return float(np.clip(val, -1.0, 1.0))


def matrix_upper_tri_vector(matrix: np.ndarray) -> np.ndarray:
    """Extracts strictly upper-triangular off-diagonal elements in row-major order."""
    w = np.asarray(matrix, dtype=float)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"Matrix must be square 2D array, got shape {w.shape}")
    iu, ju = np.triu_indices(len(w), 1)
    return w[iu, ju]


def compute_correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Computes sample Pearson correlation matrix for T x K data (channels along columns)."""
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    n_rows, n_cols = data.shape
    if n_rows < 2 or n_cols == 0:
        return np.eye(n_cols, dtype=float)

    stds = np.std(data, axis=0, ddof=0)
    valid = stds > 1e-12
    normed = np.zeros_like(data)
    normed[:, valid] = (data[:, valid] - np.mean(data[:, valid], axis=0)) / stds[valid]
    corr = np.dot(normed.T, normed) / max(1, n_rows)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def compute_network_stability(
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
    method: str = "spearman",
) -> float:
    """Computes edge rank correlation between two network matrices."""
    vec_a = matrix_upper_tri_vector(matrix_a)
    vec_b = matrix_upper_tri_vector(matrix_b)
    if len(vec_a) == 0:
        return 1.0
    if method == "spearman":
        return rank_corr(vec_a, vec_b)
    elif method == "pearson":
        sa = np.std(vec_a)
        sb = np.std(vec_b)
        if sa < 1e-12 or sb < 1e-12:
            return 0.0
        return float(np.corrcoef(vec_a, vec_b)[0, 1])
    else:
        raise ValueError(f"Unknown stability method: {method}")


def split_half_stability(
    data: np.ndarray,
    corr_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    method: str = "spearman",
) -> float:
    """Computes split-half cross-validation stability for time-series data."""
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n < 4:
        return 1.0
    mid = n // 2
    calc_corr = corr_fn or compute_correlation_matrix
    c1 = calc_corr(data[:mid])
    c2 = calc_corr(data[mid:])
    return compute_network_stability(c1, c2, method=method)


@dataclass(frozen=True)
class SplitStabilityResult:
    """Outcome of recursive split-half stability cross-validation."""
    worst_stability: float
    leaf_stabilities: list[float]
    leaf_sizes: list[int]
    is_stable: bool
    depth: int
    min_stability_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "worst_stability": round(self.worst_stability, 4),
            "leaf_stabilities": [round(s, 4) for s in self.leaf_stabilities],
            "leaf_sizes": list(self.leaf_sizes),
            "is_stable": self.is_stable,
            "depth": self.depth,
            "min_stability_threshold": self.min_stability_threshold,
        }


def recursive_split_stability(
    data: np.ndarray,
    *,
    ref_matrix: np.ndarray | None = None,
    depth: int = 1,
    min_samples: int = 16,
    min_stability: float = 0.15,
    corr_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> SplitStabilityResult:
    """Evaluates worst edge rank correlation against full reference across recursive halving."""
    data = np.asarray(data, dtype=float)
    calc_corr = corr_fn or compute_correlation_matrix
    if ref_matrix is None:
        ref_matrix = calc_corr(data)
    ref_vec = matrix_upper_tri_vector(ref_matrix)

    leaf_stabilities: list[float] = []
    leaf_sizes: list[int] = []

    def _recurse(rows: np.ndarray, curr_depth: int) -> float:
        curr_len = len(rows)
        if curr_depth == 0 or curr_len < min_samples:
            sub_mat = calc_corr(rows)
            sub_vec = matrix_upper_tri_vector(sub_mat)
            score = rank_corr(ref_vec, sub_vec)
            leaf_stabilities.append(score)
            leaf_sizes.append(curr_len)
            return score

        mid = curr_len // 2
        left_score = _recurse(rows[:mid], curr_depth - 1)
        right_score = _recurse(rows[mid:], curr_depth - 1)
        return min(left_score, right_score)

    worst = _recurse(data, depth)
    is_stable = worst > min_stability

    return SplitStabilityResult(
        worst_stability=worst,
        leaf_stabilities=leaf_stabilities,
        leaf_sizes=leaf_sizes,
        is_stable=is_stable,
        depth=depth,
        min_stability_threshold=min_stability,
    )
