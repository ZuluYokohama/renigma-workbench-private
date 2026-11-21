"""Combinatorial Graph Laplacian L = D - W and fundamental invariants."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check


def degrees(w: np.ndarray) -> np.ndarray:
    """Row sum degrees d_i = sum_j W_ij."""
    return np.asarray(w, dtype=float).sum(axis=1)


def check_symmetric_affinity(w: np.ndarray, upper_bound: float | None = 1.0) -> list[Check]:
    """Verify symmetry, zero diagonal, and bounds for affinity matrices."""
    w = np.asarray(w, dtype=float)
    sym = bool(np.allclose(w, w.T, atol=1e-12) and not np.any(np.abs(np.diag(w)) > 1e-12))
    nonneg = bool(np.isfinite(w).all() and np.all(w >= -1e-12))
    gap = float(np.max(np.abs(w - w.T))) if len(w) else 0.0
    checks = [
        Check("symmetric_zero_diagonal", sym, f"shape={w.shape}, max|W-W^T|={gap:.2e}", category="matrix"),
        Check("nonnegative_finite_weights", nonneg, f"min={float(w.min()):.2e}, max={float(w.max()):.4f}" if len(w) else "empty", category="matrix"),
    ]
    if upper_bound is not None and len(w):
        checks.append(
            Check(
                "weights_bounded",
                bool(np.all(w <= upper_bound + 1e-9)),
                f"max weight {float(w.max()):.4f} <= {upper_bound}",
                category="matrix",
            )
        )
    return checks


def subsystem_laplacian(affinity: np.ndarray, *, ctx: dict[str, Any] | None = None) -> tuple[np.ndarray, list[Check]]:
    """Compute combinatorial graph Laplacian L = D - W and verify Petersen invariants."""
    ctx = ctx or {}
    w = np.asarray(affinity, dtype=float)
    deg = degrees(w)
    lap = np.diag(deg) - w

    if len(w) == 0:
        return lap, [
            Check("quadratic_form_eq_86", True, "empty", category="spectral"),
            Check("constant_in_kernel", True, "empty", category="spectral"),
            Check("positive_semidefinite", True, "empty", category="spectral"),
        ]

    rng = np.random.default_rng(ctx.get("seed", 0))
    x = rng.normal(size=len(w))
    iu, ju = np.triu_indices(len(w), 1)
    quad = float(x @ lap @ x)
    pair_sum = float(np.sum(w[iu, ju] * (x[iu] - x[ju]) ** 2))
    rel_gap = abs(quad - pair_sum) / max(abs(quad), abs(pair_sum), 1.0)

    evals = np.linalg.eigvalsh(lap)
    null_max = float(np.abs(lap @ np.ones(len(w))).max())
    checks = [
        Check("quadratic_form_eq_86", rel_gap < 1e-9, f"x^T L x={quad:.6f}, sum w(xi-xj)^2={pair_sum:.6f}", category="spectral"),
        Check("constant_in_kernel", null_max < 1e-9, f"||L 1||_inf={null_max:.2e}", category="spectral"),
        Check("positive_semidefinite", float(evals[0]) > -1e-9, f"min eigenvalue {evals[0]:.2e}", category="spectral"),
    ]
    return lap, checks
