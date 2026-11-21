"""Tikhonov-regularized precision matrix partial correlation."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from network_engine.spectral.laplacian import check_symmetric_affinity


def precision_partial(ensemble: Any, *, ctx: dict[str, Any] | None = None, lam: float = 0.10) -> tuple[np.ndarray, list[Check]]:
    """Compute partial correlation matrix via regularized precision inversion Theta = (Sigma + lam*I)^-1."""
    ctx = ctx or {}
    mask = ctx.get("mask")
    if mask is None or len(mask) != ensemble.n_rows:
        mask = getattr(ensemble, "calibration", np.ones(ensemble.n_rows, dtype=bool))

    k = ensemble.n_nodes
    modes = np.column_stack([n.mode[mask] for n in ensemble.nodes])
    centered = modes - modes.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)
    reg_cov = cov + lam * np.eye(k)

    # The ridge makes the covariance positive definite. Factoring before the
    # solve forms the symmetric precision directly, including near rank loss.
    factor = np.linalg.cholesky(reg_cov)
    inverse_factor = np.linalg.solve(factor, np.eye(k))
    theta = inverse_factor.T @ inverse_factor

    resid = float(np.linalg.norm(reg_cov @ theta - np.eye(k)) / np.sqrt(k))
    evals = np.linalg.eigvalsh(theta)

    d = np.sqrt(np.maximum(np.diag(theta), 1e-12))
    pcorr = np.abs(theta) / np.outer(d, d)
    np.fill_diagonal(pcorr, 0.0)
    pcorr = np.clip(pcorr, 0.0, 1.0)

    checks = check_symmetric_affinity(pcorr, 1.0) + [
        Check("precision_inversion_residual", resid < 1e-8, f"||Sigma_lam Theta - I||_F/sqrt(K)={resid:.2e}"),
        Check("positive_definite_precision", float(evals[0]) > 0.0, f"min eig(Theta)={float(evals[0]):.3e}"),
    ]
    ctx.setdefault("trace", {})["affinity_family"] = "conditional_precision"
    return pcorr, checks
