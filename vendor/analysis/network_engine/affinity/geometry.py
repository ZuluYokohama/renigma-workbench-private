"""Pairwise state distance matrix RBF affinity for comparing unequal dimensional subsystems."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from network_engine.spectral.laplacian import check_symmetric_affinity


def pairwise_distance(x: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance matrix: D_ij = ||x_i - x_j||_2."""
    x = np.asarray(x, dtype=float)
    sq = np.sum(x * x, axis=1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0))


def geometry_affinity(ensemble: Any, *, ctx: dict[str, Any] | None = None) -> tuple[np.ndarray, list[Check]]:
    """Compute Gaussian RBF affinity over normalized internal state-distance geometries."""
    ctx = ctx or {}
    mask = ctx.get("mask")
    if mask is None or len(mask) != ensemble.n_rows:
        mask = getattr(ensemble, "calibration", np.ones(ensemble.n_rows, dtype=bool))

    rows = np.flatnonzero(mask)
    if len(rows) > 72:
        rows = rows[np.linspace(0, len(rows) - 1, 72, dtype=int)]

    signatures = []
    iu, ju = np.triu_indices(len(rows), 1)
    for node in ensemble.nodes:
        dmat = pairwise_distance(node.state[rows])
        vec = dmat[iu, ju]
        norm = float(np.linalg.norm(vec))
        signatures.append(vec / max(norm, 1e-12))

    sig_mat = np.vstack(signatures)
    dist = pairwise_distance(sig_mat)
    k = ensemble.n_nodes
    ku, kv = np.triu_indices(k, 1)
    pos_d = dist[ku, kv]
    sigma = float(np.median(pos_d[pos_d > 0])) if np.any(pos_d > 0) else 1.0

    w = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(w, 0.0)

    checks = check_symmetric_affinity(w, 1.0) + [
        Check("positive_kernel_bandwidth", sigma > 0.0, f"sigma={sigma:.4f} over {len(rows)} rows"),
    ]
    ctx.setdefault("trace", {})["affinity_family"] = "state_geometry"
    return w, checks
