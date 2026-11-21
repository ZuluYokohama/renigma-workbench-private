"""Marginal Normalized Mutual Information via quantile binning."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from network_engine.spectral.laplacian import check_symmetric_affinity

TOL = 1e-8


def quantile_bins(v: np.ndarray, mask: np.ndarray, q: int = 4) -> np.ndarray:
    """Discretize signal into q quantile bins based on masked observation rows."""
    edges = np.quantile(v[mask], np.linspace(0.0, 1.0, q + 1)[1:-1])
    edges = np.unique(edges)
    if len(edges) == 0:
        return np.zeros(len(v), dtype=int)
    return np.digitize(v, edges)


def entropy(p: np.ndarray) -> float:
    """Shannon entropy in bits: H(P) = -sum p * log2(p)."""
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mutual_information(xb: np.ndarray, yb: np.ndarray) -> tuple[float, float, float, float]:
    """Plug-in I(X;Y) and components H(X), H(Y), H(X,Y)."""
    kx = int(xb.max()) + 1
    ky = int(yb.max()) + 1
    joint = np.zeros((kx, ky), dtype=float)
    np.add.at(joint, (xb, yb), 1.0)
    total = joint.sum()
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0
    joint /= total
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    nz = joint > 0
    outer_p = np.outer(px, py)
    mi = float(np.sum(joint[nz] * np.log2(joint[nz] / outer_p[nz])))
    return mi, entropy(px), entropy(py), entropy(joint.ravel())


def mi_affinity(ensemble: Any, *, ctx: dict[str, Any] | None = None, bins: int = 4) -> tuple[np.ndarray, list[Check]]:
    """Compute pairwise NMI affinity matrix over subsystem dominant modes.

    Verifies Shannon entropy identity |I - (H(X)+H(Y)-H(X,Y))| < 1e-9 on all pairs.
    """
    ctx = ctx or {}
    mask = ctx.get("mask")
    if mask is None or len(mask) != ensemble.n_rows:
        mask = getattr(ensemble, "calibration", np.ones(ensemble.n_rows, dtype=bool))

    k = ensemble.n_nodes
    binned = [quantile_bins(n.mode, mask, q=bins)[mask] for n in ensemble.nodes]
    w = np.zeros((k, k), dtype=float)
    worst_gap = 0.0
    min_mi = 0.0

    for i in range(k):
        for j in range(i + 1, k):
            mi, hx, hy, hxy = mutual_information(binned[i], binned[j])
            min_mi = min(min_mi, mi)
            gap = abs(mi - (hx + hy - hxy))
            worst_gap = max(worst_gap, gap)
            denom = np.sqrt(max(hx * hy, 1e-12))
            nmi = float(np.clip(mi / denom, 0.0, 1.0)) if (hx > 0 and hy > 0) else 0.0
            w[i, j] = w[j, i] = nmi

    checks = check_symmetric_affinity(w, 1.0) + [
        Check("mi_nonnegative", min_mi >= -TOL, f"min plug-in I={min_mi:.2e} bits"),
        Check("entropy_identity_2_57", worst_gap < 1e-9, f"worst |I-(H(X)+H(Y)-H(X,Y))|={worst_gap:.2e}"),
    ]
    ctx.setdefault("trace", {})["affinity_family"] = "marginal_information"
    return w, checks
