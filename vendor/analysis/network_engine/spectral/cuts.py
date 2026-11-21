"""kNN sparsification, normalized Laplacian, and Fiedler sweep cuts."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from .laplacian import check_symmetric_affinity, degrees


def count_components(adjacency: np.ndarray) -> int:
    """Number of connected components via BFS."""
    adj = np.asarray(adjacency)
    n = len(adj)
    if n == 0:
        return 0
    seen = np.zeros(n, dtype=bool)
    count = 0
    for start in range(n):
        if seen[start]:
            continue
        count += 1
        frontier = [start]
        seen[start] = True
        while frontier:
            nxt = np.flatnonzero((adj[frontier] > 0).any(axis=0) & ~seen)
            seen[nxt] = True
            frontier = nxt.tolist()
    return count


def knn_support(affinity: np.ndarray, *, ctx: dict[str, Any] | None = None, k: int = 2) -> tuple[np.ndarray, list[Check]]:
    """Symmetrized top-k affinity support (Gardinazzi Sec. 3)."""
    n = len(affinity)
    if k >= n:
        return affinity.copy(), [Check("k_less_than_subsystems", False, f"k={k} >= K={n}")]
    scores = affinity.copy()
    np.fill_diagonal(scores, -np.inf)
    nn = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    support = np.zeros((n, n), dtype=bool)
    support[np.repeat(np.arange(n), k), nn.ravel()] = True
    support = support | support.T
    out = np.where(support, affinity, 0.0)
    pos_deg = (out > 0).sum(axis=1)
    n_comp = count_components(out)
    checks = check_symmetric_affinity(out, 1.0) + [
        Check("positive_support_degree", bool(np.all(pos_deg >= 1)), f"min positive degree {int(pos_deg.min()) if len(pos_deg) else 0}"),
        Check("connected", n_comp == 1, f"{n_comp} connected component(s)"),
    ]
    return out, checks


def sym_normalized(affinity: np.ndarray, lap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric normalized Laplacian L_sym = D^-1/2 L D^-1/2."""
    deg = degrees(affinity)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    return lap * inv_sqrt[:, None] * inv_sqrt[None, :], inv_sqrt


def ncut(graph: np.ndarray, s: np.ndarray) -> float:
    """Evaluate Normalized Cut for vertex subset s."""
    deg = degrees(graph)
    cut_val = float(graph[np.ix_(s, ~s)].sum())
    vol_s = deg[s].sum()
    vol_c = deg[~s].sum()
    if vol_s <= 0 or vol_c <= 0:
        return 0.0
    return cut_val * (1.0 / vol_s + 1.0 / vol_c)


def subsystem_spectral_cut(affinity: np.ndarray, lap: np.ndarray, *, ctx: dict[str, Any] | None = None) -> tuple[np.ndarray, list[Check]]:
    """Sweep cut along Fiedler vector minimizing Ncut (Petersen 19.3)."""
    ctx = ctx or {}
    deg = degrees(affinity)
    n_comp = count_components(affinity)
    pre = [
        Check("strictly_positive_degrees", bool(np.all(deg > 1e-12)), f"min degree {float(deg.min()):.3e}" if len(deg) else "empty"),
        Check("connected", n_comp == 1, f"{n_comp} connected component(s)"),
    ]
    if not all(c.passed for c in pre):
        return np.zeros(len(affinity), dtype=bool), pre

    lsym, inv_sqrt = sym_normalized(affinity, lap)
    evals, evecs = np.linalg.eigh(lsym)
    phi2 = inv_sqrt * evecs[:, 1]
    order = np.argsort(phi2, kind="stable")

    w_o = affinity[np.ix_(order, order)]
    deg_o = w_o.sum(axis=1)
    vol_k = np.cumsum(deg_o)[:-1]
    inside_k = np.cumsum(2.0 * np.tril(w_o, -1).sum(axis=1) + w_o.diagonal())[:-1]
    vol_total = deg_o.sum()
    sweep = (vol_k - inside_k) * (1.0 / vol_k + 1.0 / (vol_total - vol_k))

    best_idx = int(np.argmin(sweep))
    best_s = np.zeros(len(order), dtype=bool)
    best_s[order[:best_idx + 1]] = True
    best_ncut = ncut(affinity, best_s)

    vol_s, vol_c, vol = deg[best_s].sum(), deg[~best_s].sum(), deg.sum()
    y = np.where(best_s, np.sqrt(vol_c / (vol_s * vol)), -np.sqrt(vol_s / (vol_c * vol)))
    y_pm = np.where(best_s, 1.0, -1.0)
    cut_val = float(affinity[np.ix_(best_s, ~best_s)].sum())
    lam2 = float(evals[1])

    rel_quad = abs(float(y @ lap @ y) - best_ncut) / max(best_ncut, 1.0)
    rel_quarter = abs(0.25 * float(y_pm @ lap @ y_pm) - cut_val) / max(cut_val, 1.0)

    checks = pre + [
        Check("ncut_quadratic_form_prop_19_2", rel_quad < 1e-9, f"y^T L y vs Ncut={best_ncut:.6f}"),
        Check("cut_quarter_form_eq_87", rel_quarter < 1e-9, f"cut={cut_val:.6f}"),
        Check("relaxation_bound_eq_89_91", lam2 <= best_ncut + 1e-9, f"lambda_2={lam2:.6f} <= Ncut={best_ncut:.6f}"),
    ]
    ctx.setdefault("trace", {})["spectral_cut"] = {
        "ncut": round(float(best_ncut), 6),
        "lambda_2": round(lam2, 6),
        "size_S": int(best_s.sum()),
    }
    return best_s, checks


def subsystem_eigenmap(
    affinity: np.ndarray,
    lap: np.ndarray,
    *,
    ctx: dict[str, Any] | None = None,
    p: int = 2,
) -> tuple[np.ndarray, list[Check]]:
    """Compute normalized-Laplacian subsystem coordinates (Petersen Eq. 91)."""
    ctx = ctx or {}
    deg = degrees(affinity)
    n_comp = count_components(affinity)
    pre = [
        Check("strictly_positive_degrees", bool(np.all(deg > 1e-12)), f"min degree {float(deg.min()):.3e}" if len(deg) else "empty"),
        Check("connected", n_comp == 1, f"{n_comp} connected component(s)"),
    ]
    if not all(c.passed for c in pre):
        return np.zeros((len(affinity), p)), pre

    p_eff = min(p, len(affinity) - 1)
    lsym, inv_sqrt = sym_normalized(affinity, lap)
    evals, evecs = np.linalg.eigh(lsym)
    phi = inv_sqrt[:, None] * evecs[:, 1:p_eff + 1]
    sqrt_deg = 1.0 / inv_sqrt
    checks = pre + [
        Check("normalized_spectrum_in_0_2", bool(evals[0] > -1e-9 and evals[-1] < 2.0 + 1e-9), f"[{evals[0]:.2e}, {evals[-1]:.4f}]"),
        Check("sqrt_degree_in_kernel", float(np.abs(lsym @ sqrt_deg).max()) < 1e-8, "L_sym D^(1/2) 1 = 0"),
    ]
    return phi, checks

