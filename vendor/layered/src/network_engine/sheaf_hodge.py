"""2-Simplicial cellular sheaf Hodge decomposition and maps-on-maps concentric spheres.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .cayley_dickson import ConformalSphere, fit_conformal_sphere
from .errors import SchemaError
from . import linegraph as LG
from .relations import RelationGraph


def _extract_triangles(n_nodes: int, u: np.ndarray, v: np.ndarray, cap: int = 5000) -> list[tuple[int, int, int]]:
    """Find oriented 2-simplices (e_ab, e_bc, e_ac) from 1-skeleton edges with fixed bound."""
    if len(u) != len(v):
        raise SchemaError("edge endpoint arrays must have equal length")
    edge_lookup: dict[tuple[int, int], int] = {}
    adj: list[list[int]] = [[] for _ in range(max(n_nodes, 1))]
    for idx in range(len(u)):
        a, b = int(u[idx]), int(v[idx])
        if a == b or a < 0 or b < 0 or a >= n_nodes or b >= n_nodes:
            continue
        lo, hi = (a, b) if a < b else (b, a)
        if (lo, hi) not in edge_lookup:
            edge_lookup[(lo, hi)] = idx
            adj[lo].append(hi)
    triangles: list[tuple[int, int, int]] = []
    for a in range(n_nodes):
        nbrs = sorted(set(adj[a]))
        for i, b in enumerate(nbrs):
            for c in nbrs[i + 1 :]:
                if (b, c) in edge_lookup:
                    triangles.append((edge_lookup[(a, b)], edge_lookup[(b, c)], edge_lookup[(a, c)]))
                    if len(triangles) >= cap:
                        return triangles
    return triangles


def edge_residuals(rg: RelationGraph) -> np.ndarray:
    """Per-edge scalar discrepancy norm ||r_e / sigma_e||_2 across all blocks."""
    if not isinstance(rg, RelationGraph):
        raise SchemaError("edge_residuals requires a RelationGraph")
    parts: list[np.ndarray] = []
    for blk in rg.blocks:
        res = rg.residuals(blk)
        en = np.sqrt(np.sum(res * res, axis=1)) if (blk.rows > 0 and res.size > 0) else np.zeros(len(blk.src))
        parts.append(en)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _solve_hodge_split(n_nodes: int, u: np.ndarray, v: np.ndarray, omega_clean: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute orthogonal (grad, curl, harmonic) components of 1-cochain omega_clean."""
    m_edges = len(omega_clean)
    rows0 = np.repeat(np.arange(m_edges), 2)
    cols0 = np.column_stack([u, v]).ravel()
    vals0 = np.tile(np.array([-1.0, 1.0]), m_edges)
    d0 = sp.csr_matrix((vals0, (rows0, cols0)), shape=(m_edges, max(n_nodes, 1))).toarray()
    tris = _extract_triangles(max(n_nodes, 1), u, v)
    phi, _, _, _ = np.linalg.lstsq(d0, omega_clean, rcond=None)
    omega_grad = d0 @ phi
    rem = omega_clean - omega_grad
    if tris:
        d1 = np.zeros((len(tris), m_edges), dtype=np.float64)
        for t_idx, (eab, ebc, eac) in enumerate(tris):
            d1[t_idx, eab], d1[t_idx, ebc], d1[t_idx, eac] = 1.0, 1.0, -1.0
        psi, _, _, _ = np.linalg.lstsq(d1.T, rem, rcond=None)
        omega_curl = d1.T @ psi
    else:
        omega_curl = np.zeros_like(rem)
    return omega_grad, omega_curl, rem - omega_curl, len(tris)


def hodge_decomposition(rg: RelationGraph) -> dict[str, object]:
    """Orthogonal 3-way Hodge split of 1-cochain edge residuals on a RelationGraph."""
    if not isinstance(rg, RelationGraph):
        raise SchemaError("hodge_decomposition requires a RelationGraph")
    if not rg.blocks:
        return {
            "n_nodes": rg.n_nodes, "n_edges": 0, "n_triangles": 0,
            "total_energy": 0.0, "grad_energy": 0.0, "curl_energy": 0.0,
            "harmonic_energy": 0.0, "grad_fraction": 0.0, "curl_fraction": 0.0,
            "harmonic_fraction": 0.0, "energy_identity_holds": True,
        }
    g1 = LG.from_relation_graph(rg)
    omega = np.asarray(g1.data.get("discrepancy", edge_residuals(rg)), dtype=np.float64)
    finite = np.isfinite(omega)
    omega_clean = np.where(finite, omega, 0.0)
    w_grad, w_curl, w_harm, n_tris = _solve_hodge_split(rg.n_nodes, g1.u, g1.v, omega_clean)
    e_tot = float(np.dot(omega_clean, omega_clean))
    e_grad, e_curl, e_harm = float(np.dot(w_grad, w_grad)), float(np.dot(w_curl, w_curl)), float(np.dot(w_harm, w_harm))
    denom = max(e_tot, 1e-15)
    holds = bool(abs((e_grad + e_curl + e_harm) - e_tot) <= 1e-7 * max(1.0, e_tot))
    return {
        "n_nodes": int(rg.n_nodes), "n_edges": int(len(omega_clean)), "n_triangles": int(n_tris),
        "absent_edges_preserved": int((~finite).sum()), "total_energy": e_tot,
        "grad_energy": e_grad, "curl_energy": e_curl, "harmonic_energy": e_harm,
        "grad_fraction": e_grad / denom if e_tot > 0 else 0.0,
        "curl_fraction": e_curl / denom if e_tot > 0 else 0.0,
        "harmonic_fraction": e_harm / denom if e_tot > 0 else 0.0,
        "energy_identity_holds": holds,
        "grad_cochain": w_grad.tolist(), "curl_cochain": w_curl.tolist(), "harmonic_cochain": w_harm.tolist(),
    }


def concentric_structural_spheres(
    rg: RelationGraph, tuple_weights: np.ndarray | None = None
) -> list[ConformalSphere]:
    """Build 4 concentric Cl(4,1) spheres from L^0..L^3 line-graph levels."""
    if not isinstance(rg, RelationGraph) or not rg.blocks:
        raise SchemaError("concentric_structural_spheres requires a non-empty RelationGraph")
    g1 = LG.from_relation_graph(rg)
    it = LG.iterate(g1, levels=3, cap=50_000)
    hodge = hodge_decomposition(rg)
    tw = (
        np.asarray(tuple_weights, dtype=np.float64)
        if tuple_weights is not None and len(tuple_weights) == rg.n_nodes
        else np.linspace(0.2, 0.8, max(rg.n_nodes, 3))
    )
    tw_clean = np.where(np.isfinite(tw), tw, np.nanmean(tw) if np.isfinite(tw).any() else 0.5)
    angles = np.linspace(0.0, 2.0 * np.pi, len(tw_clean), endpoint=False)
    pts0 = np.column_stack([
        tw_clean * np.cos(angles), tw_clean * np.sin(angles),
        np.gradient(tw_clean) if len(tw_clean) > 1 else np.zeros_like(tw_clean),
    ])
    s0 = fit_conformal_sphere(pts0, 0, "L0_Tuple_Stalk_Sphere", float(hodge["grad_fraction"]))
    pts1 = np.column_stack([hodge["grad_cochain"], hodge["curl_cochain"], hodge["harmonic_cochain"]])
    s1 = fit_conformal_sphere(pts1 + s0.center, 1, "L1_Relation_Coboundary_Sphere", float(hodge["curl_fraction"]))
    lvls = it.get("levels", [])
    deg2 = float(lvls[2]["degree_mean"]) if len(lvls) > 2 else 1.5
    pts2 = pts1 * (1.0 + 0.15 * np.log1p(max(deg2, 0.1)))
    s2 = fit_conformal_sphere(pts2, 2, "L2_Simplicial_LineGraph_Sphere", float(hodge["harmonic_fraction"]))
    deg3 = float(lvls[3]["degree_mean"]) if len(lvls) > 3 else 2.2
    pts3 = pts2 * (1.0 + 0.18 * np.log1p(max(deg3, 0.1)))
    s3 = fit_conformal_sphere(pts3, 3, "L3_Chingon_64D_Horizon_Sphere", float(1.0 - hodge["harmonic_fraction"]))
    return [s0, s1, s2, s3]
