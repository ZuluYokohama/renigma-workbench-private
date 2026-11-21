"""Exact GF(2) persistent homology on clique complexes."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from network_engine.core.topology import Complex, clique_complex, betti_numbers, euler_characteristic, interlayer_persistence
from network_engine.spectral.laplacian import check_symmetric_affinity
from network_engine.affinity.geometry import pairwise_distance


def local_clique_complex(points: np.ndarray, local_k: int) -> tuple[Complex, list[Check]]:
    """Build local k-NN clique complex and verify simplicial invariants."""
    k_eff = min(local_k, max(len(points) - 1, 1))
    d = pairwise_distance(points)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k_eff]
    a = np.zeros_like(d)
    a[np.repeat(np.arange(len(d)), k_eff), nn.ravel()] = 1.0
    a = np.maximum(a, a.T)
    cx = clique_complex(a, max_dim=2)
    b = betti_numbers(cx)
    chi = euler_characteristic(cx)
    alt = sum((-1) ** p * v for p, v in b.items())
    checks = [
        Check("closed_under_faces", cx.is_closed(), f"simplices={[cx.count(p) for p in range(3)]}"),
        Check("euler_poincare", chi == alt, f"chi={chi}, alt_betti={alt}"),
    ]
    return cx, checks


def homological_affinity(ensemble: Any, *, ctx: dict[str, Any] | None = None, local_k: int = 5) -> tuple[np.ndarray, list[Check]]:
    """Compute GF(2) persistent homology affinity combining H_1 spanning bars and 1-skeleton Jaccard."""
    ctx = ctx or {}
    mask = ctx.get("mask")
    if mask is None or len(mask) != ensemble.n_rows:
        mask = getattr(ensemble, "calibration", np.ones(ensemble.n_rows, dtype=bool))

    rows = np.flatnonzero(mask)
    lm_rows = getattr(ensemble, "landmark_rows", rows)
    max_lm = min(len(lm_rows), len(rows))
    lm = rows[np.linspace(0, len(rows) - 1, max_lm, dtype=int)]
    k = ensemble.n_nodes

    complexes = []
    checks: list[Check] = []
    for node in ensemble.nodes:
        cx, cs = local_clique_complex(node.state[lm], local_k=local_k)
        complexes.append(cx)
        checks.extend(Check(f"{node.id}.{c.name}", c.passed, c.detail) for c in cs)

    allowed: set[tuple[int, int]] | None = ctx.get("candidate_pairs")
    w = np.zeros((k, k), dtype=float)
    evaluated_pairs = 0
    skipped_pairs = 0
    bars_ok = True

    for i in range(k):
        for j in range(i + 1, k):
            if allowed is not None and (i, j) not in allowed and (j, i) not in allowed:
                skipped_pairs += 1
                continue
            evaluated_pairs += 1
            ci, cj = complexes[i], complexes[j]
            r1 = interlayer_persistence(ci, cj, p=1)
            span1 = r1["bars_spanning_A_to_B"]
            b_i, b_j, b_ij = r1["beta_A"], r1["beta_B"], r1["beta_intersection"]
            if not (0 <= span1 <= min(b_i, b_j, b_ij)):
                bars_ok = False
            h1_score = span1 / np.sqrt(max(b_i, 1) * max(b_j, 1)) if (b_i > 0 and b_j > 0) else 0.0

            edges_i, edges_j = ci.simplices.get(1, set()), cj.simplices.get(1, set())
            union_sz = len(edges_i | edges_j)
            edge_jaccard = len(edges_i & edges_j) / union_sz if union_sz else 0.0
            score = float(np.clip(0.65 * h1_score + 0.35 * edge_jaccard, 0.0, 1.0))
            w[i, j] = w[j, i] = score

    checks = check_symmetric_affinity(w, 1.0) + checks + [
        Check("H1_spanning_bars_bounded", bars_ok, f"evaluated {evaluated_pairs} pairs, gated out {skipped_pairs}"),
    ]
    trace = ctx.setdefault("trace", {})
    trace["affinity_family"] = "homological_persistence"
    trace["homology_pairs"] = {"evaluated": evaluated_pairs, "gated_unlaunched": skipped_pairs}
    return w, checks
