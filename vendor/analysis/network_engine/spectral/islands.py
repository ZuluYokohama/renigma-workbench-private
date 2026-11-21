"""Island-tolerant topological mapping and relation map sink assembly."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from network_engine.core.topology import clique_complex, betti_numbers, euler_characteristic
from .cuts import count_components, subsystem_spectral_cut


def connected_labels(adjacency: np.ndarray) -> list[int]:
    """Assign connected component integer IDs (0 to C-1) to each node via BFS."""
    adj = np.asarray(adjacency)
    n = len(adj)
    labels = [-1] * n
    comp = 0
    for start in range(n):
        if labels[start] != -1:
            continue
        frontier = [start]
        labels[start] = comp
        while frontier:
            cur = frontier.pop(0)
            for nxt in np.flatnonzero(adj[cur] > 0):
                if labels[int(nxt)] == -1:
                    labels[int(nxt)] = comp
                    frontier.append(int(nxt))
        comp += 1
    return labels


def backbone_betti(affinity: np.ndarray) -> tuple[dict[str, int], list[Check], np.ndarray]:
    """Threshold dense graphs at the global pair median while preserving sparse positive supports."""
    iu, ju = np.triu_indices(len(affinity), 1)
    vals = affinity[iu, ju]
    thresh = float(np.median(vals)) if len(vals) else 0.0
    adj = ((affinity >= thresh) & (affinity > 0)).astype(float)
    np.fill_diagonal(adj, 0.0)

    cx = clique_complex(adj, max_dim=2)
    b = betti_numbers(cx)
    chi = euler_characteristic(cx)
    alt = sum((-1) ** p * v for p, v in b.items())
    checks = [
        Check("backbone_closed_under_faces", cx.is_closed(), f"threshold={thresh:.4f}"),
        Check("backbone_euler_poincare", chi == alt, f"chi={chi}, sum(-1)^p beta_p={alt}"),
    ]
    return {"beta_0": int(b.get(0, 0)), "beta_1": int(b.get(1, 0))}, checks, adj



def topological_map(affinity: np.ndarray, lap: np.ndarray, *, ctx: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Check]]:
    """Sink assembler with nullity routing: supports both connected and disconnected graphs."""
    ctx = ctx or {}
    betti_summary, cs, backbone = backbone_betti(affinity)

    evals = np.linalg.eigvalsh(lap)
    nullity = int(np.sum(np.abs(evals) < 1e-7))
    n_comp = count_components(affinity)

    if n_comp == 1 and np.all(affinity.sum(axis=1) > 1e-12):
        part, sc_checks = subsystem_spectral_cut(affinity, lap, ctx=ctx)
        cs = cs + sc_checks
        partition_labels = [0 if flag else 1 for flag in part]
    else:
        # Disconnected island fallback
        partition_labels = connected_labels(affinity)

    cs.append(
        Check(
            "laplacian_nullity_matches_components",
            nullity == n_comp,
            f"nullity={nullity}, components={n_comp}",
        )
    )
    family = ctx.get("trace", {}).get("affinity_family", "unknown")
    relation_map = {
        "affinity": affinity,
        "backbone": backbone,
        "partition": partition_labels,
        "coordinates": None,
        "betti": betti_summary,
        "family": family,
        "sink": "topological_map",
    }
    return relation_map, cs


def spectral_map(
    affinity: np.ndarray,
    embedding: np.ndarray,
    partition: np.ndarray,
    *,
    ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Check]]:
    """Sink assembler combining affinity, spectral/diffusion coordinates and Ncut partition."""
    ctx = ctx or {}
    betti_summary, cs, backbone = backbone_betti(affinity)
    finite_emb = bool(np.isfinite(embedding).all() and len(embedding) == len(affinity))
    nontrivial_part = bool(0 < int(np.sum(partition)) < len(affinity))
    cs.extend([
        Check("finite_subsystem_coordinates", finite_emb, f"embedding shape={embedding.shape}"),
        Check("nontrivial_bipartition", nontrivial_part, f"cluster_A={int(np.sum(partition))}/{len(affinity)}"),
    ])
    family = ctx.get("trace", {}).get("affinity_family", "unknown")
    relation_map = {
        "affinity": affinity,
        "backbone": backbone,
        "partition": [0 if flag else 1 for flag in partition],
        "coordinates": embedding,
        "betti": betti_summary,
        "family": family,
        "sink": "spectral_map",
    }
    return relation_map, cs
