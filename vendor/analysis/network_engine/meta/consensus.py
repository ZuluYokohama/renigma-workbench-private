"""Coarse-to-fine consensus network mapping (Feature 23)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np


@dataclass
class ConsensusEdge:
    """Ranked edge in consensus network with multi-family attribution (F23)."""
    source: str
    target: str
    consensus_weight: float
    co_partition_rate: float
    by_family: dict[str, float]
    supporting_families: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "consensus_weight": round(self.consensus_weight, 4),
            "co_partition_rate": round(self.co_partition_rate, 4),
            "by_family": {k: round(v, 4) for k, v in self.by_family.items()},
            "supporting_families": list(self.supporting_families),
        }


@dataclass
class ConsensusNetwork:
    """Stability-weighted consensus graph with cluster and edge rankings (F23)."""
    node_ids: list[str]
    matrix: np.ndarray
    consensus_clusters: list[list[str]]
    ranked_edges: list[ConsensusEdge]
    is_symmetric: bool
    is_bounded: bool

    def get_top_edges(self, k: int = 10) -> list[ConsensusEdge]:
        return self.ranked_edges[:k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_ids": list(self.node_ids),
            "matrix": [[round(float(x), 4) for x in row] for row in self.matrix],
            "consensus_clusters": self.consensus_clusters,
            "ranked_edges": [e.to_dict() for e in self.ranked_edges],
            "is_symmetric": self.is_symmetric,
            "is_bounded": self.is_bounded,
        }


def build_consensus_network(
    matrices: Sequence[np.ndarray],
    stabilities: Sequence[float],
    node_ids: Sequence[str],
    partitions: Sequence[Sequence[int]] | None = None,
    families: Sequence[str] | None = None,
    co_partition_threshold: float = 0.5,
    supporting_family_threshold: float = 0.25,
) -> ConsensusNetwork:
    """Blends multiple affinity matrices weighted by stability into a consensus network (F23)."""
    if len(matrices) == 0:
        raise ValueError("At least one matrix is required to construct consensus")
    if len(matrices) != len(stabilities):
        raise ValueError(f"Matrices ({len(matrices)}) and stabilities ({len(stabilities)}) length mismatch")

    k = len(node_ids)
    for idx, m in enumerate(matrices):
        if m.shape != (k, k):
            raise ValueError(f"Matrix {idx} shape {m.shape} does not match node count {k}")

    # Stability weights normalized to partition of unity
    w = np.array([max(float(s), 1e-6) for s in stabilities], dtype=float)
    weights = w / np.sum(w)

    consensus_w = np.zeros((k, k), dtype=float)
    co_part = np.zeros((k, k), dtype=float)
    family_scores: dict[str, np.ndarray] = {}
    family_weights: dict[str, float] = {}

    assigned_families = list(families) if families is not None else [f"family_{i}" for i in range(len(matrices))]

    for weight, mat, fam in zip(weights, matrices, assigned_families):
        mat = np.asarray(mat, dtype=float)
        # Normalize per chain so different affinity scales blend harmoniously
        w_max = float(mat.max())
        mat_norm = mat / w_max if w_max > 0 else mat
        consensus_w += weight * mat_norm

        family_scores[fam] = family_scores.get(fam, np.zeros((k, k), dtype=float)) + weight * mat_norm
        family_weights[fam] = family_weights.get(fam, 0.0) + float(weight)

    for fam in family_scores:
        family_scores[fam] /= max(family_weights[fam], 1e-12)

    # Process partitions for co-partition clustering
    if partitions is not None and len(partitions) == len(matrices):
        for weight, part in zip(weights, partitions):
            p_arr = np.asarray(part)
            same_cluster = (p_arr[:, None] == p_arr[None, :]).astype(float)
            np.fill_diagonal(same_cluster, 0.0)
            co_part += weight * same_cluster
    else:
        # Default co-partition rate from normalized consensus weights
        co_part = consensus_w.copy()
        np.fill_diagonal(co_part, 0.0)

    # Connected components for consensus clusters
    cluster_adj = (co_part >= co_partition_threshold).astype(float)
    clusters: list[list[str]] = []
    seen = [False] * k
    for i in range(k):
        if seen[i]:
            continue
        comp = [i]
        seen[i] = True
        queue = [i]
        while queue:
            cur = queue.pop(0)
            for nxt in np.flatnonzero(cluster_adj[cur] > 0):
                idx = int(nxt)
                if not seen[idx]:
                    seen[idx] = True
                    comp.append(idx)
                    queue.append(idx)
        clusters.append([node_ids[m] for m in comp])

    # Rank edges
    edges: list[ConsensusEdge] = []
    for i in range(k):
        for j in range(i + 1, k):
            by_fam = {fam: round(float(family_scores[fam][i, j]), 4) for fam in sorted(family_scores.keys())}
            supporting = [fam for fam, val in by_fam.items() if val >= supporting_family_threshold]
            edges.append(
                ConsensusEdge(
                    source=node_ids[i],
                    target=node_ids[j],
                    consensus_weight=round(float(consensus_w[i, j]), 4),
                    co_partition_rate=round(float(co_part[i, j]), 4),
                    by_family=by_fam,
                    supporting_families=supporting,
                )
            )
    edges.sort(key=lambda e: (-e.consensus_weight, e.source, e.target))

    is_symmetric = bool(np.allclose(consensus_w, consensus_w.T, atol=1e-8))
    is_bounded = bool(np.all((consensus_w >= -1e-8) & (consensus_w <= 1.0 + 1e-8)))

    return ConsensusNetwork(
        node_ids=list(node_ids),
        matrix=consensus_w,
        consensus_clusters=clusters,
        ranked_edges=edges,
        is_symmetric=is_symmetric,
        is_bounded=is_bounded,
    )
