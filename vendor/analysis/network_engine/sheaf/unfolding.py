"""Unfolding path barrier/cost scoring and pathway ranking (Feature 21)."""
from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def score_unfolding_path(
    path: List[str],
    cost_matrix: Optional[np.ndarray] = None,
    sheaf: Optional[Any] = None,
) -> float:
    """Computes the cumulative barrier/cost score along a walk in the process graph (F21).

    Args:
        path: List of operation edge IDs.
        cost_matrix: Optional 1D or 2D barrier cost matrix.
        sheaf: Process graph containing edge barrier costs.

    Returns:
        float: Cumulative non-negative barrier score.
    """
    if not path:
        return 0.0

    if cost_matrix is not None:
        mat = np.asarray(cost_matrix, dtype=float)
        if mat.ndim == 1:
            if len(mat) == len(path):
                return float(np.sum(mat))
            return float(sum(mat[int(p)] for p in path))
        elif mat.ndim == 2:
            if sheaf is not None and all(isinstance(p, str) and p in sheaf.edges for p in path):
                state_order = sorted(list(sheaf.nodes.keys()))
                state_idx = {s: i for i, s in enumerate(state_order)}
                total = 0.0
                for e_id in path:
                    edge = sheaf.edges[e_id]
                    u = state_idx[edge.source_state]
                    v = state_idx[edge.target_state]
                    total += mat[u, v]
                return float(total)
            else:
                total = 0.0
                for i in range(len(path) - 1):
                    total += mat[int(path[i]), int(path[i + 1])]
                return float(total)
            return float(total)
        else:
            raise ValueError(f"Unsupported cost_matrix dimensions: {mat.ndim}")

    if sheaf is not None:
        return float(sum(sheaf.edges[str(e_id)].barrier_cost for e_id in path))

    raise ValueError("Either cost_matrix or sheaf must be provided to score_unfolding_path")


def rank_unfolding_paths(
    paths: List[List[str]],
    sheaf: Optional[Any] = None,
    cost_matrix: Optional[np.ndarray] = None,
) -> List[Tuple[List[str], float]]:
    """Ranks candidate unfolding trajectories by cumulative barrier cost (lowest first)."""
    scored = [
        (p, score_unfolding_path(p, cost_matrix=cost_matrix, sheaf=sheaf))
        for p in paths
    ]
    return sorted(scored, key=lambda item: (item[1], len(item[0])))


def find_minimum_cost_unfolding_path(
    sheaf: Any,
    start_state: str,
    target_state: str,
) -> Tuple[List[str], float]:
    """Finds optimal minimum-barrier unfolding sequence from start_state to target_state using Dijkstra."""
    if start_state not in sheaf.nodes:
        raise KeyError(f"Start state '{start_state}' not found in process graph")
    if target_state not in sheaf.nodes:
        raise KeyError(f"Target state '{target_state}' not found in process graph")

    if start_state == target_state:
        return ([], 0.0)

    pq: List[Tuple[float, str, List[str]]] = [(0.0, start_state, [])]
    visited: Dict[str, float] = {start_state: 0.0}

    adj: Dict[str, List[Tuple[str, str, float]]] = {}
    for e_id, edge in sheaf.edges.items():
        src = edge.source_state
        dst = edge.target_state
        cost = float(edge.barrier_cost)
        adj.setdefault(src, []).append((e_id, dst, cost))

    while pq:
        curr_cost, curr_node, curr_path = heapq.heappop(pq)
        if curr_node == target_state:
            return (curr_path, curr_cost)
        if curr_cost > visited.get(curr_node, float("inf")):
            continue

        for e_id, nxt_node, edge_cost in adj.get(curr_node, []):
            new_cost = curr_cost + edge_cost
            if new_cost < visited.get(nxt_node, float("inf")):
                visited[nxt_node] = new_cost
                heapq.heappush(pq, (new_cost, nxt_node, curr_path + [e_id]))

    raise ValueError(f"No directed unfolding path found from '{start_state}' to '{target_state}'")
