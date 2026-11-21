"""Local structure graph stalks, residue numbering alignment & operation morphisms.

Mathematical Foundation:
To each 0-cell (state node) v in the base process space B = (V_B, E_B), the sheaf assigns
a local structure stalk F(v) representing physical or relational contacts between residues
or sensor channels.
Residue numbering provides a canonical global coordinate system across states, allowing
exact identification of corresponding nodes without heuristic graph matching.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence
import numpy as np
import networkx as nx


def _extract_residue_index(node_id: str) -> int | None:
    """Extracts numeric residue index from node ID (e.g. 'b1' -> 1, 'res_42' -> 42, '12' -> 12)."""
    match = re.search(r"(\d+)", str(node_id))
    if match:
        return int(match.group(1))
    return None


@dataclass
class StructureStalk:
    """Local structure graph stalk attached to a base process state (F19).

    Represents structural contacts/bonds among residues or channels for a given state.
    """
    state_id: str
    adjacency: dict[str, list[str]] = field(default_factory=dict)
    node_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    edge_data: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        standardized: dict[str, list[str]] = {}
        for k, neighbors in self.adjacency.items():
            k_str = str(k)
            standardized[k_str] = [str(nbr) for nbr in neighbors]
        self.adjacency = standardized

    @classmethod
    def from_dict(
        cls,
        state_id: str,
        adj: dict[str, list[str]],
        metadata: dict[str, Any] | None = None,
    ) -> StructureStalk:
        """Constructs a StructureStalk from an adjacency dictionary."""
        return cls(state_id=state_id, adjacency=adj, metadata=metadata or {})

    @classmethod
    def from_networkx(
        cls,
        state_id: str,
        g: nx.Graph,
        metadata: dict[str, Any] | None = None,
    ) -> StructureStalk:
        """Constructs a StructureStalk from a NetworkX Graph."""
        adj: dict[str, list[str]] = {str(n): [str(nbr) for nbr in g.neighbors(n)] for n in g.nodes()}
        node_data = {str(n): dict(g.nodes[n]) for n in g.nodes()}
        edge_data = {(str(u), str(v)): dict(data) for u, v, data in g.edges(data=True)}
        return cls(
            state_id=state_id,
            adjacency=adj,
            node_data=node_data,
            edge_data=edge_data,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, list[str]]:
        """Returns the adjacency dictionary representation."""
        return dict(self.adjacency)

    def to_networkx(self) -> nx.Graph:
        """Converts the local stalk into a NetworkX Graph."""
        g = nx.Graph()
        for n, data in self.node_data.items():
            g.add_node(n, **data)
        for n, nbrs in self.adjacency.items():
            if n not in g:
                g.add_node(n)
            for nbr in nbrs:
                if (n, nbr) not in g.edges:
                    e_data = self.edge_data.get((n, nbr), self.edge_data.get((nbr, n), {}))
                    g.add_edge(n, nbr, **e_data)
        return g

    def to_adjacency_matrix(
        self,
        node_order: list[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Returns the binary adjacency matrix and corresponding aligned node list."""
        if node_order is None:
            def sort_key(x: str) -> tuple[int, str]:
                idx = _extract_residue_index(x)
                return (idx if idx is not None else 999999, x)
            nodes = sorted(list(self.adjacency.keys()), key=sort_key)
        else:
            nodes = list(node_order)

        n = len(nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        mat = np.zeros((n, n), dtype=np.float64)

        for u, nbrs in self.adjacency.items():
            if u in node_to_idx:
                i = node_to_idx[u]
                for v in nbrs:
                    if v in node_to_idx:
                        j = node_to_idx[v]
                        mat[i, j] = 1.0

        return mat, nodes

    @property
    def nodes(self) -> list[str]:
        return list(self.adjacency.keys())

    @property
    def edges(self) -> list[tuple[str, str]]:
        edge_set: set[tuple[str, str]] = set()
        for u, nbrs in self.adjacency.items():
            for v in nbrs:
                if (v, u) not in edge_set:
                    edge_set.add((u, v))
        return sorted(list(edge_set))

    def neighbors(self, node: str) -> list[str]:
        return self.adjacency.get(str(node), [])

    def degree(self, node: str) -> int:
        return len(self.neighbors(node))

    def degrees(self) -> dict[str, int]:
        return {n: len(nbrs) for n, nbrs in self.adjacency.items()}

    def compute_contact_order(self) -> float:
        """Computes relative contact order CO = (1 / (L * N)) * sum(|i - j|) for |i - j| > 1."""
        nodes = self.nodes
        if not nodes:
            return 0.0

        indices = {n: _extract_residue_index(n) for n in nodes}
        valid_indices = [idx for idx in indices.values() if idx is not None]
        if not valid_indices:
            return 0.0

        seq_len = max(valid_indices) - min(valid_indices) + 1
        if seq_len <= 0:
            return 0.0

        contact_deltas: list[int] = []
        for u, v in self.edges:
            idx_u = indices.get(u)
            idx_v = indices.get(v)
            if idx_u is not None and idx_v is not None:
                delta = abs(idx_u - idx_v)
                if delta > 1:  # Non-local contact
                    contact_deltas.append(delta)

        if not contact_deltas:
            return 0.0

        return float(sum(contact_deltas)) / (seq_len * len(contact_deltas))

    def __len__(self) -> int:
        return len(self.adjacency)

    def __getitem__(self, node: str) -> list[str]:
        return self.adjacency[str(node)]

    def __contains__(self, node: str) -> bool:
        return str(node) in self.adjacency

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, dict):
            return self.adjacency == other
        if isinstance(other, StructureStalk):
            return self.state_id == other.state_id and self.adjacency == other.adjacency
        return False


def align_residue_numbering(
    source_stalk: StructureStalk | dict[str, list[str]],
    target_stalk: StructureStalk | dict[str, list[str]],
) -> dict[str, str]:
    """Generates canonical residue numbering alignment between two structure stalks (F19).

    Residue numbering provides a canonical global coordinate system across states,
    eliminating the need for heuristic graph matching.
    """
    src_dict = source_stalk.adjacency if isinstance(source_stalk, StructureStalk) else source_stalk
    tgt_dict = target_stalk.adjacency if isinstance(target_stalk, StructureStalk) else target_stalk

    src_nodes = list(src_dict.keys())
    tgt_nodes = set(tgt_dict.keys())

    mapping: dict[str, str] = {}
    for node in src_nodes:
        if node in tgt_nodes:
            mapping[node] = node
        else:
            idx_src = _extract_residue_index(node)
            if idx_src is not None:
                for tgt_node in tgt_nodes:
                    if _extract_residue_index(tgt_node) == idx_src:
                        mapping[node] = tgt_node
                        break
    return mapping


def is_scrambled_morphism(morphism: dict[str, str]) -> bool:
    """Checks whether an operation morphism permutes residue numbering away from canonical alignment."""
    for src, dst in morphism.items():
        src_idx = _extract_residue_index(src)
        dst_idx = _extract_residue_index(dst)
        if src_idx is not None and dst_idx is not None and src_idx != dst_idx:
            return True
        elif src_idx is None and src != dst:
            return True
    return False


def validate_morphism_alignment(
    morphism: dict[str, str],
    source_stalk: StructureStalk | dict[str, list[str]],
    target_stalk: StructureStalk | dict[str, list[str]],
) -> tuple[bool, list[str]]:
    """Validates that a morphism maps valid source stalk nodes to valid target stalk nodes."""
    src_nodes = set(source_stalk.keys() if isinstance(source_stalk, dict) else source_stalk.nodes)
    tgt_nodes = set(target_stalk.keys() if isinstance(target_stalk, dict) else target_stalk.nodes)

    issues: list[str] = []
    for s, t in morphism.items():
        if s not in src_nodes:
            issues.append(f"Morphism source node '{s}' does not exist in source stalk")
        if t not in tgt_nodes:
            issues.append(f"Morphism target node '{t}' does not exist in target stalk")

    is_valid = (len(issues) == 0)
    return is_valid, issues


def compute_contact_order(stalk: StructureStalk | dict[str, list[str]]) -> float:
    """Functional utility to compute contact order for a stalk or adjacency dictionary."""
    if isinstance(stalk, StructureStalk):
        return stalk.compute_contact_order()
    return StructureStalk.from_dict("tmp", stalk).compute_contact_order()


@dataclass
class StructureMorphism:
    """Directed morphism mapping nodes between structure graph stalks along an operation edge."""
    edge_id: str
    source_state: str
    target_state: str
    mapping: dict[str, str] = field(default_factory=dict)
    operation: str = ""
    barrier_cost: float = 1.0

    def compose(self, next_morphism: StructureMorphism) -> StructureMorphism:
        """Composes this morphism with a subsequent morphism."""
        composed: dict[str, str] = {}
        for k, v in self.mapping.items():
            composed[k] = next_morphism.mapping.get(v, v)
        return StructureMorphism(
            edge_id=f"{self.edge_id}->{next_morphism.edge_id}",
            source_state=self.source_state,
            target_state=next_morphism.target_state,
            mapping=composed,
            operation=f"{self.operation};{next_morphism.operation}",
            barrier_cost=self.barrier_cost + next_morphism.barrier_cost,
        )

    def is_identity(self) -> bool:
        return all(k == v for k, v in self.mapping.items())

    def is_scrambled(self) -> bool:
        return is_scrambled_morphism(self.mapping)
