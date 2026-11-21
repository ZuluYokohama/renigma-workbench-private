"""Cellular sheaf process-graph base space, states & operation edge morphisms (Feature 19).

Mathematical Foundation:
A cellular sheaf (B, F) consists of:
- Base Space B = (V_B, E_B): Directed graph where vertices v in V_B represent macro-states
  (e.g., protein conformational states, rig condition states) and directed edges e = (u -> v)
  represent operations (e.g., fold element, mutate, bind, rig state transitions).
- Stalks F(v): Local structure graphs attached to each state vertex v.
- Operation Morphisms F(e): Structure graph mappings F(u) -> F(v) attached to each operation edge e.
- Morphism Composition: Composite map along a directed walk W = [e_1, ..., e_k] defined as
  F(W) = F(e_k) o ... o F(e_1).
- Loop Closure Gate: For converging paths P_A, P_B from S_init to S_final, loop closure holds iff
  F(P_A) == F(P_B). Discrepancies generate a non-zero cocycle norm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence
import numpy as np
import networkx as nx

from .stalks import StructureStalk, StructureMorphism
from .cocycle import CocycleResult, verify_loop_closure
from .unfolding import score_unfolding_path


# =============================================================================
# 1. Process Node & Process Edge
# =============================================================================

@dataclass
class ProcessNode:
    """A node in the base process graph representing a discrete state with its structure stalk (F19)."""
    state_id: str
    structure_stalk: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    _stalk_cache: StructureStalk | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.state_id = str(self.state_id)
        if isinstance(self.structure_stalk, StructureStalk):
            self._stalk_cache = self.structure_stalk
            self.structure_stalk = self.structure_stalk.to_dict()
        elif isinstance(self.structure_stalk, dict):
            self.structure_stalk = {str(k): [str(nbr) for nbr in vs] for k, vs in self.structure_stalk.items()}

    @property
    def id(self) -> str:
        return self.state_id

    @property
    def structure_graph(self) -> StructureStalk:
        if self._stalk_cache is None or self._stalk_cache.adjacency != self.structure_stalk:
            self._stalk_cache = StructureStalk.from_dict(self.state_id, self.structure_stalk, self.metadata)
        return self._stalk_cache

    def get_structure_graph(self) -> StructureStalk:
        return self.structure_graph

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "structure_stalk": self.structure_stalk,
            "metadata": self.metadata,
        }


@dataclass
class ProcessEdge:
    """A directed edge in the base process graph representing an operation (F19)."""
    edge_id: str
    source_state: str
    target_state: str
    operation: str
    morphism: dict[str, str] = field(default_factory=dict)
    barrier_cost: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.edge_id = str(self.edge_id)
        self.source_state = str(self.source_state)
        self.target_state = str(self.target_state)
        self.operation = str(self.operation)
        self.morphism = {str(k): str(v) for k, v in self.morphism.items()}
        self.barrier_cost = float(self.barrier_cost)

    @property
    def id(self) -> str:
        return self.edge_id

    @property
    def src(self) -> str:
        return self.source_state

    @property
    def source(self) -> str:
        return self.source_state

    @property
    def dst(self) -> str:
        return self.target_state

    @property
    def target(self) -> str:
        return self.target_state

    def map_node(self, node: str) -> str:
        return self.morphism.get(str(node), str(node))

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_state": self.source_state,
            "target_state": self.target_state,
            "operation": self.operation,
            "morphism": self.morphism,
            "barrier_cost": self.barrier_cost,
            "metadata": self.metadata,
        }


# =============================================================================
# 2. Cellular Sheaf Process Graph
# =============================================================================

class ProcessGraph:
    r"""Cellular Sheaf with process-graph base space and structure-graph stalks (F19, F20).

    Base space: Process graph $B = (V_B, E_B)$.
    Stalks: Local structure graphs $\mathcal{F}(v)$ assigned to each state $v \in V_B$.
    Morphisms: Restriction maps $\mathcal{F}(e): \mathcal{F}(u) \to \mathcal{F}(v)$ assigned to each operation $e \in E_B$.
    """

    def __init__(
        self,
        states: dict[str, ProcessNode] | Sequence[ProcessNode] | None = None,
        operations: list[ProcessEdge] | dict[str, ProcessEdge] | None = None,
    ) -> None:
        self.nodes: dict[str, ProcessNode] = {}
        self.edges: dict[str, ProcessEdge] = {}

        if states is not None:
            if isinstance(states, dict):
                for k, v in states.items():
                    if isinstance(v, ProcessNode):
                        self.nodes[str(k)] = v
                    elif isinstance(v, dict):
                        self.nodes[str(k)] = ProcessNode(state_id=str(k), structure_stalk=v)
                    else:
                        raise TypeError(f"Invalid state entry for key '{k}': {type(v)}")
            elif isinstance(states, (list, tuple, set)):
                for s in states:
                    if isinstance(s, ProcessNode):
                        self.nodes[s.state_id] = s
                    else:
                        raise TypeError(f"Expected ProcessNode, got {type(s)}")

        if operations is not None:
            if isinstance(operations, dict):
                for k, e in operations.items():
                    if isinstance(e, ProcessEdge):
                        self.edges[str(k)] = e
                    else:
                        raise TypeError(f"Expected ProcessEdge, got {type(e)}")
            elif isinstance(operations, (list, tuple, set)):
                for e in operations:
                    if isinstance(e, ProcessEdge):
                        self.edges[e.edge_id] = e
                    else:
                        raise TypeError(f"Expected ProcessEdge, got {type(e)}")

    @property
    def states(self) -> dict[str, ProcessNode]:
        """Interface contract alias for self.nodes."""
        return self.nodes

    @property
    def operations(self) -> list[ProcessEdge]:
        """Interface contract alias returning list of operations."""
        return list(self.edges.values())

    def add_state(
        self,
        state_id: str,
        structure_stalk: dict[str, list[str]] | StructureStalk,
        metadata: dict[str, Any] | None = None,
    ) -> ProcessNode:
        """Adds or updates a state node in the base process graph."""
        if isinstance(structure_stalk, StructureStalk):
            stalk_dict = structure_stalk.to_dict()
        else:
            stalk_dict = dict(structure_stalk)
        node = ProcessNode(
            state_id=state_id,
            structure_stalk=stalk_dict,
            metadata=metadata or {},
        )
        self.nodes[state_id] = node
        return node

    def add_operation(
        self,
        edge_id: str,
        src: str,
        dst: str,
        operation: str,
        morphism: dict[str, str],
        barrier_cost: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> ProcessEdge:
        """Adds or updates an operation edge carrying a stalk morphism and barrier cost."""
        edge = ProcessEdge(
            edge_id=edge_id,
            source_state=src,
            target_state=dst,
            operation=operation,
            morphism=dict(morphism),
            barrier_cost=barrier_cost,
            metadata=metadata or {},
        )
        self.edges[edge_id] = edge
        return edge

    def compose_morphisms(self, edge_sequence: list[str]) -> dict[str, str]:
        """Composes morphisms along a directed path in the process graph (F19)."""
        if not edge_sequence:
            return {}
        first_id = str(edge_sequence[0])
        if first_id not in self.edges:
            raise KeyError(f"Edge '{first_id}' not found in process graph")
        curr_map = dict(self.edges[first_id].morphism)
        for e_id in edge_sequence[1:]:
            e_str = str(e_id)
            if e_str not in self.edges:
                raise KeyError(f"Edge '{e_str}' not found in process graph")
            next_morph = self.edges[e_str].morphism
            composed: dict[str, str] = {}
            for k, v in curr_map.items():
                if v in next_morph:
                    composed[k] = next_morph[v]
                else:
                    composed[k] = v
            curr_map = composed
        return curr_map

    def verify_loop_closure(
        self,
        path_a: list[str],
        path_b: list[str],
    ) -> CocycleResult:
        """Checks if converging operation sequences yield identical structure graph mappings (F20)."""
        return verify_loop_closure(self, path_a, path_b)

    def score_unfolding_path(
        self,
        path: list[str],
        cost_matrix: np.ndarray | None = None,
    ) -> float:
        """Computes cumulative barrier/cost score along walk from folded to unfolded state (F21)."""
        return score_unfolding_path(path, cost_matrix=cost_matrix, sheaf=self)

    def get_structure_graph(self, state_id: str) -> StructureStalk:
        """Retrieves the local structure graph stalk for a given state."""
        if state_id not in self.nodes:
            raise KeyError(f"State '{state_id}' not found in process graph")
        return self.nodes[state_id].structure_graph

    def to_networkx(self, multigraph: bool = True) -> nx.DiGraph | nx.MultiDiGraph:
        """Converts base process graph to a NetworkX MultiDiGraph (or DiGraph)."""
        g = nx.MultiDiGraph() if multigraph else nx.DiGraph()
        for s_id, node in self.nodes.items():
            g.add_node(s_id, structure_stalk=node.structure_stalk, **node.metadata)
        for e_id, edge in self.edges.items():
            if multigraph:
                g.add_edge(
                    edge.source_state,
                    edge.target_state,
                    key=edge.edge_id,
                    edge_id=edge.edge_id,
                    operation=edge.operation,
                    morphism=edge.morphism,
                    barrier_cost=edge.barrier_cost,
                    **edge.metadata,
                )
            else:
                g.add_edge(
                    edge.source_state,
                    edge.target_state,
                    edge_id=edge.edge_id,
                    operation=edge.operation,
                    morphism=edge.morphism,
                    barrier_cost=edge.barrier_cost,
                    **edge.metadata,
                )
        return g


# Compatibility Aliases
CellularSheaf = ProcessGraph
ReferenceCellularSheaf = ProcessGraph
SheafProcessNode = ProcessNode
SheafProcessEdge = ProcessEdge
