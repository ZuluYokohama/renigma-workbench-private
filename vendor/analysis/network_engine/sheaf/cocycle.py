"""Cocycle verification and loop-closure consistency engine (Feature 20)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class CocycleResult(tuple):
    """Result of loop-closure cocycle verification across converging operation paths (F20).

    Subclasses 2-tuple (is_consistent, cocycle_norm) for 100% backwards-compatibility
    with existing tests expecting:
        ok, cocycle = verify_loop_closure(...)
    while exposing rich structured properties:
        res.is_consistent: bool
        res.cocycle_norm: float
        res.discrepancy_subgraph: dict | None
    """
    is_consistent: bool
    cocycle_norm: float
    discrepancy_subgraph: Optional[Dict[str, Any]]

    def __new__(
        cls,
        is_consistent: bool,
        cocycle_norm: float,
        discrepancy_subgraph: Optional[Dict[str, Any]] = None,
    ) -> CocycleResult:
        inst = super().__new__(cls, (bool(is_consistent), float(cocycle_norm)))
        inst.is_consistent = bool(is_consistent)
        inst.cocycle_norm = float(cocycle_norm)
        inst.discrepancy_subgraph = discrepancy_subgraph
        return inst

    def as_tuple3(self) -> Tuple[bool, float, Optional[Dict[str, Any]]]:
        """Returns full 3-element tuple (is_consistent, cocycle_norm, discrepancy_subgraph)."""
        return (self.is_consistent, self.cocycle_norm, self.discrepancy_subgraph)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to standard dictionary."""
        return {
            "is_consistent": self.is_consistent,
            "cocycle_norm": self.cocycle_norm,
            "discrepancy_subgraph": self.discrepancy_subgraph,
        }

    def __repr__(self) -> str:
        return (
            f"CocycleResult(is_consistent={self.is_consistent}, "
            f"cocycle_norm={self.cocycle_norm:.4f}, "
            f"discrepancy_subgraph={self.discrepancy_subgraph})"
        )


def verify_loop_closure(
    arg1: Any,
    arg2: Any = None,
    arg3: Any = None,
    *,
    sheaf: Any = None,
) -> CocycleResult:
    """Verifies loop closure consistency across converging operation sequences (F20).

    Args:
        arg1: Sheaf instance or path_a (list of str).
        arg2: path_a or path_b (list of str).
        arg3: path_b (if arg1 is sheaf).
        sheaf: Optional keyword argument providing the sheaf instance.

    Returns:
        CocycleResult: 2-tuple subclass (is_consistent, cocycle_norm) with discrepancy_subgraph.
    """
    if arg3 is not None:
        target_sheaf = arg1
        path_a = list(arg2) if arg2 is not None else []
        path_b = list(arg3) if arg3 is not None else []
    elif sheaf is not None:
        target_sheaf = sheaf
        path_a = list(arg1) if arg1 is not None else []
        path_b = list(arg2) if arg2 is not None else []
    elif hasattr(arg1, "compose_morphisms") or hasattr(arg1, "edges"):
        target_sheaf = arg1
        path_a = list(arg2) if arg2 is not None else []
        path_b = []
    else:
        path_a = list(arg1) if arg1 is not None else []
        path_b = list(arg2) if arg2 is not None else []
        target_sheaf = None

    if not path_a and not path_b:
        return CocycleResult(True, 0.0, None)

    if target_sheaf is None:
        raise ValueError(
            "A process graph / sheaf instance must be provided via verify_loop_closure(sheaf, path_a, path_b) "
            "or verify_loop_closure(path_a, path_b, sheaf=sheaf)"
        )

    morph_a: Dict[str, str] = target_sheaf.compose_morphisms(path_a)
    morph_b: Dict[str, str] = target_sheaf.compose_morphisms(path_b)

    all_keys = sorted(list(set(morph_a.keys()).union(set(morph_b.keys()))))
    discrepant_keys: List[str] = []
    discrepancies_map: Dict[str, Tuple[Optional[str], Optional[str]]] = {}

    for k in all_keys:
        val_a = morph_a.get(k)
        val_b = morph_b.get(k)
        if val_a != val_b:
            discrepant_keys.append(k)
            discrepancies_map[k] = (val_a, val_b)

    discrepancy_count = len(discrepant_keys)
    denom = max(1, len(all_keys))
    cocycle_norm = float(discrepancy_count) / float(denom)
    is_consistent = (discrepancy_count == 0)

    discrepancy_subgraph: Optional[Dict[str, Any]] = None
    if not is_consistent:
        discrepancy_subgraph = {
            "nodes": discrepant_keys,
            "path_a_mapping": {k: morph_a.get(k) for k in discrepant_keys},
            "path_b_mapping": {k: morph_b.get(k) for k in discrepant_keys},
            "mismatched_pairs": discrepancies_map,
            "discrepancy_count": discrepancy_count,
            "total_evaluated": len(all_keys),
            "cocycle_norm": cocycle_norm,
            "path_a_length": len(path_a),
            "path_b_length": len(path_b),
        }

    return CocycleResult(is_consistent, cocycle_norm, discrepancy_subgraph)
