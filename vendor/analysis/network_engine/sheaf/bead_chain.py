"""Concrete toy bead-chain process graph with native and scrambled pathways (Feature 22)."""
from __future__ import annotations

from typing import List, Tuple
from network_engine.sheaf.base import ProcessGraph


def build_toy_bead_chain_sheaf() -> Tuple[ProcessGraph, List[str], List[str], List[str]]:
    """Builds the concrete toy bead chain process graph model with native and scrambled pathways (F22).

    Returns:
        Tuple[ProcessGraph, List[str], List[str], List[str]]:
            - sheaf: ProcessGraph with 4 states and 5 operations
            - path_a: ['e01', 'e13'] (native folding via fold element A then B)
            - path_b: ['e02', 'e23'] (native folding via fold element B then A)
            - path_scrambled: ['e02', 'e23_scrambled'] (negative control with permuted residue mapping)
    """
    sheaf = ProcessGraph()

    # 4 Base Process States with local structure stalks
    sheaf.add_state(
        "S0_unfolded",
        {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2"]},
    )
    sheaf.add_state(
        "S1_foldA",
        {"b1": ["b2", "b3"], "b2": ["b1", "b3"], "b3": ["b2", "b1"]},
    )
    sheaf.add_state(
        "S2_foldB",
        {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2", "b1"]},
    )
    sheaf.add_state(
        "S3_native",
        {"b1": ["b2", "b3"], "b2": ["b1", "b3"], "b3": ["b1", "b2"]},
    )

    # 5 Operations / Directed Edges carrying Stalk Morphisms and Barrier Costs
    sheaf.add_operation(
        "e01",
        "S0_unfolded",
        "S1_foldA",
        "fold_element_A",
        {"b1": "b1", "b2": "b2", "b3": "b3"},
        barrier_cost=2.0,
    )
    sheaf.add_operation(
        "e13",
        "S1_foldA",
        "S3_native",
        "fold_element_B",
        {"b1": "b1", "b2": "b2", "b3": "b3"},
        barrier_cost=3.0,
    )

    sheaf.add_operation(
        "e02",
        "S0_unfolded",
        "S2_foldB",
        "fold_element_B",
        {"b1": "b1", "b2": "b2", "b3": "b3"},
        barrier_cost=2.5,
    )
    sheaf.add_operation(
        "e23",
        "S2_foldB",
        "S3_native",
        "fold_element_A",
        {"b1": "b1", "b2": "b2", "b3": "b3"},
        barrier_cost=2.5,
    )

    # Scrambled negative control edge: permutes residue mapping b1 <-> b3
    sheaf.add_operation(
        "e23_scrambled",
        "S2_foldB",
        "S3_native",
        "scrambled_op",
        {"b1": "b3", "b2": "b2", "b3": "b1"},
        barrier_cost=9.9,
    )

    path_a = ["e01", "e13"]
    path_b = ["e02", "e23"]
    path_scrambled = ["e02", "e23_scrambled"]

    return sheaf, path_a, path_b, path_scrambled
