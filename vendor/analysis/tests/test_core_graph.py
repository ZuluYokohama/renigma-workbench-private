"""Unit tests for EquationGraph, typed ports, Check invariants, and topological operators."""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.core import (
    ALL_PORTS,
    AFFINITY,
    COMPLEX,
    DEFAULT_BOUNDARY_TYPES,
    DEFAULT_SINK_TYPE,
    EMBEDDING,
    ENSEMBLE,
    EquationGraph,
    InvariantViolationError,
    LAPLACIAN,
    Node,
    PARTITION,
    POINTS,
    PREDICTION,
    RELATION_MAP,
    TARGET,
    TRANSITION,
    assert_all_passed,
    betti_numbers,
    clique_complex,
    euler_characteristic,
    get_scanner_nodes,
    interlayer_persistence,
    scanner_graph,
)
from network_engine.core.checks import Check, check_causal_frame, check_entropy_identity, check_strictly_increasing
from network_engine.inbound import configure
from network_engine.synthetic import coupled_subsystems


def test_typed_ports_constants():
    """Verify all 11 typed ports are defined and unique."""
    expected = {
        "ensemble",
        "points",
        "target",
        "affinity",
        "laplacian",
        "transition",
        "embedding",
        "partition",
        "complex",
        "relation_map",
        "prediction",
    }
    assert set(ALL_PORTS) == expected
    assert ENSEMBLE == "ensemble"
    assert RELATION_MAP == "relation_map"
    assert PREDICTION == "prediction"


def test_check_invariant_framework():
    """Verify Check dataclass and assert_all_passed error raising."""
    c_pass = Check("test_pass", True, "ok", severity="error")
    c_warn = Check("test_warn", False, "warning detail", severity="warning")
    c_info = Check("test_info", False, "info detail", severity="info")
    c_fail = Check("test_fail", False, "critical failure", severity="error")

    # Should pass without raising (warnings/info do not trigger error)
    assert_all_passed([c_pass, c_warn, c_info])

    # Should raise InvariantViolationError when error-severity fails
    with pytest.raises(InvariantViolationError) as exc_info:
        assert_all_passed([c_pass, c_fail], context="UnitTest")
    assert "critical failure" in str(exc_info.value)
    assert exc_info.value.failed_checks == [c_fail]

    # Test serialization
    d = c_pass.as_dict()
    assert d["check"] == "test_pass"
    assert d["passed"] is True
    assert d["severity"] == "error"


def test_check_invariant_suite_helpers():
    """Verify check helper functions for causal indices and entropy identities."""
    # Strictly increasing index
    c1 = check_strictly_increasing(np.array([1.0, 2.0, 3.5]))
    assert c1.passed
    c2 = check_strictly_increasing(np.array([1.0, 2.0, 2.0]))
    assert not c2.passed

    # Causal frame check
    raw = np.array([0.0, 2.0, 4.0])
    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    pos = np.array([0, 0, 1, 1, 2])
    c3 = check_causal_frame(raw, grid, pos)
    assert c3.passed

    # Entropy identity check
    c4 = check_entropy_identity(1.5, 2.0, 2.0, 2.5)  # 2.0 + 2.0 - 2.5 = 1.5
    assert c4.passed
    c5 = check_entropy_identity(1.5, 2.0, 2.0, 2.0)  # gap = 0.5
    assert not c5.passed


def test_simplicial_topology_gf2():
    """Verify clique complex construction, Betti numbers, and Euler-Poincaré theorem."""
    # 5-cycle C_5: 5 vertices, 5 edges, no triangles -> beta_0 = 1, beta_1 = 1, chi = 0
    adj_c5 = np.zeros((5, 5), dtype=float)
    for i in range(5):
        j = (i + 1) % 5
        adj_c5[i, j] = adj_c5[j, i] = 1.0

    cx_c5 = clique_complex(adj_c5, max_dim=2)
    assert cx_c5.is_closed()
    assert cx_c5.count(0) == 5
    assert cx_c5.count(1) == 5
    assert cx_c5.count(2) == 0
    b_c5 = betti_numbers(cx_c5)
    assert b_c5[0] == 1
    assert b_c5[1] == 1
    assert euler_characteristic(cx_c5) == 5 - 5 == 0

    # Triangle C_3 filled: 3 vertices, 3 edges, 1 triangle -> beta_0 = 1, beta_1 = 0
    adj_c3 = np.ones((3, 3), dtype=float) - np.eye(3)
    cx_c3 = clique_complex(adj_c3, max_dim=2)
    assert cx_c3.count(2) == 1
    b_c3 = betti_numbers(cx_c3)
    assert b_c3[0] == 1
    assert b_c3[1] == 0
    assert euler_characteristic(cx_c3) == 3 - 3 + 1 == 1

    # Interlayer persistence between C_5 and C_5 (identical)
    r = interlayer_persistence(cx_c5, cx_c5, p=1)
    assert r["bars_spanning_A_to_B"] == 1
    assert r["Z_p"] == 1.0


def test_equation_graph_chains_lineage_and_non_dangling():
    """Verify DFS chains traversal enforces lineage coherence, cycle prevention, and non-dangling terms."""
    graph = scanner_graph()
    chains = graph.chains(max_len=6)
    assert len(chains) > 0

    # Every chain must start with an operator consuming 'ensemble' and end with sink 'relation_map'
    for c in chains:
        assert len(set(c)) == len(c), f"Cycle detected in chain {c}"
        first_node = graph.nodes[c[0]]
        last_node = graph.nodes[c[-1]]
        assert "ensemble" in first_node.inputs
        assert last_node.output == "relation_map"

    # Specific canonical topological chains must be present
    assert ("mi_affinity", "laplacian", "topological_map") in chains
    assert ("precision_partial", "laplacian", "topological_map") in chains
    assert ("geometry_affinity", "laplacian", "topological_map") in chains


def test_scanner_graph_summary_and_execution(synthetic_specs):
    """Verify summary metadata, mermaid diagram export, and end-to-end chain execution."""
    graph = scanner_graph()
    summ = graph.summary()
    assert summ["nodes"] >= 16
    assert summ["by_kind"]["operator"] >= 10
    assert summ["by_kind"]["policy"] >= 4

    mermaid = graph.to_mermaid()
    assert "flowchart LR" in mermaid
    assert "mi_affinity" in mermaid
    assert "topological_map" in mermaid


    # Run chain: inbound_network -> mi_affinity -> laplacian -> topological_map
    net = configure(synthetic_specs)
    state = {"_ctx": {"mask": net.calibration, "seed": 42, "trace": {}}, "ensemble": net}

    # Step 1: mi_affinity
    w, cs_w = graph.nodes["mi_affinity"].run(state)
    assert all(c.passed for c in cs_w)
    state["affinity"] = w

    # Step 2: laplacian
    lap, cs_l = graph.nodes["laplacian"].run(state)
    assert all(c.passed for c in cs_l)
    state["laplacian"] = lap

    # Step 3: topological_map
    rel_map, cs_t = graph.nodes["topological_map"].run(state)
    assert all(c.passed for c in cs_t)
    assert rel_map["sink"] == "topological_map"
    assert "affinity" in rel_map
    assert "partition" in rel_map
    assert "betti" in rel_map
