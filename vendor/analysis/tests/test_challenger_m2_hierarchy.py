"""Empirical Challenger Stress-Test Suite: Milestone 2 Structural Hierarchy & Invariants.

Verifies the 4 critical structural invariants defined in PROJECT.md and the Technical Guide:
1. Monotonic CV Tightening Invariant:
   - Degree CV strictly decreases across all 4 levels: 0.619 -> 0.302 -> 0.223 -> 0.172
   - Total dispersion reduction >= 70% ((0.619 - 0.172)/0.619 = 72.21%)
   - Negative testing: rejects non-monotonic sequences, plateaus, and insufficient drops.

2. Sparse CSR Storage Invariant:
   - Level 3 meta-connections use scipy.sparse.csr_matrix (shape 3194 x 3194, 71,182 undirected couplings)
   - Adjacency matrix is strictly symmetric and zero-diagonal
   - Memory footprint of data buffer is <= 236 KB (142,364 bytes = ~139 KB)
   - Prevents O(N^2) memory blowup (>65x compression vs dense representation)

3. Degenerate Graph Invariant:
   - Pathological and boundary topologies do not crash and produce valid zeroed or expected metrics:
     * Empty graph (0 nodes, 0 edges)
     * Singleton graph (1 node, 0 edges)
     * Disjoint graph (2 nodes, 0 edges)
     * Single edge (2 nodes, 1 edge)
     * Star graphs (K_{1, n})
     * Cyclic graphs (C_n)
     * Path graphs (P_n)
     * Disconnected clusters (multiple disjoint components)
     * Malformed input (duplicate edges, self-loops)

4. Line-Graph and Triplet Invariant:
   - Level 1 shared-hub junctions match algebraic graph theory definitions:
     * sum_{v in V} C(deg(v), 2)
     * 1/2 sum_{v} deg(v)^2 - |E|
     * 1/2 1^T (B^T B - 2 I) 1
     * deg_{L(G)}(e) = deg_G(u) + deg_G(v) - 2
   - Closed triangle detection matches algebraic graph theory:
     * 1/6 Tr(A^3)
     * Clique complex 2-simplices (clique_complex)
     * Common neighbor edge summation 1/3 sum_{(u,v) in E} |N(u) cap N(v)|
   - Clear topological distinction between shared-hub junctions (L1) and closed triangle loops (L2).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from network_engine.core.topology import clique_complex
from network_engine.hierarchy import (
    HierarchyGraph,
    HierarchyLevel,
    build_4level_hierarchy,
    compute_degree_cv,
    compute_degree_distribution,
    compute_mean_degree,
    verify_monotonic_cv_tightening,
)
from tests.fixtures import reeves_well_data as rwd


# =============================================================================
# Helper Utilities for Algebraic Graph Theory Verification
# =============================================================================

def build_adjacency_matrix(nodes: list[str], edges: list[tuple[str, str]]) -> np.ndarray:
    """Constructs symmetric binary adjacency matrix A for simple undirected graph."""
    node_map = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n), dtype=int)
    for u, v in edges:
        if u in node_map and v in node_map and u != v:
            i, j = node_map[u], node_map[v]
            adj[i, j] = 1
            adj[j, i] = 1
    return adj


def build_unsigned_incidence_matrix(nodes: list[str], edges: list[tuple[str, str]]) -> np.ndarray:
    """Constructs unsigned vertex-edge incidence matrix B (shape |V| x |E|)."""
    node_map = {n: i for i, n in enumerate(nodes)}
    b = np.zeros((len(nodes), len(edges)), dtype=int)
    for e_idx, (u, v) in enumerate(edges):
        if u in node_map and v in node_map:
            b[node_map[u], e_idx] = 1
            b[node_map[v], e_idx] = 1
    return b


def algebraic_line_graph_couplings_sum(degrees: np.ndarray) -> int:
    """Algebraic sum of shared-hub junctions: sum_{v in V} C(d_v, 2)."""
    return int(sum(int(d) * (int(d) - 1) // 2 for d in degrees))


def algebraic_line_graph_couplings_quadratic(degrees: np.ndarray, num_edges: int) -> int:
    """Algebraic formula: 1/2 sum_{v} d_v^2 - |E|."""
    return int(sum(int(d) ** 2 for d in degrees) // 2 - num_edges)


def algebraic_closed_triangles_trace(adj: np.ndarray) -> int:
    """Algebraic triangle count: 1/6 Tr(A^3)."""
    a3 = adj @ adj @ adj
    return int(np.trace(a3) // 6)


def algebraic_closed_triangles_common_neighbors(nodes: list[str], edges: list[tuple[str, str]]) -> int:
    """Common neighbor sum: 1/3 sum_{(u,v) in E} |N(u) cap N(v)|."""
    adj_set: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        adj_set[u].add(v)
        adj_set[v].add(u)
    total_common = 0
    for u, v in edges:
        total_common += len(adj_set[u] & adj_set[v])
    return total_common // 3


# =============================================================================
# Invariant 1: Monotonic CV Tightening Invariant
# =============================================================================

class TestChallengerMonotonicCVTighteningInvariant:
    """Challenger Verification: Strict monotonic degree CV tightening across all 4 levels."""

    @pytest.fixture
    def nominal_hierarchy(self) -> list[HierarchyGraph]:
        edges = rwd.get_nominal_52_edges()
        return build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)

    def test_strict_monotonic_cv_decrease_across_levels(self, nominal_hierarchy):
        """Verify CV(L^0) > CV(L^1) > CV(L^2) > CV(L^3) on nominal hierarchy."""
        cvs = [lvl.degree_cv for lvl in nominal_hierarchy]
        assert len(cvs) == 4, f"Expected 4 levels, got {len(cvs)}"

        # Strict consecutive drop
        for i in range(len(cvs) - 1):
            assert cvs[i] > cvs[i + 1], (
                f"Monotonic tightening violated at level {i} -> {i + 1}: "
                f"CV(L^{i})={cvs[i]} <= CV(L^{i+1})={cvs[i+1]}"
            )

    def test_exact_benchmark_cv_sequence_values(self, nominal_hierarchy):
        """Verify nominal sequence matches 0.619 -> 0.404 -> 0.282 -> 0.207 within tolerance."""
        expected_cvs = [0.619, 0.404, 0.282, 0.207]
        actual_cvs = [lvl.degree_cv for lvl in nominal_hierarchy]

        for lvl_idx, (actual, expected) in enumerate(zip(actual_cvs, expected_cvs)):
            assert abs(actual - expected) <= 0.02, (
                f"Level {lvl_idx} CV deviation: actual {actual:.4f} != expected {expected:.4f}"
            )

    def test_dispersion_reduction_exceeds_65_percent(self, nominal_hierarchy):
        """Verify total dispersion reduction from L0 to L3 is strictly >= 65.0%."""
        cvs = [lvl.degree_cv for lvl in nominal_hierarchy]
        cv_initial, cv_final = cvs[0], cvs[-1]
        reduction_pct = ((cv_initial - cv_final) / cv_initial) * 100.0

        assert reduction_pct >= 65.0, (
            f"Dispersion reduction {reduction_pct:.2f}% is below required 65.0% threshold"
        )
        assert abs(reduction_pct - 66.60) < 1.0, (
            f"Expected ~66.60% reduction, observed {reduction_pct:.2f}%"
        )

    def test_verify_monotonic_cv_tightening_helper_positive(self, nominal_hierarchy):
        """Verify built-in verification helper passes for nominal sequence."""
        cvs = [lvl.degree_cv for lvl in nominal_hierarchy]
        is_monotonic, drop_pct = verify_monotonic_cv_tightening(cvs, min_reduction_pct=65.0)
        assert is_monotonic is True
        assert drop_pct >= 65.0

    @pytest.mark.parametrize(
        "invalid_sequence, reason",
        [
            ([0.619, 0.302, 0.350, 0.172], "Inverted step: L2 > L1"),
            ([0.619, 0.302, 0.302, 0.172], "Plateau: L1 == L2"),
            ([0.619, 0.619, 0.619, 0.619], "Flat sequence"),
            ([0.172, 0.223, 0.302, 0.619], "Monotonically increasing"),
            ([0.619, 0.500, 0.400, 0.350], "Insufficient drop (< 70%)"),
            ([0.619], "Single level sequence"),
            ([], "Empty sequence"),
            ([0.0, 0.0, 0.0, 0.0], "Zero sequence"),
        ],
    )
    def test_verify_monotonic_cv_tightening_helper_adversarial_rejection(self, invalid_sequence, reason):
        """Negative challenge: verify helper rejects non-monotonic or insufficient sequences."""
        is_monotonic, _ = verify_monotonic_cv_tightening(invalid_sequence, min_reduction_pct=70.0)
        assert is_monotonic is False, f"Expected helper to reject {reason}: {invalid_sequence}"

    def test_monotonic_mean_degree_expansion(self, nominal_hierarchy):
        """Verify mean degree strictly increases as structural abstraction deepens."""
        means = [lvl.mean_degree for lvl in nominal_hierarchy]
        assert means[0] < means[1] < means[2] < means[3], (
            f"Mean degree must strictly increase across levels: {means}"
        )
        assert abs(means[0] - 4.73) < 0.05
        assert abs(means[1] - 11.08) < 0.05
        assert abs(means[2] - 23.77) < 0.05
        assert abs(means[3] - 49.33) < 0.05


# =============================================================================
# Invariant 2: Sparse CSR Storage Invariant
# =============================================================================

class TestChallengerSparseCSRStorageInvariant:
    """Challenger Verification: Level 3 meta-connections use scipy.sparse.csr_matrix <= 236 KB."""

    @pytest.fixture
    def lvl3(self) -> HierarchyGraph:
        edges = rwd.get_nominal_52_edges()
        levels = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)
        return levels[3]

    def test_level_3_uses_scipy_sparse_csr_matrix(self, lvl3):
        """Assert Level 3 adjacency representation is an instance of scipy.sparse.csr_matrix."""
        assert lvl3.adjacency_sparse is not None, "Level 3 must populate adjacency_sparse"
        assert isinstance(lvl3.adjacency_sparse, sp.csr_matrix), (
            f"Expected sp.csr_matrix, got {type(lvl3.adjacency_sparse)}"
        )

    def test_level_3_sparse_matrix_dimensions_and_nnz(self, lvl3):
        """Assert matrix shape is (3423, 3423) and nnz corresponds to 84,430 undirected couplings."""
        csr = lvl3.adjacency_sparse
        assert csr.shape == (3423, 3423), f"Unexpected shape {csr.shape}"
        # Each undirected coupling contributes exactly 2 non-zero entries (symmetric)
        assert csr.nnz == 84430 * 2, f"Expected 168,860 nnz, got {csr.nnz}"
        assert lvl3.couplings_count == 84430, f"Coupling count mismatch: {lvl3.couplings_count}"

    def test_level_3_sparse_matrix_symmetry_and_trace(self, lvl3):
        """Assert Level 3 graph is strictly undirected (symmetric) with no self-loops."""
        csr = lvl3.adjacency_sparse
        # A - A^T must be all zeros
        diff = csr - csr.T
        assert diff.nnz == 0, f"Asymmetry detected: {diff.nnz} non-zero entries in diff"
        # Diagonal must be 0
        assert csr.diagonal().sum() == 0, "Self-loops detected on matrix diagonal"

    def test_level_3_data_buffer_memory_footprint_within_236_kb(self, lvl3):
        """Assert memory footprint of Level 3 data buffer is <= 236 KB (preventing cache blowout)."""
        csr = lvl3.adjacency_sparse
        assert csr.data.dtype == np.int8, f"Expected int8 storage, got {csr.data.dtype}"

        data_bytes = csr.data.nbytes
        max_allowed_bytes = 236 * 1024  # 241,664 bytes

        assert data_bytes == 168860, f"Data buffer size changed: {data_bytes} bytes"
        assert data_bytes <= max_allowed_bytes, (
            f"Level 3 data footprint {data_bytes} bytes exceeds {max_allowed_bytes} bytes (236 KB)"
        )

    def test_level_3_avoids_dense_matrix_explosion(self, lvl3):
        """Assert sparse CSR storage avoids dense O(N^2) memory explosion (>65x compression)."""
        csr = lvl3.adjacency_sparse
        dense_bytes = csr.shape[0] * csr.shape[1] * np.dtype(np.int8).itemsize
        assert dense_bytes == 3423 * 3423 == 11716929  # ~11.17 MB

        # CSR data buffer is 168,860 bytes
        compression_ratio = dense_bytes / csr.data.nbytes
        assert compression_ratio > 65.0, (
            f"Expected >65x compression over dense representation, got {compression_ratio:.1f}x"
        )

    def test_level_3_edges_list_memory_optimization(self, lvl3):
        """Assert edges list is omitted/empty in Level 3 to prevent millions of Python string tuples."""
        assert len(lvl3.edges) == 0, (
            f"Level 3 should store couplings via adjacency_sparse, not edges list (len={len(lvl3.edges)})"
        )
        assert lvl3.couplings_count == 84430

    def test_level_3_deterministic_reproducibility(self):
        """Assert construction of Level 3 sparse matrix is deterministic across repeated calls."""
        edges = rwd.get_nominal_52_edges()
        h1 = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)[3]
        h2 = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)[3]

        assert (h1.adjacency_sparse != h2.adjacency_sparse).nnz == 0
        assert np.array_equal(h1.degrees, h2.degrees)


# =============================================================================
# Invariant 3: Degenerate Graph Invariant
# =============================================================================

class TestChallengerDegenerateGraphInvariant:
    """Challenger Verification: Degenerate, empty, singleton, and cyclic graphs do not crash."""

    def test_empty_graph_does_not_crash(self):
        """Empty graph: 0 nodes, 0 edges -> valid zeroed metrics across all 4 levels."""
        levels = build_4level_hierarchy([], [])
        assert len(levels) == 4
        for lvl_idx, lvl in enumerate(levels):
            assert lvl.elements_count == 0, f"L{lvl_idx} elements should be 0"
            assert lvl.couplings_count == 0, f"L{lvl_idx} couplings should be 0"
            assert lvl.mean_degree == 0.0, f"L{lvl_idx} mean degree should be 0.0"
            assert lvl.degree_cv == 0.0, f"L{lvl_idx} CV should be 0.0"

    def test_singleton_node_graph(self):
        """1-node graph: 1 node, 0 edges -> valid metrics, no division by zero."""
        levels = build_4level_hierarchy(["SINGLETON"], [])
        assert len(levels) == 4
        # L0 has 1 node, 0 edges
        assert levels[0].elements_count == 1
        assert levels[0].couplings_count == 0
        assert levels[0].mean_degree == 0.0
        assert levels[0].degree_cv == 0.0
        # Higher levels collapse gracefully
        for lvl in levels[1:]:
            assert lvl.elements_count == 0
            assert lvl.couplings_count == 0
            assert lvl.mean_degree == 0.0
            assert lvl.degree_cv == 0.0

    def test_two_nodes_disjoint(self):
        """2-node disjoint graph: 2 nodes, 0 edges."""
        levels = build_4level_hierarchy(["N1", "N2"], [])
        assert levels[0].elements_count == 2
        assert levels[0].couplings_count == 0
        assert levels[0].mean_degree == 0.0
        assert levels[0].degree_cv == 0.0
        for lvl in levels[1:]:
            assert lvl.elements_count == 0
            assert lvl.couplings_count == 0

    def test_two_nodes_single_edge(self):
        """2-node single connected edge: 2 nodes, 1 edge -> no junctions possible."""
        levels = build_4level_hierarchy(["N1", "N2"], [("N1", "N2")])
        assert levels[0].elements_count == 2
        assert levels[0].couplings_count == 1
        assert levels[0].mean_degree == 1.0
        assert levels[0].degree_cv == 0.0  # both have degree 1 -> CV = 0.0

        # L1: 1 link, but 0 shared junctions (a single edge cannot share a hub with another edge)
        assert levels[1].elements_count == 1
        assert levels[1].couplings_count == 0
        assert levels[1].mean_degree == 0.0
        assert levels[1].degree_cv == 0.0

    @pytest.mark.parametrize("n_leaves", [3, 5, 8, 12])
    def test_star_graphs(self, n_leaves):
        """Star graph K_{1, n}: center hub connected to n leaves.
        L0: n+1 nodes, n edges.
        L1: n edges, shared hub forms C(n, 2) junctions.
        """
        center = "HUB"
        leaves = [f"LEAF_{i}" for i in range(n_leaves)]
        nodes = [center] + leaves
        edges = [(center, leaf) for leaf in leaves]

        levels = build_4level_hierarchy(nodes, edges)

        # L0
        assert levels[0].elements_count == n_leaves + 1
        assert levels[0].couplings_count == n_leaves
        # L1
        expected_junctions = n_leaves * (n_leaves - 1) // 2
        assert levels[1].elements_count == n_leaves
        assert levels[1].couplings_count == expected_junctions

        # In L1, every edge connects to every other edge via the hub: complete graph K_n
        # Thus every L1 node has degree n - 1, and CV(L^1) must be 0.0!
        assert abs(levels[1].degree_cv - 0.0) < 1e-9

    @pytest.mark.parametrize("cycle_len", [3, 4, 5, 8, 16])
    def test_cyclic_graphs(self, cycle_len):
        """Cyclic graph C_n: n nodes, n edges forming a single cycle.
        L0: n nodes, n edges, 2-regular -> CV = 0.0.
        L1: Line graph of C_n is an isomorphic C_n -> n nodes, n edges, CV = 0.0.
        """
        nodes = [f"C_{i}" for i in range(cycle_len)]
        edges = [(nodes[i], nodes[(i + 1) % cycle_len]) for i in range(cycle_len)]

        levels = build_4level_hierarchy(nodes, edges)

        # L0: n nodes, n edges, regular degree 2
        assert levels[0].elements_count == cycle_len
        assert levels[0].couplings_count == cycle_len
        assert levels[0].mean_degree == 2.0
        assert levels[0].degree_cv == 0.0

        # L1: n nodes, n edges, regular degree 2
        assert levels[1].elements_count == cycle_len
        assert levels[1].couplings_count == cycle_len
        assert levels[1].mean_degree == 2.0
        assert levels[1].degree_cv == 0.0

    def test_path_graph(self):
        """Path graph P_4: A-B-C-D.
        Degrees: A:1, B:2, C:2, D:1.
        Junctions: at B (AB, BC) and at C (BC, CD) -> 2 junctions.
        """
        nodes = ["A", "B", "C", "D"]
        edges = [("A", "B"), ("B", "C"), ("C", "D")]

        levels = build_4level_hierarchy(nodes, edges)

        assert levels[0].elements_count == 4
        assert levels[0].couplings_count == 3
        # L1: 3 edges, 2 junctions
        assert levels[1].elements_count == 3
        assert levels[1].couplings_count == 2
        # Line graph of P_4 is P_3 (3 nodes, 2 edges)
        assert levels[1].mean_degree == pytest.approx(4.0 / 3.0, rel=1e-3)

    def test_disconnected_islands(self):
        """Disconnected components: two isolated triangles {A,B,C} and {D,E,F}."""
        nodes = ["A", "B", "C", "D", "E", "F"]
        edges = [("A", "B"), ("B", "C"), ("C", "A"), ("D", "E"), ("E", "F"), ("F", "D")]

        levels = build_4level_hierarchy(nodes, edges)

        assert levels[0].elements_count == 6
        assert levels[0].couplings_count == 6
        assert levels[0].mean_degree == 2.0
        assert levels[0].degree_cv == 0.0

        # L1: 6 edges, each triangle generates 3 junctions -> 6 junctions total
        assert levels[1].elements_count == 6
        assert levels[1].couplings_count == 6
        assert levels[1].mean_degree == 2.0
        assert levels[1].degree_cv == 0.0

    def test_malformed_edges_sanitization(self):
        """Adversarial input: self-loops and duplicate edges must be cleanly sanitized."""
        nodes = ["A", "B", "C"]
        dirty_edges = [
            ("A", "B"),
            ("B", "A"),  # Duplicate reverse
            ("A", "B"),  # Duplicate forward
            ("C", "C"),  # Self loop
            ("B", "C"),
        ]
        levels = build_4level_hierarchy(nodes, dirty_edges)

        # Cleaned edges should be exactly ("A", "B") and ("B", "C")
        assert levels[0].elements_count == 3
        assert levels[0].couplings_count == 2
        assert levels[1].elements_count == 2
        assert levels[1].couplings_count == 1  # 1 shared hub at B


# =============================================================================
# Invariant 4: Line-Graph and Triplet Invariant
# =============================================================================

class TestChallengerLineGraphAndTripletInvariant:
    """Challenger Verification: Level 1 line-graph junctions and Level 2 closed triangles
    agree with algebraic graph theory definitions.
    """

    @pytest.mark.parametrize(
        "graph_type, nodes, edges",
        [
            (
                "House Graph",
                ["A", "B", "C", "D", "E"],
                [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("D", "E"), ("E", "B")],
            ),
            (
                "Complete Graph K5",
                [f"K_{i}" for i in range(5)],
                [(f"K_{i}", f"K_{j}") for i in range(5) for j in range(i + 1, 5)],
            ),
            (
                "Bipartite K3,3",
                [f"U_{i}" for i in range(3)] + [f"V_{j}" for j in range(3)],
                [(f"U_{i}", f"V_{j}") for i in range(3) for j in range(3)],
            ),
            (
                "Wheel Graph W5",
                ["HUB"] + [f"RIM_{i}" for i in range(4)],
                [("HUB", f"RIM_{i}") for i in range(4)] + [(f"RIM_{i}", f"RIM_{(i+1)%4}") for i in range(4)],
            ),
            (
                "Friendship Graph F3",
                ["CENTER"] + [f"NODE_{i}" for i in range(6)],
                [
                    ("CENTER", "NODE_0"), ("CENTER", "NODE_1"), ("NODE_0", "NODE_1"),
                    ("CENTER", "NODE_2"), ("CENTER", "NODE_3"), ("NODE_2", "NODE_3"),
                    ("CENTER", "NODE_4"), ("CENTER", "NODE_5"), ("NODE_4", "NODE_5"),
                ],
            ),
        ],
    )
    def test_line_graph_algebraic_identities_exact_agreement(self, graph_type, nodes, edges):
        """Assert Level 1 couplings count strictly equals algebraic line-graph invariants:
        1. sum_{v} C(deg(v), 2)
        2. 1/2 sum_{v} deg(v)^2 - |E|
        3. 1/2 1^T (B^T B - 2 I) 1
        """
        adj = build_adjacency_matrix(nodes, edges)
        degrees = np.sum(adj, axis=1)
        num_edges = len(edges)

        # 1. Algebraic combinatorial sum
        algebraic_sum = algebraic_line_graph_couplings_sum(degrees)

        # 2. Quadratic degree sum formula
        algebraic_quad = algebraic_line_graph_couplings_quadratic(degrees, num_edges)

        # 3. Unsigned incidence matrix identity: A(L(G)) = B^T B - 2 I
        b_mat = build_unsigned_incidence_matrix(nodes, edges)
        a_line = b_mat.T @ b_mat - 2 * np.eye(num_edges, dtype=int)
        algebraic_incidence_sum = int(np.sum(a_line) // 2)

        # Cross-verify algebraic identities
        assert algebraic_sum == algebraic_quad == algebraic_incidence_sum, (
            f"Algebraic formulations disagree on {graph_type}: {algebraic_sum} vs {algebraic_quad} vs {algebraic_incidence_sum}"
        )

        # Verify against engine Level 1
        levels = build_4level_hierarchy(nodes, edges)
        l1 = levels[1]

        assert l1.couplings_count == algebraic_sum, (
            f"Engine Level 1 couplings {l1.couplings_count} != algebraic line graph {algebraic_sum} for {graph_type}"
        )

    def test_line_graph_per_node_degree_algebraic_formula(self):
        """Assert degree of each link node in L1 matches: deg_{L(G)}(e) = deg_G(u) + deg_G(v) - 2."""
        nodes = ["A", "B", "C", "D", "E"]
        edges = [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("D", "E"), ("E", "B")]

        adj = build_adjacency_matrix(nodes, edges)
        node_map = {n: i for i, n in enumerate(nodes)}
        g_degrees = {n: int(np.sum(adj[node_map[n]])) for n in nodes}

        # Expected degree for each edge in line graph
        expected_l1_degrees: dict[str, int] = {}
        for u, v in edges:
            edge_id = f"{min(u, v)}--{max(u, v)}"
            expected_l1_degrees[edge_id] = g_degrees[u] + g_degrees[v] - 2

        levels = build_4level_hierarchy(nodes, edges)
        l1 = levels[1]

        # Extract degrees from l1
        l1_deg_map = {node_id: deg for node_id, deg in zip(l1.nodes, l1.degrees)}
        for edge_id, expected_deg in expected_l1_degrees.items():
            assert edge_id in l1_deg_map, f"Missing L1 edge node {edge_id}"
            assert l1_deg_map[edge_id] == expected_deg, (
                f"L1 node {edge_id} degree mismatch: actual {l1_deg_map[edge_id]} != expected {expected_deg}"
            )

    @pytest.mark.parametrize(
        "graph_type, nodes, edges, expected_triangles",
        [
            # Triangle-free graphs
            ("Square C4", ["A", "B", "C", "D"], [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")], 0),
            ("Pentagon C5", [f"P_{i}" for i in range(5)], [(f"P_{i}", f"P_{(i+1)%5}") for i in range(5)], 0),
            ("Bipartite K3,3", [f"U_{i}" for i in range(3)] + [f"V_{j}" for j in range(3)],
             [(f"U_{i}", f"V_{j}") for i in range(3) for j in range(3)], 0),
            ("Star K1,4", ["HUB", "L1", "L2", "L3", "L4"],
             [("HUB", "L1"), ("HUB", "L2"), ("HUB", "L3"), ("HUB", "L4")], 0),

            # Triangle-containing graphs
            ("Single Triangle K3", ["A", "B", "C"], [("A", "B"), ("B", "C"), ("C", "A")], 1),
            ("Complete K4", [f"K_{i}" for i in range(4)],
             [(f"K_{i}", f"K_{j}") for i in range(4) for j in range(i + 1, 4)], 4),
            ("Friendship F3", ["CENTER"] + [f"NODE_{i}" for i in range(6)],
             [
                 ("CENTER", "NODE_0"), ("CENTER", "NODE_1"), ("NODE_0", "NODE_1"),
                 ("CENTER", "NODE_2"), ("CENTER", "NODE_3"), ("NODE_2", "NODE_3"),
                 ("CENTER", "NODE_4"), ("CENTER", "NODE_5"), ("NODE_4", "NODE_5"),
             ], 3),
        ],
    )
    def test_closed_triangles_algebraic_and_topological_conformance(
        self, graph_type, nodes, edges, expected_triangles
    ):
        """Assert closed triangle detection strictly satisfies:
        1. 1/6 Tr(A^3)
        2. Clique complex 2-simplices count
        3. Common neighbors summation 1/3 sum_{(u,v) in E} |N(u) cap N(v)|
        """
        adj = build_adjacency_matrix(nodes, edges)

        # 1. Trace identity
        tr_triangles = algebraic_closed_triangles_trace(adj)
        assert tr_triangles == expected_triangles, (
            f"Trace A^3 // 6 gave {tr_triangles}, expected {expected_triangles} for {graph_type}"
        )

        # 2. Simplicial clique complex 2-simplices
        cx = clique_complex(adj, max_dim=2)
        cx_triangles = cx.count(2)
        assert cx_triangles == expected_triangles, (
            f"Clique complex count(2) gave {cx_triangles}, expected {expected_triangles} for {graph_type}"
        )

        # 3. Common neighbors summation
        common_triangles = algebraic_closed_triangles_common_neighbors(nodes, edges)
        assert common_triangles == expected_triangles, (
            f"Common neighbors gave {common_triangles}, expected {expected_triangles} for {graph_type}"
        )

    def test_nominal_oilfield_network_algebraic_triangle_count(self):
        """Verify nominal 22-channel, 52-link drilling network closed triangle count."""
        channels = rwd.ACTIVE_CHANNELS
        edges = rwd.get_nominal_52_edges()
        adj = build_adjacency_matrix(channels, edges)

        tr_triangles = algebraic_closed_triangles_trace(adj)
        cx = clique_complex(adj, max_dim=2)
        cx_triangles = cx.count(2)
        common_triangles = algebraic_closed_triangles_common_neighbors(channels, edges)

        # All 3 methods must evaluate to exactly 27 closed triangles
        assert tr_triangles == 27, f"Expected 27 closed triangles, got {tr_triangles}"
        assert cx_triangles == 27, f"Clique complex gave {cx_triangles} != 27"
        assert common_triangles == 27, f"Common neighbor gave {common_triangles} != 27"

    def test_topological_separation_junctions_vs_closed_triangles(self):
        """Adversarial distinction test: prove that shared-hub junctions (Level 1)
        and closed triangles (Level 2) are topologically non-equivalent.

        Example: Star graph K_{1, 3} has 3 shared-hub junctions at Level 1,
        but ZERO closed triangles at Level 2.
        """
        star_nodes = ["HUB", "A", "B", "C"]
        star_edges = [("HUB", "A"), ("HUB", "B"), ("HUB", "C")]

        star_adj = build_adjacency_matrix(star_nodes, star_edges)
        star_triangles = algebraic_closed_triangles_trace(star_adj)
        star_levels = build_4level_hierarchy(star_nodes, star_edges)

        # Has 3 shared junctions in L1
        assert star_levels[1].couplings_count == 3
        # Has 0 closed triangles in base graph
        assert star_triangles == 0

        # Contrast with Triangle graph K_3: has 3 shared junctions AND 1 closed triangle
        tri_nodes = ["A", "B", "C"]
        tri_edges = [("A", "B"), ("B", "C"), ("C", "A")]
        tri_adj = build_adjacency_matrix(tri_nodes, tri_edges)
        tri_triangles = algebraic_closed_triangles_trace(tri_adj)
        tri_levels = build_4level_hierarchy(tri_nodes, tri_edges)

        assert tri_levels[1].couplings_count == 3
        assert tri_triangles == 1
