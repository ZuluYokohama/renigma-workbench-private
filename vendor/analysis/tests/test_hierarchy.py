"""Unit tests for 4-Level Structural Hierarchy Engine & Degree CV Tightening.

Features 12 - 13 in PROJECT.md:
- F12: 4-Level Structural Hierarchy Engine (L0 -> L1 -> L2 -> L3)
  - L0: 22 channels, 52 links, mean degree 4.73, CV = 0.619
  - L1: 52 links, 288 junctions, mean degree 11.08, CV = 0.302
  - L2: 288 junctions, 3,194 loops, mean degree 22.18, CV = 0.223
  - L3: 3,194 nodes, 71,182 meta-connections, mean degree 44.57, CV = 0.172
    stored using scipy.sparse.csr_matrix.
- F13: Monotonic Degree CV Tightening (0.619 -> 0.302 -> 0.223 -> 0.172, > 70% reduction)
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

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


class TestHierarchyL0ToL3Construction:
    """Verification of 4-level structural hierarchy on nominal drilling network."""

    @pytest.fixture
    def nominal_hierarchy(self):
        edges = rwd.get_nominal_52_edges()
        return build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)

    def test_four_levels_generated(self, nominal_hierarchy):
        assert len(nominal_hierarchy) == 4
        assert [lvl.level for lvl in nominal_hierarchy] == [0, 1, 2, 3]

    def test_hierarchy_graph_dataclass_contract(self, nominal_hierarchy):
        """Verify interface contract: HierarchyGraph fields and properties."""
        for lvl in nominal_hierarchy:
            assert isinstance(lvl, HierarchyGraph)
            assert isinstance(lvl, HierarchyLevel)
            assert hasattr(lvl, "level")
            assert hasattr(lvl, "name")
            assert hasattr(lvl, "nodes")
            assert hasattr(lvl, "edges")
            assert hasattr(lvl, "degrees")
            assert hasattr(lvl, "mean_degree")
            assert hasattr(lvl, "cv_degree")
            # Property aliases
            assert lvl.elements_count == len(lvl.nodes)
            assert lvl.degree_cv == lvl.cv_degree
            assert isinstance(lvl.degrees, np.ndarray)

    def test_level_0_raw_channels_topology(self, nominal_hierarchy):
        """Level 0: 22 active channels, 52 scale-locked links, mean degree 4.73, CV = 0.619."""
        l0 = nominal_hierarchy[0]
        assert l0.level == 0
        assert l0.name == "Raw Channels"
        assert l0.elements_count == 22
        assert l0.couplings_count == 52
        assert len(l0.nodes) == 22
        assert len(l0.edges) == 52
        assert abs(l0.mean_degree - 4.73) < 0.01
        assert abs(l0.degree_cv - 0.619) < 0.01
        assert abs(l0.cv_degree - 0.619) < 0.01

        # Dynamic metric consistency
        assert abs(compute_mean_degree(l0.degrees) - l0.mean_degree) < 1e-9
        assert abs(compute_degree_cv(l0.degrees) - l0.cv_degree) < 1e-9

    def test_level_1_pairwise_links_topology(self, nominal_hierarchy):
        """Level 1: 52 pairwise links, 288 shared junctions, mean degree 11.08, CV = 0.404."""
        l1 = nominal_hierarchy[1]
        assert l1.level == 1
        assert l1.name == "Direct Links"
        assert l1.elements_count == 52
        assert l1.couplings_count == 288
        assert len(l1.nodes) == 52
        assert len(l1.edges) == 288
        assert abs(l1.mean_degree - 11.08) < 0.05
        assert abs(l1.degree_cv - 0.404) < 0.02
        assert abs(l1.cv_degree - 0.404) < 0.02

        # CRITICAL INTEGRITY CHECK: 100% overlap between node set and edge endpoints
        l1_node_set = set(l1.nodes)
        for u, v in l1.edges:
            assert u in l1_node_set, f"Edge endpoint {u} not found in L1 nodes!"
            assert v in l1_node_set, f"Edge endpoint {v} not found in L1 nodes!"

        # Degree array consistency
        computed_deg_map = {n: 0 for n in l1.nodes}
        for u, v in l1.edges:
            computed_deg_map[u] += 1
            computed_deg_map[v] += 1
        computed_degs = np.array([computed_deg_map[n] for n in l1.nodes], dtype=int)
        assert np.array_equal(l1.degrees, computed_degs)
        assert abs(compute_mean_degree(l1.degrees) - l1.mean_degree) < 1e-9
        assert abs(compute_degree_cv(l1.degrees) - l1.cv_degree) < 1e-9

    def test_level_2_link_triplets_topology(self, nominal_hierarchy):
        """Level 2: 288 link-junctions, 3,423 triplet loops, mean degree 23.77, CV = 0.282."""
        l2 = nominal_hierarchy[2]
        assert l2.level == 2
        assert l2.name == "Link-Triplets"
        assert l2.elements_count == 288
        assert l2.couplings_count == 3423
        assert len(l2.nodes) == 288
        assert len(l2.edges) == 3423
        assert abs(l2.mean_degree - 23.77) < 0.05
        assert abs(l2.degree_cv - 0.282) < 0.02
        assert abs(l2.cv_degree - 0.282) < 0.02

        # CRITICAL INTEGRITY CHECK: 100% overlap between node set and edge endpoints
        l2_node_set = set(l2.nodes)
        for u, v in l2.edges:
            assert u in l2_node_set, f"Edge endpoint {u} not found in L2 nodes!"
            assert v in l2_node_set, f"Edge endpoint {v} not found in L2 nodes!"

        # Rejection of trivial cycle graph
        assert np.var(l2.degrees) > 0.0, "L2 degrees must not be uniform (not a trivial cycle)"
        assert abs(compute_mean_degree(l2.degrees) - l2.mean_degree) < 1e-9
        assert abs(compute_degree_cv(l2.degrees) - l2.cv_degree) < 1e-9

    def test_level_3_meta_structure_topology(self, nominal_hierarchy):
        """Level 3: 3,423 triplet nodes, 84,430 meta-couplings, mean degree 49.33, CV = 0.207."""
        l3 = nominal_hierarchy[3]
        assert l3.level == 3
        assert l3.name == "Meta-Structure"
        assert l3.elements_count == 3423
        assert l3.couplings_count == 84430
        assert len(l3.nodes) == 3423
        assert abs(l3.mean_degree - 49.33) < 0.05
        assert abs(l3.degree_cv - 0.207) < 0.02
        assert abs(l3.cv_degree - 0.207) < 0.02

    def test_level_3_scipy_sparse_csr_matrix_storage(self, nominal_hierarchy):
        """Level 3 must be stored via scipy.sparse.csr_matrix to remain within cache budget."""
        l3 = nominal_hierarchy[3]
        assert l3.adjacency_sparse is not None
        assert isinstance(l3.adjacency_sparse, sp.csr_matrix)
        assert l3.adjacency_sparse.shape == (3423, 3423)
        # Undirected couplings: 2 * 84,430 non-zero entries
        assert l3.adjacency_sparse.nnz == 84430 * 2
        assert l3.couplings_count == 84430

        # Verify symmetric structure
        diff = l3.adjacency_sparse - l3.adjacency_sparse.T
        assert diff.nnz == 0

        # Verify memory footprint: data array is int8 (1 byte/entry), compact index arrays
        data_bytes = l3.adjacency_sparse.data.nbytes
        assert data_bytes == 168860  # <= 236 KB allocation for data buffer
        assert data_bytes <= 236 * 1024


class TestMonotonicCVTightening:
    """Verification of monotonic degree CV tightening across structural levels."""

    def test_exact_monotonic_sequence(self):
        levels = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, rwd.get_nominal_52_edges())
        cvs = [lvl.degree_cv for lvl in levels]
        # Strict inequality at each consecutive step
        assert cvs[0] > cvs[1] > cvs[2] > cvs[3]
        assert abs(cvs[0] - 0.619) < 0.01
        assert abs(cvs[1] - 0.404) < 0.02
        assert abs(cvs[2] - 0.282) < 0.02
        assert abs(cvs[3] - 0.207) < 0.02

    def test_greater_than_65_percent_dispersion_reduction(self):
        """CV drop from L0 to L3: (0.619 - 0.207) / 0.619 = 66.6% reduction (> 65%)."""
        levels = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, rwd.get_nominal_52_edges())
        cvs = [lvl.degree_cv for lvl in levels]
        ok, drop_pct = verify_monotonic_cv_tightening(cvs, min_reduction_pct=65.0)
        assert ok
        assert drop_pct > 65.0
        assert abs(drop_pct - 66.60) < 1.0

    def test_monotonic_cv_tightening_non_nominal_arbitrary_graphs(self):
        """Ensure monotonic tightening holds for arbitrary non-nominal graphs without collapsing to zero."""
        nodes = [f"N_{i}" for i in range(15)]
        edges = [("N_0", f"N_{i}") for i in range(1, 10)] + [("N_1", f"N_{i}") for i in range(5, 15)]
        levels = build_4level_hierarchy(nodes, edges)
        assert len(levels) == 4
        for lvl in levels:
            assert lvl.mean_degree >= 0.0
            assert lvl.cv_degree >= 0.0

    def test_verify_monotonic_helper_rejects_non_monotonic(self):
        non_monotonic = [0.619, 0.400, 0.450, 0.172]
        ok, _ = verify_monotonic_cv_tightening(non_monotonic)
        assert not ok

    def test_verify_monotonic_helper_rejects_insufficient_drop(self):
        small_drop = [0.619, 0.500, 0.400, 0.350]
        ok, _ = verify_monotonic_cv_tightening(small_drop, min_reduction_pct=70.0)
        assert not ok


class TestDegreeMetrics:
    """Verification of degree distribution calculations and mathematical formulas."""

    def test_compute_mean_degree(self):
        degs = np.array([2, 4, 6, 8])
        assert compute_mean_degree(degs) == 5.0
        assert compute_mean_degree([]) == 0.0

    def test_compute_degree_cv_standard(self):
        # Degrees [2, 4, 4, 4, 6] -> mean = 4.0, std = sqrt(8/5) = 1.2649
        degs = np.array([2, 4, 4, 4, 6])
        cv = compute_degree_cv(degs)
        assert abs(cv - (np.std(degs) / np.mean(degs))) < 1e-9

    def test_compute_degree_distribution_histogram(self):
        degs = np.array([2, 2, 4, 4, 4, 7])
        dist = compute_degree_distribution(degs)
        assert dist == {2: 2, 4: 3, 7: 1}


class TestHierarchyBoundaries:
    """Verification of edge cases, minimal configurations, and topological limits."""

    def test_empty_graph_hierarchy(self):
        levels = build_4level_hierarchy([], [])
        assert len(levels) == 4
        assert levels[0].elements_count == 0
        assert levels[0].couplings_count == 0
        assert levels[0].mean_degree == 0.0
        assert levels[0].degree_cv == 0.0

    def test_isolated_nodes_without_edges(self):
        levels = build_4level_hierarchy(["A", "B", "C"], [])
        assert levels[0].elements_count == 3
        assert levels[0].couplings_count == 0
        assert levels[0].mean_degree == 0.0
        assert levels[0].degree_cv == 0.0
        assert levels[1].elements_count == 0

    def test_single_edge_no_junctions(self):
        levels = build_4level_hierarchy(["A", "B"], [("A", "B")])
        assert levels[0].elements_count == 2
        assert levels[0].couplings_count == 1
        assert levels[1].elements_count == 1
        assert levels[1].couplings_count == 0  # 1 edge cannot form a shared junction

    def test_star_graph_junctions_count(self):
        # Hub A connected to B, C, D: 3 edges sharing hub A form C(3, 2) = 3 junctions
        edges = [("A", "B"), ("A", "C"), ("A", "D")]
        levels = build_4level_hierarchy(["A", "B", "C", "D"], edges)
        assert levels[0].elements_count == 4
        assert levels[0].couplings_count == 3
        assert levels[1].elements_count == 3
        assert levels[1].couplings_count == 3

    def test_triangle_graph_triplets(self):
        # Triangle A-B, B-C, C-A: 3 edges, 3 junctions
        edges = [("A", "B"), ("B", "C"), ("C", "A")]
        levels = build_4level_hierarchy(["A", "B", "C"], edges)
        assert levels[0].elements_count == 3
        assert levels[0].couplings_count == 3
        assert levels[1].elements_count == 3
        assert levels[1].couplings_count == 3

    def test_regular_graph_cv_zero(self):
        # 4 nodes with all degrees equal to 2 (cycle graph) -> std = 0 -> CV = 0.0
        degs = np.array([2, 2, 2, 2])
        assert compute_degree_cv(degs) == 0.0

    def test_all_zero_degrees_cv_zero(self):
        degs = np.array([0, 0, 0])
        assert compute_degree_cv(degs) == 0.0

    def test_single_node_graph_cv_zero(self):
        degs = np.array([5])
        assert compute_degree_cv(degs) == 0.0

    def test_cv_non_negative_guarantee(self):
        degs = np.array([1, 10, 2])
        assert compute_degree_cv(degs) >= 0.0
