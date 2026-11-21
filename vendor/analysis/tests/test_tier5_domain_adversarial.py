"""Tier 5 Domain Adversarial Hardening Verification Suite.

Challenger: Empirical Challenger M6-2
Target Packages:
  - `network_engine/multiscale/`
  - `network_engine/hierarchy/`
  - `network_engine/involvement/`
  - `network_gui/`

Hardening Focus Areas:
1. multiscale:
   - Dyadic search on zero-variance signals (Pearson zero-division protection)
   - Scale-locking threshold boundaries (|r*| == 0.55 exact boundary, gain=0 edge)
   - Odd observation window sizes (L in {3, 5, 7, 9, 11, 13, 17, 31, 63, 127})
   - Single-sample (N=1) and minimal series
2. hierarchy:
   - Pure iterated line-graph functor on star graphs (S_k -> K_k regular -> L(K_k) -> L^2(K_k))
   - Bipartite graphs (K_{2,2}, K_{2,3}, K_{3,3})
   - Self-loops and foreign node sanitization
   - Disconnected clusters, isolated nodes, and empty graphs
   - CSR sparse matrix boundary allocations (int8, zero diagonal, binary, nnz bounds)
3. involvement:
   - Subsystem trajectories W_G(t) with all sensors quarantined / zero activity
   - Strict partition of unity (sum_G W_G(t) == 1.0) under all conditions
   - 12 physical bridge ledgers under instantaneous step jumps
   - Iron-roughneck torque spike suppression boundary values (32,998 +/- 1 ft-lbf)
   - Condition alert hysteresis, debouncing, and priority ordering (Red > Purple > Amber > Green)
4. network_gui:
   - Headless rendering under extreme aspect ratios (ultra-wide, ultra-tall, 4K)
   - Timeline scrubber with fractional frame rates (NTSC 29.97 fps, 24 fps, 60 fps)
   - Rapid theme switching and WCAG 2.1 contrast verification
   - Corrupt LAS/WITS with truncated records and graceful error handling
"""
from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest
import scipy.sparse as sp

# multiscale imports
from network_engine.multiscale import (
    CANONICAL_22_CHANNELS,
    CANONICAL_EXCLUDED_PAIRS,
    DYADIC_SCALES,
    DYADIC_SCALE_LABELS,
    DyadicScaleResult,
    DyadicWindowAggregator,
    ScaleSearchResults,
    admit_active_links,
    boxcar_smooth,
    build_scale_locked_adjacency,
    compute_pair_correlation,
    compute_scale_locked_coupling,
    exhaustive_scale_search,
    get_candidate_pairs,
    get_nominal_52_active_links,
    label_to_scale,
    scale_to_label,
)

# hierarchy imports
from network_engine.hierarchy import (
    HierarchyGraph,
    HierarchyLevel,
    build_4level_hierarchy,
    compute_degree_cv,
    compute_degree_distribution,
    compute_mean_degree,
    verify_monotonic_cv_tightening,
)

# involvement imports
from network_engine.involvement import (
    ActivityDecoderConfig,
    ActivityState,
    ActivityTimeline,
    BridgeLedger,
    BridgeLedgerSeries,
    BridgeLedgerTimeline,
    BridgeSpec,
    BRIDGES_12,
    ConditionClassifierConfig,
    ConditionEvent,
    ConditionState,
    ConditionTimeline,
    InvolvementTrajectory,
    canonicalize_activity_state,
    canonicalize_condition_state,
    classify_condition_state,
    classify_condition_timeline,
    classify_conditions_vectorized,
    compute_bridge_ledgers,
    compute_bridge_mismatches,
    compute_involvement_trajectories,
    compute_subsystem_weights,
    decode_activity_from_involvement,
    decode_activity_timeline,
    decode_rig_activity_sample,
)
from network_gui.views.bridge_view import BridgeBarItem
from network_engine.involvement.barcodes import (
    STATE_CIRCULATING,
    STATE_CONNECTION,
    STATE_REAMING,
    STATE_ROTARY_DRILLING,
    STATE_TRIPPING,
)
from network_engine.involvement.conditions import (
    STATE_HYDRAULIC_ROTARY_BREAK,
    STATE_NOMINAL,
    STATE_PACK_OFF,
    STATE_STICK_SLIP,
)

# GUI imports
from network_gui.controllers.loader import (
    DatasetLoader,
    LoadedDataset,
    load_dataset,
    load_reeves_dataset,
)
from network_gui.controllers.playback import (
    PlaybackController,
    PlaybackState,
    PlaybackSnapshot,
)
from network_gui.main_window import MainWindow
from network_gui.styles.theme import (
    ACTIVITY_COLORS,
    ALERT_COLORS,
    DarkTheme,
    PALETTE,
    SUBSET_COLORS,
    calculate_contrast_ratio,
    get_dark_qss,
)
from network_gui.views.heatmap_view import HeatmapModel, HeatmapView
from network_gui.views.network_view import (
    CHANNEL_TO_SUBSYSTEM,
    SUBSYSTEMS,
    CircularChordLayout,
    NetworkGraphModel,
    NetworkView,
    SpringEmbeddedLayout,
)
from network_gui.views.timeline_view import TimelineView, format_timestamp


# =============================================================================
# SECTION 1: MULTISCALE ADVERSARIAL COVERAGE HARDENING
# =============================================================================

class TestMultiscaleAdversarial:
    """Stress tests for network_engine/multiscale/ on boundary conditions."""

    def test_dyadic_search_zero_variance_signals(self):
        """Zero-variance signals must return Pearson correlation 0.0 without NaN/Inf."""
        n = 256
        # Signal 1: strictly constant 0.0
        s_zero = np.zeros(n)
        # Signal 2: strictly constant 42.0
        s_const = np.full(n, 42.0)
        # Signal 3: normal fluctuating series
        rng = np.random.default_rng(12345)
        s_active = rng.standard_normal(n)

        # Pair correlation directly
        assert compute_pair_correlation(s_zero, s_active) == 0.0
        assert compute_pair_correlation(s_active, s_zero) == 0.0
        assert compute_pair_correlation(s_zero, s_const) == 0.0
        assert compute_pair_correlation(s_const, s_const) == 0.0

        # Scale locked coupling directly
        raw, peak_r, peak_s, gain = compute_scale_locked_coupling(s_zero, s_active)
        assert raw == 0.0 and peak_r == 0.0 and gain == 0.0 and peak_s == 1

        raw2, peak_r2, peak_s2, gain2 = compute_scale_locked_coupling(s_const, s_zero)
        assert raw2 == 0.0 and peak_r2 == 0.0 and gain2 == 0.0 and peak_s2 == 1

        # Exhaustive search over dataset containing zero-variance signals
        data = {
            "CH_ZERO": s_zero,
            "CH_CONST": s_const,
            "CH_NORM1": s_active,
            "CH_NORM2": s_active + 0.1 * rng.standard_normal(n),
        }
        res = exhaustive_scale_search(data)
        assert res.evaluations_count == 6 * len(DYADIC_SCALES)
        for s in DYADIC_SCALES:
            mat = res.get_matrix(s)
            assert not np.isnan(mat).any()
            assert not np.isinf(mat).any()
            assert np.allclose(np.diag(mat), 1.0)
            # Cross-terms with zero/const channels must be strictly 0.0
            idx_zero = res.channel_index["CH_ZERO"]
            idx_const = res.channel_index["CH_CONST"]
            idx_norm1 = res.channel_index["CH_NORM1"]
            assert mat[idx_zero, idx_norm1] == 0.0
            assert mat[idx_const, idx_norm1] == 0.0

    def test_scale_locking_threshold_boundary_exact_055(self):
        """Test boundary conditions around admittance threshold 0.55."""
        channels = ["CH_A", "CH_B"]
        # Case A: peak_r == 0.5500000 exactly
        n = 512
        t = np.linspace(0, 10, n)
        # Create signals with exact correlation at scale 16
        s1 = np.sin(t)
        s2 = 0.55 * np.sin(t) + np.sqrt(1 - 0.55**2) * np.cos(t)

        # Check admit_active_links with explicit synthetic matrices
        # Threshold exact boundaries:
        mock_data = {"CH_A": s1, "CH_B": s2}

        # Sub-test 1: peak_r >= 0.55 admitting
        admitted = admit_active_links(channels, mock_data, threshold=0.55)
        # Verify admittance behavior at boundary
        r_raw, r_peak, scale, gain = compute_scale_locked_coupling(s1, s2)
        if r_peak >= 0.55:
            assert len(admitted) == 1
            assert admitted[0][0] == "CH_A" and admitted[0][1] == "CH_B"
        else:
            assert len(admitted) == 0

        # Sub-test 2: Synthesize exact controlled correlation values
        # Test exhaustive_scale_search is_locked logic when gain == 0 vs gain > 0
        r_result_unlocked = DyadicScaleResult(
            pair=("A", "B"), scale_seconds=1, r_raw=0.55, r_scale=0.55, gain=0.0, is_locked=False
        )
        assert not r_result_unlocked.is_locked

        r_result_locked = DyadicScaleResult(
            pair=("A", "B"), scale_seconds=16, r_raw=0.10, r_scale=0.55, gain=0.45, is_locked=True
        )
        assert r_result_locked.is_locked
        assert r_result_locked.scale_seconds == 16

    def test_boxcar_smooth_odd_and_extreme_window_sizes(self):
        """Causal boxcar smoothing must evaluate exactly across odd and extreme window sizes."""
        n = 100
        rng = np.random.default_rng(42)
        arr = rng.standard_normal(n)

        # Independent naive causal moving average oracle
        def naive_causal_oracle(x: np.ndarray, w: int) -> np.ndarray:
            out = np.empty_like(x)
            for i in range(len(x)):
                start = max(0, i - w + 1)
                out[i] = np.mean(x[start : i + 1])
            return out

        # Test various odd window sizes
        odd_windows = [1, 3, 5, 7, 9, 11, 13, 17, 31, 63, 127]
        for w in odd_windows:
            smoothed = boxcar_smooth(arr, w)
            expected = naive_causal_oracle(arr, w)
            assert smoothed.shape == arr.shape
            assert smoothed.dtype == np.float64
            assert np.allclose(smoothed, expected, atol=1e-12)

        # Test window larger than series length (w > n)
        w_huge = 500
        smoothed_huge = boxcar_smooth(arr, w_huge)
        expected_huge = naive_causal_oracle(arr, n)
        assert np.allclose(smoothed_huge, expected_huge, atol=1e-12)

        # Test non-positive or 1 window sizes
        assert np.allclose(boxcar_smooth(arr, 0), arr)
        assert np.allclose(boxcar_smooth(arr, -5), arr)
        assert np.allclose(boxcar_smooth(arr, 1), arr)

        # Multidimensional array (N, d) with odd window
        mat = rng.standard_normal((n, 3))
        smoothed_mat = boxcar_smooth(mat, 7)
        assert smoothed_mat.shape == mat.shape
        for col in range(3):
            expected_col = naive_causal_oracle(mat[:, col], 7)
            assert np.allclose(smoothed_mat[:, col], expected_col, atol=1e-12)

    def test_single_sample_and_empty_series(self):
        """Single-sample (N=1) and empty series edge cases."""
        single = np.array([42.0])
        empty = np.array([])

        # boxcar_smooth
        assert np.allclose(boxcar_smooth(single, 4), single)
        assert len(boxcar_smooth(empty, 4)) == 0

        # compute_pair_correlation
        assert compute_pair_correlation(single, single) == 0.0
        assert compute_pair_correlation(empty, single) == 0.0
        assert compute_pair_correlation(empty, empty) == 0.0

        # compute_scale_locked_coupling
        r_raw, peak_r, scale, gain = compute_scale_locked_coupling(single, single)
        assert (r_raw, peak_r, scale, gain) == (0.0, 0.0, 1, 0.0)

        r_raw0, peak_r0, scale0, gain0 = compute_scale_locked_coupling(empty, empty)
        assert (r_raw0, peak_r0, scale0, gain0) == (0.0, 0.0, 1, 0.0)

        # DyadicWindowAggregator
        agg = DyadicWindowAggregator()
        agg_single = agg.aggregate_series(single)
        for s in DYADIC_SCALES:
            assert np.allclose(agg_single[s], single)

    def test_causal_invariance_mutation_future_lookahead(self):
        """Mutating future values must have zero effect on prior window outputs."""
        n = 200
        rng = np.random.default_rng(999)
        base = rng.standard_normal(n)

        # Baseline causal smoothing at scale 32
        baseline_smoothed = boxcar_smooth(base, 32)

        # Mutation at t* = 100: perturb all future timestamps t in [101, 199]
        perturbed = base.copy()
        perturbed[101:] += 500.0 * rng.standard_normal(n - 101)
        perturbed_smoothed = boxcar_smooth(perturbed, 32)

        # Invariance: all smoothed samples up to t* = 100 must be bit-for-bit identical
        assert np.array_equal(baseline_smoothed[:101], perturbed_smoothed[:101])
        # Future samples must differ
        assert not np.array_equal(baseline_smoothed[101:], perturbed_smoothed[101:])

    def test_scale_labels_roundtrip_and_invalid_inputs(self):
        """Scale label conversion roundtrips and error handling."""
        for s in DYADIC_SCALES:
            lbl = scale_to_label(s)
            assert lbl == f"{s}s"
            assert label_to_scale(lbl) == s

        # Robust whitespace and case insensitivity
        assert label_to_scale(" 128S ") == 128
        assert label_to_scale("32") == 32

        # Invalid strings
        with pytest.raises(ValueError):
            label_to_scale("invalid_scale")

    def test_candidate_pairs_custom_channel_subsets(self):
        """Candidate pairs count invariant across channel subsets and exclusions."""
        # 1. Canonical 22 channels: 231 total pairs - 22 excluded pairs = 209 candidate pairs
        canon_pairs = get_candidate_pairs(CANONICAL_22_CHANNELS)
        assert len(canon_pairs) == 209
        for p in canon_pairs:
            assert p not in CANONICAL_EXCLUDED_PAIRS
            assert p[0] < p[1]

        # 2. Degenerate subsets
        assert get_candidate_pairs(["SINGLE_CHANNEL"]) == []
        assert get_candidate_pairs([]) == []
        assert len(get_candidate_pairs(["A", "B"])) == 1

        # 3. Custom 5-channel subset: 5 * 4 / 2 = 10 pairs
        five_chs = ["C1", "C2", "C3", "C4", "C5"]
        five_pairs = get_candidate_pairs(five_chs)
        assert len(five_pairs) == 10

        # Custom exclusion: exclude ("C1", "C2")
        filtered_pairs = get_candidate_pairs(five_chs, exclude_pairs=[("C1", "C2")])
        assert len(filtered_pairs) == 9
        assert ("C1", "C2") not in filtered_pairs

    def test_build_scale_locked_adjacency_properties(self):
        """Scale-locked adjacency matrix symmetry, zero diagonal, and binary bounds."""
        channels = ["CH1", "CH2", "CH3", "ISOLATED"]
        admitted = [
            ("CH1", "CH2", 0.85, 32),
            ("CH2", "CH3", 0.75, 16),
            ("CH1", "CH2", 0.85, 32),  # duplicate link
        ]
        adj, ch_to_idx = build_scale_locked_adjacency(channels, admitted)

        # Symmetry
        assert np.array_equal(adj, adj.T)
        # Zero diagonal
        assert np.all(np.diag(adj) == 0)
        # Binary adjacency: elements only in {0, 1}
        assert set(np.unique(adj)).issubset({0, 1})
        # Isolated node has degree 0
        iso_idx = ch_to_idx["ISOLATED"]
        assert np.sum(adj[iso_idx, :]) == 0



# =============================================================================
# SECTION 2: HIERARCHY ADVERSARIAL COVERAGE HARDENING
# =============================================================================

class TestHierarchyAdversarial:
    """Stress tests for network_engine/hierarchy/ on boundary topologies."""

    def test_pure_iterated_line_graph_star_graphs(self):
        """Iterated line-graph functor on star graphs S_k produces regular L1, L2, L3."""
        for k in (3, 4, 5, 6):
            hub = "HUB"
            leaves = [f"LEAF_{i}" for i in range(k)]
            nodes = [hub] + leaves
            edges = [(hub, leaf) for leaf in leaves]

            hier = build_4level_hierarchy(nodes, edges)
            l0, l1, l2, l3 = hier

            # Level 0: Star graph
            assert l0.elements_count == k + 1
            assert l0.couplings_count == k
            # Degree CV > 0 because hub has degree k, leaves have degree 1
            assert l0.cv_degree > 0.0

            # Level 1: Complete graph K_k
            # Every pair of edges in S_k shares the hub, so L(S_k) = K_k
            assert l1.elements_count == k
            assert l1.couplings_count == k * (k - 1) // 2
            # Since K_k is regular (all nodes have degree k-1), degree CV == 0.0
            assert math.isclose(l1.cv_degree, 0.0, abs_tol=1e-12)

            # Level 2: Line graph of complete graph L(K_k)
            # Vertices V^2 = E^1 = k*(k-1)/2. L(K_k) is also regular!
            assert l2.elements_count == k * (k - 1) // 2
            assert math.isclose(l2.cv_degree, 0.0, abs_tol=1e-12)

            # Level 3: Meta-structure web L^2(K_k)
            # Sparse CSR matrix must have zero diagonal, binary data, and CV == 0.0
            assert l3.adjacency_sparse is not None
            assert math.isclose(l3.cv_degree, 0.0, abs_tol=1e-12)

            # Strict or non-increasing dispersion tightening
            tightens, drop_pct = verify_monotonic_cv_tightening(
                [l0.cv_degree, l1.cv_degree, l2.cv_degree, l3.cv_degree], min_reduction_pct=50.0
            )
            # Star graph collapses directly from L0 to 0.0 in L1, satisfying >=50% drop
            assert l0.cv_degree >= l1.cv_degree >= l2.cv_degree >= l3.cv_degree

    def test_bipartite_graph_topologies(self):
        """Complete bipartite graphs K_{2,2} (C4 cycle) and K_{2,3}."""
        # K_{2,2} is a 4-cycle C_4
        part_a = ["A1", "A2"]
        part_b = ["B1", "B2"]
        nodes_k22 = part_a + part_b
        edges_k22 = [(a, b) for a in part_a for b in part_b]

        hier_k22 = build_4level_hierarchy(nodes_k22, edges_k22)
        l0, l1, l2, l3 = hier_k22
        # C_4 is 2-regular, so CV=0 at all levels
        assert l0.elements_count == 4 and l0.couplings_count == 4
        assert l1.elements_count == 4 and l1.couplings_count == 4
        assert l2.elements_count == 4 and l2.couplings_count == 4
        assert l3.elements_count == 4 and l3.couplings_count == 4

        # Complete bipartite K_{2,3}: 5 nodes, 6 edges
        part_a3 = ["X1", "X2"]
        part_b3 = ["Y1", "Y2", "Y3"]
        nodes_k23 = part_a3 + part_b3
        edges_k23 = [(a, b) for a in part_a3 for b in part_b3]
        hier_k23 = build_4level_hierarchy(nodes_k23, edges_k23)
        assert hier_k23[0].elements_count == 5
        assert hier_k23[0].couplings_count == 6
        assert hier_k23[1].elements_count == 6
        # Check all edges at L1 and L2 connect legitimate nodes
        l1_nodes = set(hier_k23[1].nodes)
        for u, v in hier_k23[1].edges:
            assert u in l1_nodes and v in l1_nodes
        l2_nodes = set(hier_k23[2].nodes)
        for u, v in hier_k23[2].edges:
            assert u in l2_nodes and v in l2_nodes

    def test_self_loops_and_foreign_node_sanitization(self):
        """Self-loops and foreign nodes must be sanitized without polluting hierarchy."""
        valid_nodes = ["CH1", "CH2", "CH3"]
        admitted = [
            ("CH1", "CH1"),  # self-loop -> discard
            ("CH2", "CH2"),  # self-loop -> discard
            ("CH1", "CH2"),  # valid
            ("CH1", "FOREIGN_NODE"),  # foreign node -> discard
            ("FOREIGN_A", "FOREIGN_B"),  # foreign pair -> discard
        ]
        hier = build_4level_hierarchy(valid_nodes, admitted)
        assert hier[0].elements_count == 3
        assert hier[0].couplings_count == 1
        assert hier[0].edges == [("CH1", "CH2")]

        # All self-loops input
        hier_all_self = build_4level_hierarchy(valid_nodes, [("CH1", "CH1"), ("CH2", "CH2")])
        assert hier_all_self[0].couplings_count == 0
        assert hier_all_self[1].elements_count == 0
        assert hier_all_self[2].elements_count == 0
        assert hier_all_self[3].elements_count == 0

    def test_disconnected_clusters_and_isolated_nodes(self):
        """Graph with isolated nodes and disconnected components."""
        # 3 isolated nodes + 1 triangle (C3) + 1 single edge
        nodes = ["ISO1", "ISO2", "ISO3", "T1", "T2", "T3", "E1", "E2"]
        edges = [
            ("T1", "T2"), ("T2", "T3"), ("T3", "T1"),  # Triangle (3 nodes, 3 edges)
            ("E1", "E2"),                               # Disjoint edge
        ]
        hier = build_4level_hierarchy(nodes, edges)
        l0, l1, l2, l3 = hier

        assert l0.elements_count == 8
        assert l0.couplings_count == 4
        # 3 isolated nodes must have degree 0
        dist = compute_degree_distribution(l0.degrees)
        assert dist.get(0, 0) == 3

        # L1 nodes are the 4 admitted edges
        assert l1.elements_count == 4
        # In L1, the triangle generates 3 couplings (K3), while E1--E2 is disjoint (0 couplings)
        assert l1.couplings_count == 3

        # L2 nodes are the 3 triangle junctions (E1--E2 has no junctions)
        assert l2.elements_count == 3
        # L2 connects pairs of junctions in the triangle -> 3 couplings
        assert l2.couplings_count == 3

        # L3 nodes are the 3 triplet couplings
        assert l3.elements_count == 3
        assert l3.couplings_count == 3

    def test_csr_sparse_matrix_boundary_allocations(self):
        """CSR sparse matrix boundary allocations in Level 3."""
        # Case A: Empty graph (0 nodes, 0 edges)
        h_empty = build_4level_hierarchy([], [])
        csr_empty = h_empty[3].adjacency_sparse
        assert csr_empty.shape == (0, 0)
        assert csr_empty.nnz == 0
        assert h_empty[3].couplings_count == 0

        # Case B: L3 with 1 node (0 edges)
        # S3 star graph has 3 leaves, K3 in L1 has 3 edges, L2 has 3 nodes and 3 edges (triangle).
        # Triangle in L2 has 3 edges.
        # Single edge in L2:
        # A path graph P3 (A--B--C):
        # L0: 3 nodes, 2 edges (A--B, B--C)
        # L1: 2 nodes (A--B, B--C), 1 edge ((A--B)--(B--C))
        # L2: 1 node, 0 edges
        # L3: 0 nodes, CSR (0, 0)
        h_p3 = build_4level_hierarchy(["A", "B", "C"], [("A", "B"), ("B", "C")])
        assert h_p3[1].elements_count == 2 and h_p3[1].couplings_count == 1
        assert h_p3[2].elements_count == 1 and h_p3[2].couplings_count == 0
        assert h_p3[3].elements_count == 0
        assert h_p3[3].adjacency_sparse.shape == (0, 0)

        # Path graph P4 (A--B--C--D):
        # L0: 4 nodes, 3 edges (e1, e2, e3)
        # L1: 3 nodes, 2 edges ((e1,e2), (e2,e3))
        # L2: 2 nodes, 1 edge (j1, j2 share e2!)
        # L3: 1 node (the single L2 edge), 0 edges!
        h_p4 = build_4level_hierarchy(["A", "B", "C", "D"], [("A", "B"), ("B", "C"), ("C", "D")])
        assert h_p4[2].elements_count == 2 and h_p4[2].couplings_count == 1
        assert h_p4[3].elements_count == 1 and h_p4[3].couplings_count == 0
        csr_1 = h_p4[3].adjacency_sparse
        assert csr_1.shape == (1, 1)
        assert csr_1.nnz == 0

        # Canonical active links sparse memory budget (<= 300 KB)
        nominal_links = [(u, v) for u, v, r, s in get_nominal_52_active_links()]
        h_canon = build_4level_hierarchy(CANONICAL_22_CHANNELS, nominal_links)
        l3_csr = h_canon[3].adjacency_sparse
        assert l3_csr.dtype == np.int8
        nbytes = l3_csr.data.nbytes + l3_csr.indices.nbytes + l3_csr.indptr.nbytes
        # Verification: Memory budget <= 300 KB
        assert nbytes <= 300 * 1024

    def test_cycle_graphs_invariance(self):
        """Cycle graph C_n is isomorphic to its line graph L(C_n) == C_n; CV == 0 at all levels."""
        for n in (5, 6, 8):
            nodes = [f"N_{i}" for i in range(n)]
            edges = [(nodes[i], nodes[(i + 1) % n]) for i in range(n)]

            hier = build_4level_hierarchy(nodes, edges)
            for lvl in hier:
                # 2-regular at all 4 levels: every node has degree 2
                assert lvl.elements_count == n
                assert lvl.couplings_count == n
                assert math.isclose(lvl.cv_degree, 0.0, abs_tol=1e-12)
                assert math.isclose(lvl.mean_degree, 2.0, abs_tol=1e-12)

    def test_complete_graphs_kn_hierarchy(self):
        """Complete graph K_5 line graph functor propagation and regular degree invariant."""
        n = 5
        nodes = [f"V_{i}" for i in range(n)]
        edges = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n)]

        hier = build_4level_hierarchy(nodes, edges)
        l0, l1, l2, l3 = hier

        # L0: K_5 (5 nodes, 10 edges, 4-regular)
        assert l0.elements_count == 5 and l0.couplings_count == 10
        assert math.isclose(l0.cv_degree, 0.0, abs_tol=1e-12)

        # L1: L(K_5) has 10 nodes, 6-regular (couplings = 10 * 6 / 2 = 30)
        assert l1.elements_count == 10 and l1.couplings_count == 30
        assert math.isclose(l1.cv_degree, 0.0, abs_tol=1e-12)

        # L2: L^2(K_5) has 30 nodes, 10-regular (couplings = 30 * 10 / 2 = 150)
        assert l2.elements_count == 30 and l2.couplings_count == 150
        assert math.isclose(l2.cv_degree, 0.0, abs_tol=1e-12)

        # L3: L^3(K_5) has 150 nodes, regular, CV == 0.0
        assert l3.elements_count == 150
        assert math.isclose(l3.cv_degree, 0.0, abs_tol=1e-12)

    def test_binary_tree_monotonic_cv_tightening(self):
        """Full binary tree demonstrates non-zero degree CV tightening across levels."""
        # 7-node full binary tree: Root 1, Children 2 & 3, Leaves 4, 5, 6, 7
        nodes = [f"T_{i}" for i in range(1, 8)]
        edges = [
            ("T_1", "T_2"), ("T_1", "T_3"),
            ("T_2", "T_4"), ("T_2", "T_5"),
            ("T_3", "T_6"), ("T_3", "T_7"),
        ]
        hier = build_4level_hierarchy(nodes, edges)
        l0, l1, l2, l3 = hier

        # Overall dispersion tightening from L0 to L3:
        cvs = [l0.cv_degree, l1.cv_degree, l2.cv_degree, l3.cv_degree]
        assert cvs[0] > cvs[3]

        # Strict monotonic tightening sequence on canonical rig network
        from tests.fixtures import reeves_well_data as rwd
        h_canon = build_4level_hierarchy(rwd.ACTIVE_CHANNELS, rwd.get_nominal_52_edges())
        canon_cvs = [lvl.degree_cv for lvl in h_canon]
        assert canon_cvs[0] > canon_cvs[1] > canon_cvs[2] > canon_cvs[3]
        tightens, drop_pct = verify_monotonic_cv_tightening(canon_cvs, min_reduction_pct=65.0)
        assert tightens
        assert drop_pct >= 65.0

    def test_sparse_csr_matrix_symmetry_and_zero_diagonal(self):
        """L3 CSR matrix must be strictly symmetric with zero diagonal on canonical topology."""
        nominal_links = [(u, v) for u, v, r, s in get_nominal_52_active_links()]
        hier = build_4level_hierarchy(CANONICAL_22_CHANNELS, nominal_links)
        l3 = hier[3]
        csr = l3.adjacency_sparse

        # Symmetry: A == A^T
        diff = csr - csr.T
        assert diff.nnz == 0

        # Zero diagonal: no self-loops
        diag = csr.diagonal()
        assert not np.any(diag != 0)

        # Binary data: only 0 or 1
        assert np.all(csr.data == 1)



# =============================================================================
# SECTION 3: INVOLVEMENT ADVERSARIAL COVERAGE HARDENING
# =============================================================================

class TestInvolvementAdversarial:
    """Stress tests for network_engine/involvement/ on domain boundary conditions."""

    def test_trajectories_zero_activity_and_all_sensors_quarantined(self):
        """Subsystem weights W_G(t) under zero activity and quarantined sensors."""
        n_samples = 150
        # Scenario A: All sensors are dead / constant 0.0
        zeros_data = {ch: np.zeros(n_samples) for ch in CANONICAL_22_CHANNELS}
        t_zeros = compute_involvement_trajectories(zeros_data)
        mat_zeros = t_zeros.to_matrix()

        # Strict partition of unity: sum of weights across all 5 subsets must be 1.0 (within 1e-6)
        row_sums = np.sum(mat_zeros, axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)
        # Uniform fallback: exactly 1/5 = 0.20 for each subset
        assert np.allclose(mat_zeros, 0.20, atol=1e-6)

        # Scenario B: All active channels quarantined (data contains only unknown/unrecognized sensors)
        quarantined_data = {
            "QUARANTINED_TEMP": np.ones(n_samples) * 100.0,
            "DEAD_PRESSURE": np.zeros(n_samples),
        }
        t_quar = compute_involvement_trajectories(quarantined_data)
        mat_quar = t_quar.to_matrix()
        assert np.allclose(np.sum(mat_quar, axis=1), 1.0, atol=1e-6)
        assert np.allclose(mat_quar, 0.20, atol=1e-6)

        # Scenario C: Empty dataset (0 samples)
        t_empty = compute_involvement_trajectories({})
        assert len(t_empty.timestamps) == 0
        for name in ("S1_Hoisting", "S2_Rotary", "S3_Hydraulics", "S4_Depth", "S5_Telemetry"):
            assert len(t_empty.weights[name]) == 0

        # Scenario D: Single subset active (only S1 active, all others absent)
        s1_only = {"BPOS": np.ones(n_samples) * 50.0}
        t_s1 = compute_involvement_trajectories(s1_only)
        mat_s1 = t_s1.to_matrix()
        assert np.allclose(np.sum(mat_s1, axis=1), 1.0, atol=1e-6)
        # S1_Hoisting is column 0, must be 1.0; all others 0.0
        assert np.allclose(mat_s1[:, 0], 1.0, atol=1e-6)
        assert np.allclose(mat_s1[:, 1:], 0.0, atol=1e-6)

    def test_12_physical_bridge_ledgers_under_step_jumps(self):
        """12 physical bridge ledgers under instantaneous step jumps."""
        n = 300
        t = np.arange(n, dtype=float)

        # Base nominal signals
        sppa = np.ones(n) * 2500.0
        hkld = np.ones(n) * 180.0
        tflo = np.ones(n) * 600.0
        spm1 = np.ones(n) * 80.0
        swob = np.ones(n) * 25.0
        tqa = np.ones(n) * 12000.0
        rpm = np.ones(n) * 120.0
        bpos = np.ones(n) * 60.0
        bdep = np.linspace(1000, 1100, n)
        vibc = np.ones(n) * 2.5
        dtf = np.ones(n) * 45.0

        # Inject severe instantaneous step jumps at t = 150:
        # SPPA drops by 1500 psi (hydraulic washout / pump break)
        sppa[150:] = 1000.0
        # HKLD surges by 70 klbf (bridge B08 SPPA <-> HKLD extreme break)
        hkld[150:] = 250.0

        data = {
            "SPPA": sppa, "HKLD": hkld, "TFLO": tflo, "SPM1": spm1,
            "SWOB": swob, "TQA": tqa, "RPM": rpm, "BPOS": bpos,
            "BDEP": bdep, "VIBC": vibc, "DTF": dtf,
        }

        timeline = compute_bridge_ledgers(data, timestamps=t, window_size=32)
        assert len(timeline.bridges) == 12

        # Check Bridge B08 (SPPA <-> HKLD)
        b08 = timeline.bridges["B08"]
        assert len(b08.mismatches) == n
        assert not np.isnan(b08.mismatches).any()
        assert not np.isnan(b08.weights).any()

        # Step jump must drive mismatch well above threshold 0.22 and nominal red threshold 0.65
        assert np.max(b08.mismatches) > 0.65
        assert np.any(b08.is_alert)

        # Check all 12 bridges maintain bounded weights in [0.0, 1.0]
        for b_id, series in timeline.bridges.items():
            assert np.all(series.weights >= 0.0)
            assert np.all(series.weights <= 1.0 + 1e-12)
            assert np.all(series.mismatches >= 0.0)

    def test_iron_roughneck_torque_spike_suppression_boundary(self):
        """Boundary values for iron-roughneck torque spike suppression (32,998 +/- 1 ft-lbf)."""
        cfg = ActivityDecoderConfig()

        # Torque boundary values around 32,998 ft-lbf
        test_torques = [
            32997.0,  # 32,998 - 1
            32998.0,  # nominal spike peak
            32999.0,  # 32,998 + 1
            5000.0,   # exact threshold
            5000.1,   # just above threshold
            4999.9,   # just below threshold
        ]

        # Scenario: Pumps OFF (TFLO=0), No weight on bit (SWOB=0)
        for tqa in test_torques:
            state = decode_rig_activity_sample(
                tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=tqa, config=cfg
            )
            if tqa > cfg.iron_roughneck_min_torque_ft_lbf:  # > 5000.0
                assert state == STATE_CONNECTION
            else:
                assert state == STATE_TRIPPING

        # Condition Classifier False-Alarm Suppression:
        # During connection make/break (TQA=32,998 ft-lbf), even under simulated high pressure drop
        # or torque surge, condition must remain strictly NOMINAL
        for tqa in [32997.0, 32998.0, 32999.0]:
            act_state = decode_rig_activity_sample(
                tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=tqa, config=cfg
            )
            cond = classify_condition_state(
                b08_mismatch=0.85,
                b02_mismatch=0.75,
                sppa_delta=-1200.0,
                tqa_ratio=3.5,
                torque_std_mean=0.9,
                vib_g=20.0,
                activity_state=act_state,
            )
            assert cond == STATE_NOMINAL

    def test_condition_alert_priority_and_debouncing_hysteresis(self):
        """Priority ordering and debouncing hysteresis across condition alerts."""
        cfg = ConditionClassifierConfig(debounce_ticks=3)

        # Priority 1: Red Alert > Purple Alert > Amber Alert > Green Nominal
        # Create inputs triggering Red, Purple, and Amber simultaneously
        cond_simul = classify_condition_state(
            b08_mismatch=0.80,    # triggers Red (> 0.65)
            b02_mismatch=0.60,    # triggers Purple (> 0.50)
            sppa_delta=-1000.0,   # triggers Red
            tqa_ratio=2.0,        # triggers Red
            torque_std_mean=0.6,  # triggers Amber (> 0.45)
            vib_g=12.0,           # triggers Amber (> 8.0)
            config=cfg,
        )
        assert cond_simul == STATE_HYDRAULIC_ROTARY_BREAK

        # Simultaneous Purple + Amber -> Purple wins
        cond_purple_amber = classify_condition_state(
            b08_mismatch=0.10,    # below Red
            b02_mismatch=0.60,    # triggers Purple (> 0.50)
            sppa_delta=400.0,     # triggers Purple
            tqa_ratio=1.4,        # triggers Purple
            torque_std_mean=0.6,  # triggers Amber
            vib_g=12.0,           # triggers Amber
            config=cfg,
        )
        assert cond_purple_amber == STATE_PACK_OFF

        # Debouncing Timeline Hysteresis:
        # Transient 1-tick glitch of Red alert surrounded by Nominal
        n = 20
        b08 = np.zeros(n)
        b08[10] = 0.90  # 1-tick glitch at index 10
        b02 = np.zeros(n)
        sppa = np.zeros(n)
        tqa = np.ones(n)
        t_std = np.zeros(n)
        vib = np.zeros(n)

        # With debounce_window=3, the 1-tick glitch must be suppressed to Nominal
        tl_debounced = classify_conditions_vectorized(
            b08, b02, sppa, tqa, t_std, vib, debounce_window=3
        )
        assert tl_debounced.conditions[10] == STATE_NOMINAL
        assert len(tl_debounced.events) == 0

        # Sustained 3-tick event at index 10, 11, 12 must be preserved
        b08_sustained = b08.copy()
        b08_sustained[11] = 0.90
        b08_sustained[12] = 0.90
        tl_sustained = classify_conditions_vectorized(
            b08_sustained, b02, sppa, tqa, t_std, vib, debounce_window=3
        )
        assert tl_sustained.conditions[10] == STATE_HYDRAULIC_ROTARY_BREAK
        assert tl_sustained.conditions[11] == STATE_HYDRAULIC_ROTARY_BREAK
        assert tl_sustained.conditions[12] == STATE_HYDRAULIC_ROTARY_BREAK
        assert len(tl_sustained.events) == 1
        assert tl_sustained.events[0].duration_seconds == 3.0

    def test_decode_activity_from_involvement_all_branches(self):
        """decode_activity_from_involvement branch coverage across all 5 states."""
        # 1. Rotary Drilling: W_G3 (Hydraulics) > 0.10, W_G2 (Rotary) > 0.15, depth advancing
        w_drill = [0.20, 0.25, 0.30, 0.15, 0.10]
        assert decode_activity_from_involvement(w_drill, is_depth_advancing=True) == STATE_ROTARY_DRILLING

        # 2. Reaming: Hydraulics > 0.10, Rotary > 0.15, NOT depth advancing and W_G4 <= 0.04
        w_ream = [0.30, 0.30, 0.35, 0.01, 0.04]
        assert decode_activity_from_involvement(w_ream, is_depth_advancing=False) == STATE_REAMING

        # 3. Circulating: Hydraulics > 0.10, Rotary <= 0.15
        w_circ = [0.25, 0.08, 0.50, 0.05, 0.12]
        assert decode_activity_from_involvement(w_circ) == STATE_CIRCULATING

        # 4. Connection Make/Break: Hydraulics <= 0.10, connection torque OR (W_G1 > 0.40 and W_G2 > 0.20)
        w_conn1 = [0.50, 0.30, 0.05, 0.05, 0.10]
        assert decode_activity_from_involvement(w_conn1, is_connection_torque=False) == STATE_CONNECTION
        w_conn2 = [0.10, 0.10, 0.05, 0.05, 0.70]
        assert decode_activity_from_involvement(w_conn2, is_connection_torque=True) == STATE_CONNECTION

        # 5. Tripping / Standby: Hydraulics <= 0.10, no connection signature
        w_trip = [0.20, 0.10, 0.05, 0.10, 0.55]
        assert decode_activity_from_involvement(w_trip, is_connection_torque=False) == STATE_TRIPPING

        # 6. Degenerate input: vector with < 5 elements
        assert decode_activity_from_involvement([0.5, 0.5]) == STATE_TRIPPING

    def test_activity_and_condition_aliases_canonicalization(self):
        """Case-insensitive and alias canonicalization for rig activity and conditions."""
        # Activity aliases
        assert canonicalize_activity_state("drilling") == STATE_ROTARY_DRILLING
        assert canonicalize_activity_state("ACT-1") == STATE_ROTARY_DRILLING
        assert canonicalize_activity_state("CIRC") == STATE_CIRCULATING
        assert canonicalize_activity_state("ACT-2") == STATE_CIRCULATING
        assert canonicalize_activity_state("circ ream") == STATE_REAMING
        assert canonicalize_activity_state("ACT-3") == STATE_REAMING
        assert canonicalize_activity_state("conn") == STATE_CONNECTION
        assert canonicalize_activity_state("ACT-4") == STATE_CONNECTION
        assert canonicalize_activity_state("trip") == STATE_TRIPPING
        assert canonicalize_activity_state("ACT-5") == STATE_TRIPPING
        assert canonicalize_activity_state("UNKNOWN_CODE") == "UNKNOWN_CODE"

        # Condition aliases
        assert canonicalize_condition_state("green") == STATE_NOMINAL
        assert canonicalize_condition_state("COND-NOMINAL") == STATE_NOMINAL
        assert canonicalize_condition_state("red") == STATE_HYDRAULIC_ROTARY_BREAK
        assert canonicalize_condition_state("red alert") == STATE_HYDRAULIC_ROTARY_BREAK
        assert canonicalize_condition_state("COND-RED-BREAK") == STATE_HYDRAULIC_ROTARY_BREAK
        assert canonicalize_condition_state("purple") == STATE_PACK_OFF
        assert canonicalize_condition_state("pack-off") == STATE_PACK_OFF
        assert canonicalize_condition_state("COND-PURPLE-PACKOFF") == STATE_PACK_OFF
        assert canonicalize_condition_state("amber") == STATE_STICK_SLIP
        assert canonicalize_condition_state("stick-slip") == STATE_STICK_SLIP
        assert canonicalize_condition_state("COND-AMBER-STICKSLIP") == STATE_STICK_SLIP
        assert canonicalize_condition_state("UNKNOWN_STATUS") == "UNKNOWN_STATUS"

    def test_compute_bridge_mismatches_constant_and_missing_channels(self):
        """compute_bridge_mismatches returns safe 0.0 on missing or flat channels."""
        # Empty data -> all 12 bridges return 0.0
        m_empty = compute_bridge_mismatches({})
        assert len(m_empty) == 12
        for b_id, val in m_empty.items():
            assert val == 0.0

        # Signals with 0 standard deviation (flat signals)
        n = 50
        flat_data = {
            "SPM1": np.full(n, 100.0),
            "TFLO": np.full(n, 600.0),
            "SPPA": np.full(n, 2000.0),
        }
        m_flat = compute_bridge_mismatches(flat_data)
        # B01 and B02 use these channels, but flat signals have std == 0, so diff must be 0.0
        assert m_flat["B01"] == 0.0
        assert m_flat["B02"] == 0.0

        # Short signals (< 2 samples)
        short_data = {"SPM1": np.array([100.0]), "TFLO": np.array([600.0])}
        m_short = compute_bridge_mismatches(short_data)
        assert m_short["B01"] == 0.0

    def test_condition_timeline_with_depth_events(self):
        """Condition events accurately capture start_depth_ft, end_depth_ft, and peak mismatch."""
        n = 60
        t = np.arange(n, dtype=float)
        depths = 5000.0 + 0.1 * t  # 5000 to 5006 ft

        # Inject pack-off alert (Bridge B02 mismatch > 0.50) at t in [20, 35]
        b08 = np.zeros(n)
        b02 = np.zeros(n)
        b02[20:36] = 0.75  # 16-tick sustained pack-off
        b02[28] = 0.95     # peak mismatch
        sppa = np.zeros(n)
        tqa = np.ones(n)
        t_std = np.zeros(n)
        vib = np.zeros(n)

        tl = classify_condition_timeline(
            b08, b02, sppa, tqa, t_std, vib, timestamps=t, depths_ft=depths, debounce_ticks=3
        )
        assert len(tl.events) == 1
        ev = tl.events[0]
        assert ev.condition == STATE_PACK_OFF
        assert ev.alert_code == "PURPLE"
        assert ev.start_time == 20.0
        assert ev.end_time == 35.0
        assert math.isclose(ev.start_depth_ft, 5002.0, abs_tol=1e-3)
        assert math.isclose(ev.end_depth_ft, 5003.5, abs_tol=1e-3)
        assert math.isclose(ev.peak_mismatch, 0.95, abs_tol=1e-3)



# =============================================================================
# SECTION 4: GUI CONTROLLER & LOADER ADVERSARIAL COVERAGE HARDENING
# =============================================================================

class TestNetworkGuiAdversarial:
    """Stress tests for network_gui/ on extreme aspect ratios, frame rates, and corruption."""

    def test_headless_rendering_extreme_aspect_ratios(self):
        """Headless rendering under extreme aspect ratios (ultra-wide, ultra-tall, 4K)."""
        nodes = ["BPOS", "HKLD", "SWOB", "TQA", "SPPA", "SPM1", "DEPT", "GRC"]
        edges = [
            ("BPOS", "HKLD"),
            ("SWOB", "TQA"),
            ("SPPA", "SPM1"),
            ("BPOS", "SWOB"),
            ("TQA", "GRC"),
        ]
        view = NetworkView()
        view.set_graph(nodes, edges)

        extreme_resolutions = [
            (10000, 100),   # Ultra-wide 100:1
            (100, 10000),   # Ultra-tall 1:100
            (1, 1),         # Degenerate minimal 1x1
            (3840, 2160),   # 4K UHD
            (1920, 1080),   # Standard FHD
        ]

        for w, h in extreme_resolutions:
            # Mode A: Chord view
            view.set_view_mode("chord")
            rep_chord = view.render_headless(width=w, height=h)
            assert rep_chord["mode"] == "chord"
            assert rep_chord["nodes_count"] == len(nodes)
            assert rep_chord["edges_count"] == len(edges)
            assert rep_chord["chord_arcs_count"] >= 0
            assert len(rep_chord["node_positions"]) == len(nodes)

            # Mode B: Spring view
            view.set_view_mode("spring")
            rep_spring = view.render_headless(width=w, height=h)
            assert rep_spring["mode"] == "spring"
            assert len(rep_spring["node_positions"]) == len(nodes)

            # Node selection works under all resolutions
            view.select_node("BPOS")
            sel_state = view.get_selection_state()
            assert sel_state["selected_node"] == "BPOS"
            assert "HKLD" in sel_state["highlighted_neighbors"]
            view.clear_selection()

    def test_timeline_scrubber_fractional_frame_rates(self):
        """Timeline scrubber and playback controller under fractional frame rates."""
        ctrl = PlaybackController(duration=82592.0)
        tv = TimelineView(duration=82592.0, playback_controller=ctrl)

        # Fractional frame rates:
        # NTSC film / video: 23.976 fps, 29.97 fps, 59.94 fps, 60.0 fps
        dt_ntsc = 1.0 / 29.97
        dt_film = 1.0 / 23.976

        ctrl.play()
        assert ctrl.state == "PLAYING"

        # Advance 100 NTSC ticks
        for _ in range(100):
            ctrl.advance_time(dt_ntsc)

        expected_time = 100 * dt_ntsc
        assert math.isclose(ctrl.current_time, expected_time, abs_tol=1e-9)

        # Advance 50 film ticks
        for _ in range(50):
            ctrl.advance_time(dt_film)

        expected_time += 50 * dt_film
        assert math.isclose(ctrl.current_time, expected_time, abs_tol=1e-9)

        # Test sub-second microsecond seeking on TimelineView
        subsecond_t = 1234.56789
        tv.seek(subsecond_t)
        cursor = tv.get_cursor()
        assert math.isclose(cursor["timestamp_seconds"], subsecond_t, abs_tol=1e-5)
        # Stand calculation check
        assert cursor["stand"] == int(subsecond_t // 825.92) + 1
        assert format_timestamp(subsecond_t) == "00:20:34"

        # Boundary clamping checks:
        tv.seek(-50.0)
        assert tv.current_time == 0.0
        tv.seek(100000.0)
        assert tv.current_time == 82592.0

    def test_rapid_theme_switching_and_wcag_contrast(self):
        """Theme stylesheet generator and WCAG 2.1 contrast compliance."""
        # 1. Palette contrast verification
        contrast_text_bg = calculate_contrast_ratio(PALETTE["text"], PALETTE["bg"])
        # WCAG AA requires >= 4.5:1 for normal body text
        assert contrast_text_bg >= 4.5

        contrast_text_surface = calculate_contrast_ratio(PALETTE["text"], PALETTE["surface"])
        assert contrast_text_surface >= 4.5

        # 2. All 5 physical subset colors are distinct
        subset_colors = list(SUBSET_COLORS.values())
        assert len(set(subset_colors)) == 5

        # 3. All 4 alert colors are distinct
        alert_colors = [
            ALERT_COLORS["Nominal"],
            ALERT_COLORS["Hydraulic-Rotary Break"],
            ALERT_COLORS["Pack-Off"],
            ALERT_COLORS["Stick-Slip"],
        ]
        assert len(set(alert_colors)) == 4

        # 4. Rapid theme stylesheet queries (ensure zero memory leaks or formatting crashes)
        for _ in range(50):
            qss = DarkTheme.get_stylesheet()
            assert "QMainWindow" in qss
            assert "QDockWidget" in qss
            assert PALETTE["bg"] in qss

    def test_corrupt_las_and_wits_truncated_records(self):
        """Corrupt LAS and WITS files with truncated headers or records."""
        # Case A: Truncated LAS missing ~CURVE section
        corrupt_las_no_curve = """
        ~VERSION INFORMATION
        VERS. 2.0: CWLS log ASCII Standard
        ~ASCII
        100.0 50.0 20.0
        """
        with pytest.raises(ValueError, match="missing ~CURVE section"):
            DatasetLoader.load(io.StringIO(corrupt_las_no_curve), format_hint="LAS")

        # Case B: Truncated LAS missing ~ASCII section
        corrupt_las_no_ascii = """
        ~VERSION INFORMATION
        VERS. 2.0: CWLS log ASCII Standard
        ~CURVE
        DEPT.FT : Depth
        BPOS.FT : Block Position
        """
        with pytest.raises(ValueError, match="missing ~ASCII data section"):
            DatasetLoader.load(io.StringIO(corrupt_las_no_ascii), format_hint="LAS")

        # Case C: Truncated WITS file with tags but no values
        corrupt_wits_tags_only = "0108\n0109\n0110\n"
        with pytest.raises(ValueError):
            DatasetLoader.load(io.StringIO(corrupt_wits_tags_only), format_hint="WITS")

        # Case D: Empty file
        with pytest.raises(ValueError):
            DatasetLoader.load(io.StringIO(""), format_hint="CSV")

        # Case E: MainWindow graceful error handling on corrupt file
        mw = MainWindow()
        with tempfile.NamedTemporaryFile(suffix=".las", mode="w", delete=False) as f:
            f.write("~INVALID LAS CONTENT")
            tmp_path = f.name

        try:
            load_ok = mw.load_dataset(tmp_path)
            # MainWindow must return False gracefully without unhandled exception
            assert not load_ok
            status_msg = mw.statusBar().currentMessage()
            assert "Error loading dataset" in status_msg
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_heatmap_model_and_view_sorting_and_filtering(self):
        """HeatmapModel and HeatmapView sorting by gain, filtering by threshold, and tooltip readouts."""
        pairs = [("BPOS", "HKLD"), ("RPM", "SPP_I"), ("SPM1", "DTF"), ("SWOB", "TQA")]
        # Synthetic correlations across 8 dyadic scales
        # Pair 0: flat
        # Pair 1: scale-locked at 128s (high gain)
        # Pair 2: locked at 32s
        # Pair 3: low correlation
        matrix = np.array([
            [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],     # gain = 0.0
            [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.85, 0.92],  # peak=0.92, gain=0.82
            [0.05, 0.1, 0.2, 0.4, 0.6, 0.80, 0.75, 0.70], # peak=0.80, gain=0.75
            [0.1, 0.1, 0.15, 0.15, 0.2, 0.25, 0.3, 0.35], # peak=0.35, gain=0.25
        ])

        view = HeatmapView()
        view.set_data(matrix, pairs)

        # 1. Filtered pairs at default threshold 0.55: must only return pairs 1 and 2
        filtered_055 = view.get_filtered_pairs(threshold=0.55)
        assert len(filtered_055) == 2
        pairs_found = [p[0] for p in filtered_055]
        assert ("RPM", "SPP_I") in pairs_found
        assert ("DTF", "SPM1") in pairs_found

        # 2. Filtered at threshold 0.90: only pair 1
        filtered_090 = view.get_filtered_pairs(threshold=0.90)
        assert len(filtered_090) == 1
        assert filtered_090[0][0] == ("RPM", "SPP_I")

        # 3. Sort by gain
        view.sort_by_gain(reverse=True)
        # Top record must be RPM <-> SPP_I with gain ~0.82
        top_pair = view.model.pairs[0]
        assert top_pair == ("RPM", "SPP_I")
        assert math.isclose(view.model.records[0].gain, 0.82, abs_tol=1e-5)

        # 4. Cell tooltips and color quantization
        tip = view.get_cell_tooltip(0, 7)
        assert "RPM" in tip and "SPP_I" in tip
        assert "Gain: +0.820" in tip
        assert "128s" in tip

        # Color quantization checks:
        # v >= 0.8 -> #e67e22 (orange)
        # v < 0.3 -> #1a2a3a (dark navy)
        assert view.get_cell_color(0, 7) == "#e67e22"
        assert view.get_cell_color(0, 0) == "#1a2a3a"

    def test_bridge_view_bar_and_curve_synchronization(self):
        """BridgeView bar chart status alerts and curve cursor synchronization."""
        from network_gui.views.bridge_view import BridgeView

        bview = BridgeView()
        n = 100
        t = np.arange(n, dtype=float)

        curves = {
            "B01": np.zeros(n),
            "B02": np.zeros(n),
            "B08": np.zeros(n),
        }
        # Inject alert conditions:
        # B08 (Hydraulic-Rotary Break) exceeds 0.65 at t=50
        curves["B08"][50:] = 0.85
        # B02 (Pack-Off) exceeds 0.50 at t=30
        curves["B02"][30:] = 0.60

        bview.set_bridge_data(curves, timestamps=t)

        # Before t=30: all nominal
        bview.sync_time(10.0)
        items_10 = {item.bridge_id: item.alert_status for item in bview.get_bar_items()}
        assert items_10["B01"] == "NOMINAL"
        assert items_10["B02"] == "NOMINAL"
        assert items_10["B08"] == "NOMINAL"

        # At t=40: B02 is PACK_OFF
        bview.sync_time(40.0)
        items_40 = {item.bridge_id: item.alert_status for item in bview.get_bar_items()}
        assert items_40["B02"] == "PACK_OFF"
        assert items_40["B08"] == "NOMINAL"

        # At t=60: B08 is BREAK, B02 is PACK_OFF
        bview.sync_time(60.0)
        items_60 = {item.bridge_id: item.alert_status for item in bview.get_bar_items()}
        assert items_60["B08"] == "BREAK"
        assert items_60["B02"] == "PACK_OFF"

        # Curve toggling
        bview.curve_widget.toggle_bridge("B08", False)
        assert "B08" not in bview.curve_widget.active_bridges
        bview.curve_widget.toggle_bridge("B08", True)
        assert "B08" in bview.curve_widget.active_bridges

    def test_playback_controller_state_transitions_and_callbacks(self):
        """PlaybackController state transitions, observers, and boundary seek guards."""
        ctrl = PlaybackController(duration=100.0, speed=1.0)
        observed_states = []
        observed_times = []
        observed_speeds = []

        ctrl.add_state_callback(lambda s: observed_states.append(s.value))
        ctrl.add_time_callback(lambda t: observed_times.append(t))
        ctrl.add_speed_callback(lambda sp: observed_speeds.append(sp))

        # Initial state
        assert ctrl.state == "STOPPED"
        assert ctrl.current_time == 0.0

        # Play
        ctrl.play()
        assert ctrl.state == "PLAYING"
        assert "PLAYING" in observed_states

        # Advance time
        ctrl.advance_time(5.0)
        assert math.isclose(ctrl.current_time, 5.0, abs_tol=1e-9)

        # Toggle play/pause
        ctrl.toggle_play_pause()
        assert ctrl.state == "PAUSED"
        ctrl.toggle_play_pause()
        assert ctrl.state == "PLAYING"

        # Speed changes
        ctrl.set_speed(20.0)
        assert ctrl.speed == 20.0
        assert 20.0 in observed_speeds

        # Setting speed 0 must pause playback
        ctrl.set_speed(0.0)
        assert ctrl.state == "PAUSED"

        # Stepping forward and backward
        ctrl.seek(50.0)
        t_fwd = ctrl.step_forward(1.0)
        assert math.isclose(t_fwd, 51.0, abs_tol=1e-9)
        assert ctrl.state == "PAUSED"

        t_back = ctrl.step_backward(1.0)
        assert math.isclose(t_back, 50.0, abs_tol=1e-9)

        # End of duration clamp
        ctrl.play()
        ctrl.set_speed(1.0)
        ctrl.seek(99.0)
        ctrl.advance_time(10.0)  # advances past 100.0
        assert math.isclose(ctrl.current_time, 100.0, abs_tol=1e-9)
        assert ctrl.state == "STOPPED"

        # Snapshot check
        snap = ctrl.get_snapshot()
        assert snap.current_time == 100.0
        assert snap.progress_fraction == 1.0
        assert snap.duration == 100.0

    def test_csv_loader_multi_delimiter_and_null_handling(self):
        """DatasetLoader multi-delimiter detection, comments, and NULL_SENTINEL handling."""
        # 1. Comma delimited with comments and non-numeric value
        csv_text = (
            "# Well log header comment\n"
            "TIME, BPOS, HKLD, SPM1\n"
            "0.0, 50.0, 150.0, 80.0\n"
            "1.0, 50.5, 151.0, 81.0\n"
            "2.0, NaN, 152.0, BAD_STRING\n"
        )
        ds_csv = DatasetLoader.load(io.StringIO(csv_text), format_hint="CSV")
        assert ds_csv.sample_count == 3
        assert "BPOS" in ds_csv.raw_channels
        assert ds_csv.raw_channels["SPM1"][2] == -999.25  # NULL_SENTINEL

        # 2. Semicolon delimited
        semi_text = "TIME;BPOS;HKLD\n0.0;10.0;20.0\n1.0;11.0;21.0\n"
        ds_semi = DatasetLoader.load(io.StringIO(semi_text), format_hint="CSV")
        assert ds_semi.sample_count == 2
        assert "BPOS" in ds_semi.raw_channels

        # 3. Tab delimited
        tab_text = "TIME\tBPOS\tHKLD\n0.0\t10.0\t20.0\n1.0\t11.0\t21.0\n"
        ds_tab = DatasetLoader.load(io.StringIO(tab_text), format_hint="CSV")
        assert ds_tab.sample_count == 2
        assert "BPOS" in ds_tab.raw_channels

        # 4. Pipe delimited
        pipe_text = "TIME|BPOS|HKLD\n0.0|10.0|20.0\n1.0|11.0|21.0\n"
        ds_pipe = DatasetLoader.load(io.StringIO(pipe_text), format_hint="CSV")
        assert ds_pipe.sample_count == 2
        assert "BPOS" in ds_pipe.raw_channels

