"""Challenger Empirical Stress Tests for Milestone 5: Graph Layouts, Heatmap Clamping & Memory Stability.

Adversarial Stress Test Suite:
1. Layout Degeneracy & Density:
   - 0 nodes, 1 node, 22 disconnected nodes, complete K22 graph (231 edges).
   - Coordinate bounds verification: finite, valid floating-point numbers without NaNs or infs.
   - Unknown node subsystems, edge weight extremes.
2. Heatmap Extreme Values & Clamping:
   - All NaNs, all zeros, negative gains, out-of-bound indices (pair=9999, scale=9999), negative indices.
   - Empty matrix handling and tooltip/color fallbacks.
   - Dynamic thresholding and sort-by-gain stability with NaNs.
3. Rapid Node Selection Invariants:
   - Exhaustive sequential toggling across all 22 active channels.
   - Neighbor highlighting invariants, edge highlighting consistency, graph mutation with active selection.
   - Selection idempotency and invalid node fallback.
4. Memory & Leak Stress:
   - 500 instantiations and teardowns of NetworkView and HeatmapView.
   - Memory tracing (tracemalloc) ensuring negligible retention (<100 KB) and sub-second to low-second execution.
"""

from __future__ import annotations

import gc
import itertools
import math
import time
import tracemalloc
from typing import Any, List, Tuple
import numpy as np
import pytest

from network_gui.views.network_view import (
    ACTIVE_CHANNELS,
    CHANNEL_TO_SUBSYSTEM,
    SUBSYSTEMS,
    SUBSYSTEM_CHANNELS,
    SUBSYSTEM_COLOR_MAP,
    SUBSYSTEM_HEX_MAP,
    ChordArc,
    ChordLink,
    CircularChordLayout,
    NetworkGraphModel,
    NetworkView,
    SelectionState,
    SpringEmbeddedLayout,
)
from network_gui.views.heatmap_view import (
    DYADIC_SCALES,
    DYADIC_SCALE_LABELS,
    HeatmapModel,
    HeatmapPairRecord,
    HeatmapView,
)


# =============================================================================
# Helper Utilities
# =============================================================================
def make_k22_edges() -> list[tuple[str, str]]:
    """Generates all 231 undirected edge pairs for the 22 active channels."""
    return list(itertools.combinations(ACTIVE_CHANNELS, 2))


def assert_finite_coordinates(pos_dict: dict[str, tuple[float, float]], context: str = "") -> None:
    """Verifies that all (x, y) coordinates are non-NaN, non-inf, and finite."""
    assert len(pos_dict) > 0 or context == "empty", f"Unexpected empty positions in {context}"
    for node, (x, y) in pos_dict.items():
        assert not math.isnan(x), f"[{context}] NaN x-coordinate detected for node {node}"
        assert not math.isnan(y), f"[{context}] NaN y-coordinate detected for node {node}"
        assert not math.isinf(x), f"[{context}] Inf x-coordinate detected for node {node}"
        assert not math.isinf(y), f"[{context}] Inf y-coordinate detected for node {node}"
        assert isinstance(x, float), f"[{context}] x-coord is not float: {type(x)}"
        assert isinstance(y, float), f"[{context}] y-coord is not float: {type(y)}"


# =============================================================================
# 1. Layout Degeneracy and Density Stress Tests
# =============================================================================
class TestChallengerLayoutDegeneracyAndDensity:
    """Adversarial stress-testing of CircularChordLayout and SpringEmbeddedLayout."""

    def test_chord_layout_0_nodes(self):
        """Stress: Circular chord layout with empty node set (0 nodes)."""
        layout = CircularChordLayout(center=(100.0, 100.0), radius=200.0)
        arcs, chords, pos = layout.compute([], [])

        assert arcs == {}
        assert chords == []
        assert pos == {}

    def test_spring_layout_0_nodes(self):
        """Stress: Spring embedded layout with empty node set (0 nodes)."""
        layout = SpringEmbeddedLayout(center=(100.0, 100.0), scale=200.0)
        pos = layout.compute([], [])

        assert pos == {}

    def test_network_view_0_nodes_headless(self):
        """Stress: NetworkView widget with 0 nodes reports empty and default message."""
        view = NetworkView()
        view.set_graph([], [])

        assert view.model.is_empty()
        report = view.render_headless()
        assert report["empty"] is True
        assert report["nodes_count"] == 0
        assert report["edges_count"] == 0
        assert report["empty_message"] == "No Active Couplings"
        assert report["chord_arcs_count"] == 0
        assert report["chord_links_count"] == 0
        assert report["node_positions"] == {}

    def test_chord_layout_1_node(self):
        """Stress: Circular chord layout with single isolated node."""
        layout = CircularChordLayout(center=(50.0, 50.0), radius=150.0)
        arcs, chords, pos = layout.compute(["BPOS"], [])

        assert len(arcs) == 1
        assert "S1_Hoisting" in arcs
        arc = arcs["S1_Hoisting"]
        assert arc.channels == ["BPOS"]
        assert len(chords) == 0
        assert len(pos) == 1
        assert "BPOS" in pos

        # Verify coordinates are finite and on perimeter circle
        assert_finite_coordinates(pos, "chord_1_node")
        x, y = pos["BPOS"]
        dist = math.hypot(x - 50.0, y - 50.0)
        assert pytest.approx(dist, abs=1e-4) == 150.0

    def test_spring_layout_1_node(self):
        """Stress: Spring embedded layout with single isolated node."""
        layout = SpringEmbeddedLayout(center=(75.0, 25.0), scale=180.0)
        pos = layout.compute(["SPM1"], [])

        assert len(pos) == 1
        assert "SPM1" in pos
        assert_finite_coordinates(pos, "spring_1_node")
        # Center position expected for single node
        assert pos["SPM1"] == (75.0, 25.0)

    def test_chord_layout_22_disconnected_nodes(self):
        """Stress: Circular chord layout with 22 active nodes but 0 edges."""
        layout = CircularChordLayout(center=(0.0, 0.0), radius=180.0)
        arcs, chords, pos = layout.compute(ACTIVE_CHANNELS, [])

        assert len(arcs) == 5
        assert set(arcs.keys()) == set(SUBSYSTEMS)
        assert len(chords) == 0
        assert len(pos) == 22
        assert_finite_coordinates(pos, "chord_22_disconnected")

        # Every node should lie exactly on circle radius
        for ch, (x, y) in pos.items():
            assert pytest.approx(math.hypot(x, y), abs=1e-4) == 180.0

    def test_spring_layout_22_disconnected_nodes(self):
        """Stress: Spring embedded layout with 22 active nodes and 0 edges."""
        layout = SpringEmbeddedLayout(center=(0.0, 0.0), scale=160.0)
        pos = layout.compute(ACTIVE_CHANNELS, [])

        assert len(pos) == 22
        assert_finite_coordinates(pos, "spring_22_disconnected")
        # Ensure no two nodes collapse to exactly identical coordinate
        pos_tuples = list(pos.values())
        unique_pos = set((round(x, 4), round(y, 4)) for x, y in pos_tuples)
        assert len(unique_pos) == 22, "Disconnected spring nodes collapsed onto identical positions"

    def test_chord_layout_complete_k22_dense_graph(self):
        """Stress: Complete dense graph of 22 nodes (231 edges)."""
        edges_231 = make_k22_edges()
        assert len(edges_231) == 231

        layout = CircularChordLayout(center=(0.0, 0.0), radius=180.0)
        arcs, chords, pos = layout.compute(ACTIVE_CHANNELS, edges_231)

        assert len(arcs) == 5
        assert len(chords) == 231
        assert len(pos) == 22
        assert_finite_coordinates(pos, "chord_k22")

        # Verify chord ribbon geometry integrity
        cross_count = 0
        intra_count = 0
        for link in chords:
            assert not math.isnan(link.weight)
            assert_finite_coordinates({"src": link.source_pos, "dst": link.target_pos, "ctrl": link.control_pos}, "chord_link")
            assert link.control_pos == (0.0, 0.0)
            if link.source_subsystem != link.target_subsystem:
                assert link.is_cross_subset is True
                cross_count += 1
            else:
                assert link.is_cross_subset is False
                intra_count += 1

        assert cross_count + intra_count == 231
        assert cross_count > intra_count  # Across 5 subsystems, cross edges dominate

    def test_spring_layout_complete_k22_dense_graph(self):
        """Stress: Spring layout on complete K22 dense graph (231 edges)."""
        edges_231 = make_k22_edges()
        layout = SpringEmbeddedLayout(center=(0.0, 0.0), scale=160.0)
        pos = layout.compute(ACTIVE_CHANNELS, edges_231)

        assert len(pos) == 22
        assert_finite_coordinates(pos, "spring_k22")

        # Force-directed positions should remain bounded within [-scale, scale]
        for node, (x, y) in pos.items():
            assert -200.0 <= x <= 200.0, f"Node {node} x out of bounds: {x}"
            assert -200.0 <= y <= 200.0, f"Node {node} y out of bounds: {y}"

    def test_unknown_subsystem_channel_fallback(self):
        """Stress: Nodes not in predefined 22 channel mapping."""
        strange_nodes = ["SYNTH_CH1", "SYNTH_CH2", "ANOMALY_99"]
        strange_edges = [("SYNTH_CH1", "SYNTH_CH2"), ("SYNTH_CH2", "ANOMALY_99")]

        layout = CircularChordLayout()
        arcs, chords, pos = layout.compute(strange_nodes, strange_edges)

        assert len(pos) == 3
        assert_finite_coordinates(pos, "unknown_subsystem")
        assert len(chords) == 2
        # Fallback to S1_Hoisting shouldn't crash
        assert "S1_Hoisting" in arcs

    def test_extreme_and_negative_edge_weights(self):
        """Stress: Chord layout with extreme, negative, and zero weights."""
        edges = [("BPOS", "HKLD"), ("RPM", "SPP_I"), ("TFLO", "DEPT")]
        weights = {
            ("BPOS", "HKLD"): -1.0,
            ("RPM", "SPP_I"): 0.0,
            ("DEPT", "TFLO"): 1e9,
        }
        layout = CircularChordLayout()
        arcs, chords, pos = layout.compute(ACTIVE_CHANNELS, edges, weights=weights)

        assert len(chords) == 3
        weight_map = {(min(c.source, c.target), max(c.source, c.target)): c.weight for c in chords}
        assert weight_map[("BPOS", "HKLD")] == -1.0
        assert weight_map[("RPM", "SPP_I")] == 0.0
        assert weight_map[("DEPT", "TFLO")] == 1e9

    def test_view_mode_switching_stability(self):
        """Stress: Switching back and forth between chord and spring modes."""
        view = NetworkView()
        edges = make_k22_edges()
        view.set_graph(ACTIVE_CHANNELS, edges)

        assert view.view_mode == "chord"
        pos_chord = view.get_node_positions()
        assert len(pos_chord) == 22

        new_mode = view.toggle_view_mode()
        assert new_mode == "spring"
        assert view.view_mode == "spring"
        pos_spring = view.get_node_positions()
        assert len(pos_spring) == 22

        # Verify spring positions differ from circular chord perimeter positions
        assert pos_chord != pos_spring

        # Switch back
        view.toggle_view_mode()
        assert view.view_mode == "chord"
        assert view.get_node_positions() == pos_chord

        # Invalid mode should raise ValueError
        with pytest.raises(ValueError, match="Invalid view mode"):
            view.set_view_mode("3d_hyperbolic")


# =============================================================================
# 2. HeatmapModel and HeatmapView Stress Tests
# =============================================================================
class TestChallengerHeatmapStress:
    """Adversarial stress-testing of HeatmapModel & HeatmapView."""

    @pytest.fixture
    def sample_209_pairs(self) -> list[tuple[str, str]]:
        # 22 nodes -> 231 edges. Take first 209 pairs as standard candidate grid.
        return make_k22_edges()[:209]

    def test_heatmap_all_nans_matrix(self, sample_209_pairs):
        """Stress: Heatmap matrix filled entirely with NaN values."""
        nans_mat = np.full((209, 8), np.nan)
        model = HeatmapModel(nans_mat, sample_209_pairs)

        assert len(model.records) == 209
        for rec in model.records:
            # peak_r must be converted to 0.0, raw_1s is nan
            assert rec.peak_r == 0.0
            assert rec.locked_scale == 1

        view = HeatmapView()
        view.set_data(nans_mat, sample_209_pairs)

        # Tooltip should indicate Correlation: NaN without crashing
        tip = view.get_cell_tooltip(10, 3)
        assert "Correlation: NaN" in tip
        assert "Scale: 8s" in tip

        # All cells should resolve to fallback gray (#808080)
        assert view.get_cell_color(0, 0) == "#808080"
        assert view.get_cell_color(100, 7) == "#808080"

        # Filtering with threshold > 0 returns empty list
        filtered = view.get_filtered_pairs(threshold=0.55)
        assert len(filtered) == 0

    def test_heatmap_all_zeros_matrix(self, sample_209_pairs):
        """Stress: Heatmap matrix filled entirely with zero values."""
        zero_mat = np.zeros((209, 8), dtype=float)
        view = HeatmapView()
        view.set_data(zero_mat, sample_209_pairs)

        # Zero value color is dark blue (< 0.3)
        color = view.get_cell_color(50, 2)
        assert color == "#1a2a3a"

        tip = view.get_cell_tooltip(50, 2)
        assert "Correlation: 0.000" in tip
        assert "Gain: +0.000" in tip

    def test_heatmap_negative_gains(self, sample_209_pairs):
        """Stress: Custom negative gains (correlation decay instead of gain)."""
        mat = np.ones((209, 8), dtype=float) * 0.4
        negative_gains = [-0.150 - i * 0.001 for i in range(209)]

        view = HeatmapView()
        view.set_data(mat, sample_209_pairs, gains=negative_gains)

        tip_0 = view.get_cell_tooltip(0, 0)
        assert "Gain: -0.150" in tip_0
        assert "+-" not in tip_0  # Guard against formatting bugs like Gain: +-0.150

        # Sort descending: -0.150 is greater than -0.358
        view.sort_by_gain(reverse=True)
        assert view.model.records[0].gain == -0.150
        assert view.model.records[-1].gain < -0.350

    def test_heatmap_extreme_clamping_out_of_bounds(self, sample_209_pairs):
        """Stress: Extreme out-of-bound indices (positive 9999 and negative -9999)."""
        mat = np.random.RandomState(42).uniform(0.0, 1.0, size=(209, 8))
        view = HeatmapView()
        view.set_data(mat, sample_209_pairs)

        # Extreme positive indices
        assert view.clamp_pair_index(9999) == 208
        assert view.clamp_scale_index(9999) == 7

        # Extreme negative indices
        assert view.clamp_pair_index(-9999) == 0
        assert view.clamp_scale_index(-9999) == 0

        # Tooltip calls at extreme out-of-bounds must not throw IndexError
        tip_pos_oob = view.get_cell_tooltip(9999, 9999)
        assert len(tip_pos_oob) > 0
        assert "Scale: 128s" in tip_pos_oob

        tip_neg_oob = view.get_cell_tooltip(-500, -100)
        assert len(tip_neg_oob) > 0
        assert "Scale: 1s" in tip_neg_oob

        # Cell colors at extreme indices
        color_pos_oob = view.get_cell_color(9999, 9999)
        assert color_pos_oob.startswith("#")
        color_neg_oob = view.get_cell_color(-9999, -9999)
        assert color_neg_oob.startswith("#")

    def test_heatmap_empty_model(self):
        """Stress: Empty HeatmapModel with 0 pairs and (0, 8) matrix."""
        empty_mat = np.zeros((0, 8))
        view = HeatmapView()
        view.set_data(empty_mat, [])

        assert view.get_grid_dimensions() == (0, 8)
        assert view.clamp_pair_index(0) == 0
        assert view.clamp_scale_index(0) == 0

        # Tooltip on empty model returns empty string
        assert view.get_cell_tooltip(0, 0) == ""
        # Color on empty model returns fallback gray
        assert view.get_cell_color(0, 0) == "#808080"
        # Sort on empty model is a no-op
        view.sort_by_gain()
        assert len(view.model.records) == 0

    def test_heatmap_dimension_mismatch_raises(self):
        """Stress: Matrix shape mismatch with pair count raises ValueError."""
        mat = np.zeros((10, 8))
        pairs = [("BPOS", "HKLD")]  # 1 pair vs 10 rows
        with pytest.raises(ValueError, match="Matrix shape"):
            HeatmapModel(mat, pairs)


# =============================================================================
# 3. Rapid Node Selection and Clearing Invariant Tests
# =============================================================================
class TestChallengerSelectionInvariants:
    """Stress-testing interactive selection state across all channels."""

    def test_sequential_selection_all_22_channels_complete_graph(self):
        """Stress: Sequential selection across all 22 channels on dense graph."""
        edges = make_k22_edges()
        view = NetworkView()
        view.set_graph(ACTIVE_CHANNELS, edges)

        signal_emissions: list[str] = []
        view.node_selected.connect(lambda node: signal_emissions.append(node))

        for ch in ACTIVE_CHANNELS:
            view.select_node(ch)
            state = view.get_selection_state()

            # Invariant 1: selected_node matches ch
            assert state["selected_node"] == ch
            # Invariant 2: In complete graph K22, neighbors are all other 21 channels
            neighbors = state["highlighted_neighbors"]
            assert len(neighbors) == 21
            assert ch not in neighbors
            assert set(neighbors) == set(ACTIVE_CHANNELS) - {ch}
            # Invariant 3: Highlighted edges must all contain ch
            for u, v in view.selection.highlighted_edges:
                assert ch in (u, v)

        assert len(signal_emissions) == 22
        assert signal_emissions == ACTIVE_CHANNELS

    def test_rapid_select_and_clear_cycles(self):
        """Stress: 100 rapid cycles of select -> verify -> clear -> verify."""
        edges = [("BPOS", "HKLD"), ("HKLD", "HKL_I"), ("RPM", "SPP_I")]
        view = NetworkView()
        view.set_graph(ACTIVE_CHANNELS, edges)

        clear_emissions = 0
        view.selection_cleared.connect(lambda: None)

        for i in range(100):
            node = ACTIVE_CHANNELS[i % len(ACTIVE_CHANNELS)]
            view.select_node(node)
            assert view.selection.selected_node == node

            view.clear_selection()
            assert view.selection.selected_node is None
            assert view.selection.highlighted_neighbors == []
            assert view.selection.highlighted_edges == []

    def test_selection_with_non_existent_node_and_none(self):
        """Stress: Selecting nonexistent nodes or None clears selection cleanly."""
        view = NetworkView()
        view.set_graph(ACTIVE_CHANNELS, [("BPOS", "HKLD")])

        # Pre-select valid node
        view.select_node("BPOS")
        assert view.selection.selected_node == "BPOS"

        # Non-existent node clears selection
        view.select_node("GHOST_SENSOR_404")
        assert view.selection.selected_node is None
        assert view.selection.highlighted_neighbors == []

        # Select valid again then pass None
        view.select_node("HKLD")
        assert view.selection.selected_node == "HKLD"
        view.select_node(None)
        assert view.selection.selected_node is None
        assert view.selection.highlighted_neighbors == []

    def test_selection_invariants_across_graph_topology_mutations(self):
        """Stress: Graph topology changes while a node is selected."""
        view = NetworkView()
        view.set_graph(["BPOS", "HKLD", "RPM"], [("BPOS", "HKLD")])
        view.select_node("BPOS")
        assert view.selection.selected_node == "BPOS"
        assert view.selection.highlighted_neighbors == ["HKLD"]

        # 1. Mutate graph adding neighbors to BPOS
        view.set_graph(["BPOS", "HKLD", "RPM"], [("BPOS", "HKLD"), ("BPOS", "RPM")])
        # Selection should be retained and neighbors updated
        assert view.selection.selected_node == "BPOS"
        assert sorted(view.selection.highlighted_neighbors) == ["HKLD", "RPM"]

        # 2. Mutate graph removing BPOS entirely
        view.set_graph(["SPM1", "SPM2"], [("SPM1", "SPM2")])
        # BPOS is no longer in graph: selection must be cleared automatically
        assert view.selection.selected_node is None
        assert view.selection.highlighted_neighbors == []


# =============================================================================
# 4. Memory Stability & Leak Stress Tests
# =============================================================================
class TestChallengerMemoryStability:
    """Stress-testing 500 instantiations and teardowns of layout views for leaks."""

    def test_500_view_instantiations_and_teardowns_pure(self):
        """Stress: 500 instantiations and teardowns of NetworkView and HeatmapView.
        
        Verifies stable memory retention (< 100 KB) and sub-second execution (< 1.0s).
        """
        gc.collect()
        tracemalloc.start()

        t_start = time.perf_counter()

        for _ in range(500):
            nv = NetworkView()
            hv = HeatmapView()
            del nv
            del hv

        gc.collect()
        t_elapsed = time.perf_counter() - t_start

        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Empirical Assertions:
        # 1. Sub-second execution for 500 pure view lifecycles
        assert t_elapsed < 1.0, f"500 view instantiations took too long: {t_elapsed:.4f}s"

        # 2. Stable memory: virtually zero uncollected memory (< 100 KB)
        retained_kb = current_bytes / 1024.0
        peak_kb = peak_bytes / 1024.0
        assert retained_kb < 100.0, f"Memory leak detected: {retained_kb:.2f} KB retained (peak: {peak_kb:.2f} KB)"

    def test_500_populated_view_lifecycle_and_leak_stability(self):
        """Stress: 500 populated lifecycles with graphs, heatmaps, selections and tooltips."""
        edges = make_k22_edges()[:20]
        matrix = np.random.RandomState(42).uniform(0.0, 1.0, size=(20, 8))
        pairs = edges

        gc.collect()
        tracemalloc.start()

        t_start = time.perf_counter()

        for i in range(500):
            # 1. Instantiate and populate NetworkView
            nv = NetworkView()
            nv.set_graph(ACTIVE_CHANNELS, edges)
            nv.select_node(ACTIVE_CHANNELS[i % len(ACTIVE_CHANNELS)])
            report_n = nv.render_headless()
            assert report_n["nodes_count"] == 22
            nv.clear_selection()

            # 2. Instantiate and populate HeatmapView
            hv = HeatmapView()
            hv.set_data(matrix, pairs)
            tip = hv.get_cell_tooltip(i % 20, i % 8)
            color = hv.get_cell_color(i % 20, i % 8)
            report_h = hv.render_headless()
            assert report_h["total_pairs"] == 20

            # 3. Teardown
            del nv
            del hv

        gc.collect()
        t_elapsed = time.perf_counter() - t_start

        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Empirical Assertions:
        # 1. Reasonable execution bounded under 6 seconds for 500 full populated view lifecycles
        assert t_elapsed < 6.0, f"Populated lifecycle took too long: {t_elapsed:.2f}s"

        # 2. Memory stability: retained memory must be minimal (< 100 KB)
        retained_kb = current_bytes / 1024.0
        peak_kb = peak_bytes / 1024.0
        assert retained_kb < 100.0, (
            f"Possible memory leak detected: {retained_kb:.2f} KB retained after 500 teardowns "
            f"(peak: {peak_kb:.2f} KB)"
        )

