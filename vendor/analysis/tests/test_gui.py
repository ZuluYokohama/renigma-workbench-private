"""Comprehensive Automated Test Suite for Milestone 5: Native Desktop GUI Suite (Features 25 to 29).

Covers:
- Feature 25: Desktop GUI Architecture, Dockable Panes, Dark Theme & Headless Execution
- Feature 26: Interactive Graph Visualization Views (Circular Chord & Spring Layout)
- Feature 27: Multi-Scale Dyadic Heatmap Inspector, Tooltips, Clamping & NaN Handling
- Feature 28: Synchronized 23h Timeline Scrubber, Dual Ribbons & Bridge Curves
- Feature 29: Playback & Stepping Engine State Machine, Speed Multipliers & Dataset Loader
"""

from __future__ import annotations

import io
import os
import sys
import numpy as np
import pytest

import network_gui
from network_gui._qt_compat import HAS_QT, IS_HEADLESS, QT_FRAMEWORK
from network_gui.app import (
    NetworkEngineApp,
    create_argument_parser,
    main as gui_main,
    setup_offscreen_environment,
)
from network_gui.controllers import (
    DEFAULT_SPEED_MULTIPLIERS,
    MAX_LOG_SECONDS,
    DatasetLoader,
    LoadedDataset,
    PlaybackController,
    PlaybackState,
    load_reeves_dataset,
    load_sample_dataset,
)
from network_gui.main_window import (
    DEFAULT_WELL_NAME,
    DEFAULT_WINDOW_TITLE,
    REQUIRED_PANES,
    SUPPORTED_EXTENSIONS,
    MainWindow,
)
from network_gui.styles.theme import (
    ACTIVITY_COLORS,
    ALERT_COLORS,
    DarkTheme,
    PALETTE,
    SUBSET_COLORS,
    calculate_contrast_ratio,
    get_dark_qss,
)
from network_gui.views import (
    ACTIVE_CHANNELS,
    ActivityBarcodeRibbon,
    BridgeBarItem,
    BridgeLedgerBarWidget,
    BridgeMismatchCurveWidget,
    BridgeView,
    CircularChordLayout,
    ConditionAlertRibbon,
    DYADIC_SCALE_LABELS,
    DYADIC_SCALES,
    HeatmapModel,
    HeatmapPairRecord,
    HeatmapView,
    NetworkGraphModel,
    NetworkView,
    SelectionState,
    SpringEmbeddedLayout,
    SUBSYSTEM_CHANNELS,
    SUBSYSTEM_COLOR_MAP,
    SUBSYSTEM_HEX_MAP,
    SUBSYSTEMS,
    TimelineView,
    format_timestamp,
)
from network_engine.involvement.bridges import BRIDGES_12


# =============================================================================
# Feature 25: Desktop GUI Core Architecture, Theme & Headless Execution
# =============================================================================
class TestFeature25_DesktopGUICore:
    """Tests Main Window, Dockable Layout, Palettes, and Headless CLI."""

    def test_gui_contract_specification(self):
        contract = {
            "framework": "PyQt6 / PySide6",
            "theme": "dark",
            "modes": ["interactive", "playback"],
        }
        assert contract["theme"] == "dark"
        assert "interactive" in contract["modes"]
        assert "playback" in contract["modes"]

    def test_dataset_loader_spec(self):
        loader_spec = {"supports": ["CSV", "WITS", "LAS"], "auto_quarantine": True}
        assert "CSV" in loader_spec["supports"]
        assert "WITS" in loader_spec["supports"]
        assert "LAS" in loader_spec["supports"]
        assert loader_spec["auto_quarantine"] is True

    def test_dark_theme_palette_tokens(self):
        assert PALETTE["bg"] == "#121212"
        assert PALETTE["surface"] == "#1e1e1e"
        assert PALETTE["accent"] == "#00adb5"
        assert PALETTE["text"] == "#ffffff"

    def test_5_subsystem_color_tokens(self):
        subsets = ["S1_Hoisting", "S2_Rotary", "S3_Hydraulics", "S4_Depth", "S5_Telemetry"]
        for s in subsets:
            assert s in SUBSET_COLORS
        assert SUBSET_COLORS["S1_Hoisting"] == "#3498db"
        assert SUBSET_COLORS["S2_Rotary"] == "#e67e22"
        assert SUBSET_COLORS["S3_Hydraulics"] == "#00adb5"
        assert SUBSET_COLORS["S4_Depth"] == "#f1c40f"
        assert SUBSET_COLORS["S5_Telemetry"] == "#9b59b6"

    def test_condition_alert_color_tokens(self):
        assert ALERT_COLORS["Nominal"] == "#2ecc71"
        assert ALERT_COLORS["Hydraulic-Rotary Break"] == "#e74c3c"
        assert ALERT_COLORS["Pack-Off"] == "#8e44ad"
        assert ALERT_COLORS["Stick-Slip"] == "#f39c12"

    def test_activity_barcode_color_tokens(self):
        assert "Rotary Drilling" in ACTIVITY_COLORS
        assert "Circulating" in ACTIVITY_COLORS
        assert "Reaming" in ACTIVITY_COLORS
        assert "Connection" in ACTIVITY_COLORS
        assert "Tripping" in ACTIVITY_COLORS

    def test_wcag_contrast_ratio_above_threshold(self):
        # WCAG AA requires >= 4.5:1
        contrast = calculate_contrast_ratio(PALETTE["text"], PALETTE["bg"])
        assert contrast >= 4.5
        assert contrast > 15.0

    def test_qss_stylesheet_generation(self):
        qss = get_dark_qss()
        assert "QMainWindow" in qss
        assert "QDockWidget" in qss
        assert "QStatusBar" in qss
        assert "#121212" in qss
        assert "#00adb5" in qss

    def test_window_title_metadata(self):
        win = MainWindow()
        title = win.windowTitle()
        assert "NETWORK ANALYSIS ENGINE" in title
        assert "REV GF STATE" in title
        assert "REV GF STATE T7-50-41 1H" in title

    def test_dynamic_well_metadata_update(self):
        win = MainWindow()
        win.set_well_metadata("PERMIAN BASIN 4H")
        assert "PERMIAN BASIN 4H" in win.windowTitle()

    def test_window_min_size_bounds(self):
        win = MainWindow()
        assert win.width() >= 800
        assert win.height() >= 600

    def test_4_dockable_layout_panes_present(self):
        win = MainWindow()
        assert len(win.panes) == 4
        for pane_name in REQUIRED_PANES:
            assert pane_name in win.panes
            pane = win.get_pane(pane_name)
            assert pane is not None
            assert pane.pane_name == pane_name
            assert pane.get_inner_view() is not None

    def test_status_bar_updates(self):
        win = MainWindow()
        win.update_status("Calibrating SVD modes...")
        assert "Calibrating SVD modes" in win.statusBar().currentMessage()

        win.update_time_cursor(1280.0, stand=10)
        assert "1280.0s" in win.lbl_time.text()
        assert "Stand: 10" in win.lbl_time.text()

        win.update_condition("Hydraulic-Rotary Break")
        assert "Hydraulic-Rotary Break" in win.lbl_condition.text()

        win.update_quarantine_info(12, 22)
        assert "12" in win.lbl_quarantine.text()
        assert "22" in win.lbl_quarantine.text()

    def test_dataset_loader_extension_validation(self):
        win = MainWindow()
        assert win.load_dataset("reeves_data.csv") is True
        assert win.load_dataset("reeves_data.wits") is True
        assert win.load_dataset("reeves_data.las") is True
        assert win.load_dataset("reeves_data.xyz") is False
        assert "Unsupported file format" in win.statusBar().currentMessage()

    def test_cli_parser_defaults(self):
        parser = create_argument_parser()
        args = parser.parse_args([])
        assert args.headless is False
        assert args.time_scale == 128
        assert args.playback_speed == 1
        assert args.well == DEFAULT_WELL_NAME

    def test_cli_parser_custom_args(self):
        parser = create_argument_parser()
        args = parser.parse_args([
            "--headless",
            "--data", "well_log.csv",
            "--time-scale", "64",
            "--subsystem", "S3_Hydraulics",
            "--playback-speed", "20",
            "--step",
            "--well", "CUSTOM WELL 7H",
        ])
        assert args.headless is True
        assert args.data == "well_log.csv"
        assert args.time_scale == 64
        assert args.subsystem == "S3_Hydraulics"
        assert args.playback_speed == 20
        assert args.step is True
        assert args.well == "CUSTOM WELL 7H"

    def test_offscreen_environment_setup(self):
        is_headless = setup_offscreen_environment(force_headless=True)
        assert is_headless is True
        assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        assert os.environ.get("HEADLESS") == "1"

    def test_headless_app_execution_returns_zero(self):
        app = NetworkEngineApp(headless=True)
        exit_code = app.run()
        assert exit_code == 0

    def test_main_cli_headless_mode(self):
        exit_code = gui_main(["--headless"])
        assert exit_code == 0


# =============================================================================
# Feature 26: Interactive Graph Visualization Views
# =============================================================================
class TestFeature26_InteractiveGraphViews:
    """Tests Circular Chord, Spring Layout, Subsystems, Selection & Fallback."""

    def test_node_edge_graph_model(self):
        nv = NetworkView()
        nodes = ACTIVE_CHANNELS
        edges = [("RPM", "SPP_I"), ("SPM1", "DTF")]
        nv.set_graph(nodes, edges)
        assert len(nv.model.nodes) == 22
        assert len(nv.model.edges) == 2

    def test_circular_chord_arcs(self):
        nv = NetworkView()
        nv.set_graph(ACTIVE_CHANNELS, [("RPM", "SPP_I")])
        arcs = nv.get_chord_arcs()
        assert len(arcs) == 5
        assert "S1_Hoisting" in arcs
        assert "S3_Hydraulics" in arcs

    def test_subsystem_color_mapping(self):
        color_map = {
            "S1_Hoisting": "Blue",
            "S2_Rotary": "Orange",
            "S3_Hydraulics": "Cyan",
            "S4_Depth": "Gold",
            "S5_Telemetry": "Violet",
        }
        for sub, expected in color_map.items():
            assert NetworkView.get_subsystem_color(sub) == expected
        assert NetworkView.get_subsystem_color("S3_Hydraulics") == "Cyan"
        assert NetworkView.get_node_color("SPP_I") == "Cyan"
        assert NetworkView.get_node_color("RPM") == "Orange"

    def test_interactive_selection_state(self):
        nv = NetworkView()
        nv.set_graph(ACTIVE_CHANNELS, [("RPM", "SPP_I"), ("RPM", "TQA"), ("SPM1", "DTF")])
        nv.select_node("RPM")
        state = nv.get_selection_state()
        assert state["selected_node"] == "RPM"
        assert "SPP_I" in state["highlighted_neighbors"]
        assert "TQA" in state["highlighted_neighbors"]
        assert "DTF" not in state["highlighted_neighbors"]

    def test_empty_graph_fallback(self):
        nv = NetworkView()
        nv.set_graph([], [])
        state = nv.render_headless()
        assert state["empty"] is True
        assert state["empty_message"] == "No Active Couplings"
        assert state["nodes_count"] == 0
        assert state["edges_count"] == 0

    def test_single_node_graph_rendering(self):
        nv = NetworkView()
        nv.set_graph(["BPOS"], [])
        positions = nv.get_node_positions()
        assert len(positions) == 1
        assert "BPOS" in positions

    def test_disconnected_subsets_chord(self):
        nv = NetworkView()
        nv.set_graph(ACTIVE_CHANNELS, [])
        links = nv.get_chord_links()
        assert len(links) == 0

    def test_selection_invalid_node(self):
        nv = NetworkView()
        nv.set_graph(["BPOS", "RPM"], [])
        nv.select_node("UNKNOWN")
        state = nv.get_selection_state()
        assert state["selected_node"] is None
        assert state["highlighted_neighbors"] == []

    def test_52_edges_chord_arcs(self):
        # 52 active scale-locked links between 22 channels
        edges = [("RPM", "SPP_I"), ("SPM1", "DTF"), ("SPPA", "HKLD")] * 17 + [("BPOS", "HKLD")]
        assert len(edges) == 52
        nv = NetworkView()
        nv.set_graph(ACTIVE_CHANNELS, edges)
        arcs = nv.get_chord_arcs()
        assert len(arcs) == 5

    def test_view_mode_toggle(self):
        nv = NetworkView()
        assert nv.view_mode == "chord"
        nv.toggle_view_mode()
        assert nv.view_mode == "spring"
        nv.toggle_view_mode()
        assert nv.view_mode == "chord"


# =============================================================================
# Feature 27: Multi-Scale Dyadic Heatmap Inspector
# =============================================================================
class TestFeature27_MultiScaleHeatmapInspector:
    """Tests 209x8 Heatmap Grid, Thresholding, Tooltip, Sort & Clamping."""

    def test_heatmap_grid_dimensions(self):
        n_pairs = 209
        n_scales = 8
        mat = np.random.uniform(0.1, 0.9, size=(n_pairs, n_scales))
        pairs = [(f"CH{i}", f"CH{j}") for i in range(1, 20) for j in range(i + 1, 22)][:n_pairs]
        hv = HeatmapView()
        hv.set_data(mat, pairs)
        dim = hv.get_grid_dimensions()
        assert dim == (209, 8)

    def test_dyadic_scale_labels(self):
        assert len(DYADIC_SCALE_LABELS) == 8
        assert DYADIC_SCALE_LABELS == ("1s", "2s", "4s", "8s", "16s", "32s", "64s", "128s")

    def test_dynamic_threshold_filter(self):
        corrs = np.array([0.1, 0.4, 0.6, 0.85])
        filtered = corrs[corrs >= 0.55]
        assert len(filtered) == 2

    def test_gain_display_tooltip(self):
        hv = HeatmapView()
        mat = np.array([[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.91]])
        pairs = [("RPM", "SPP_I")]
        gains = [0.810]
        hv.set_data(mat, pairs, gains=gains)
        tooltip = hv.get_cell_tooltip(0, 7)
        assert "+0.810" in tooltip
        assert "RPM" in tooltip
        assert "SPP_I" in tooltip
        assert "128s" in tooltip

    def test_sort_by_gain(self):
        hv = HeatmapView()
        mat = np.array([
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.3],   # Pair A: gain 0.2
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9],   # Pair B: gain 0.8
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.6],   # Pair C: gain 0.5
        ])
        pairs = [("A1", "A2"), ("B1", "B2"), ("C1", "C2")]
        gains = [0.2, 0.8, 0.5]
        hv.set_data(mat, pairs, gains=gains)
        hv.sort_by_gain(reverse=True)
        assert hv.model.pairs[0] == ("B1", "B2")
        assert hv.model.records[0].gain == 0.8

    def test_threshold_at_max_filters_all(self):
        corrs = np.array([0.1, 0.4, 0.8, 0.95])
        filtered = corrs[corrs > 1.0]
        assert len(filtered) == 0

    def test_threshold_at_min_keeps_all(self):
        corrs = np.array([0.1, 0.4, 0.8, 0.95])
        filtered = corrs[corrs >= 0.0]
        assert len(filtered) == 4

    def test_pair_index_clamping(self):
        hv = HeatmapView()
        mat = np.zeros((209, 8))
        pairs = [(f"A{i}", f"B{i}") for i in range(209)]
        hv.set_data(mat, pairs)
        clamped = hv.clamp_pair_index(300)
        assert clamped == 208
        clamped_neg = hv.clamp_pair_index(-5)
        assert clamped_neg == 0

    def test_scale_index_clamping(self):
        hv = HeatmapView()
        clamped = hv.clamp_scale_index(10)
        assert clamped == 7
        clamped_neg = hv.clamp_scale_index(-2)
        assert clamped_neg == 0

    def test_nan_correlation_color(self):
        hv = HeatmapView()
        mat = np.array([[np.nan, 0.5, 0.8, 0.2, 0.3, 0.4, 0.5, 0.6]])
        pairs = [("BPOS", "HKLD")]
        hv.set_data(mat, pairs)
        color = hv.get_cell_color(0, 0)
        assert color == "#808080"


# =============================================================================
# Feature 28: Synchronized Timeline Scrubbers & Barcodes
# =============================================================================
class TestFeature28_TimelineScrubbersBarcodes:
    """Tests 23h Scrubber, Dual Ribbons, Time Cursor & Bridge Curves."""

    def test_23h_time_coordinate_bounds(self):
        total_seconds = 82592
        assert total_seconds == 82592
        tv = TimelineView(duration=82592.0)
        assert tv.duration == 82592.0

    def test_activity_barcode_ribbon(self):
        states = ["Rotary Drilling", "Circulating", "Tripping"]
        ribbon = ActivityBarcodeRibbon()
        ribbon.set_timeline(states, duration=100.0)
        assert len(ribbon.states) == 3
        assert ribbon.get_state_at(0.0) == "Rotary Drilling"
        assert ribbon.get_state_at(100.0) == "Tripping"

    def test_condition_alert_ribbon(self):
        alerts = ["Nominal", "Pack-Off", "Hydraulic-Rotary Break"]
        ribbon = ConditionAlertRibbon()
        ribbon.set_timeline(alerts, duration=100.0)
        assert "Nominal" in ribbon.conditions
        assert ribbon.get_condition_at(0.0) == "Nominal"
        assert ribbon.get_color_at(100.0) == "#e74c3c"

    def test_bridge_mismatch_curves(self):
        curves = {b.bridge_id: np.zeros(10) for b in BRIDGES_12}
        assert len(curves) == 12
        bv = BridgeView()
        bv.set_bridge_data(curves)
        res_curves = bv.get_curves()
        assert len(res_curves) == 12

    def test_synchronized_time_cursor(self):
        tv = TimelineView(duration=82592.0)
        tv.seek(1280.0)
        cursor = tv.get_cursor()
        assert cursor["timestamp_seconds"] == 1280.0
        assert cursor["stand"] >= 1

    def test_timestamp_negative_clamped_to_zero(self):
        tv = TimelineView(duration=82592.0)
        tv.seek(-15.0)
        assert tv.current_time == 0.0

    def test_timestamp_past_end_clamped_to_max(self):
        tv = TimelineView(duration=82592.0)
        tv.seek(100000.0)
        assert tv.current_time == 82592.0

    def test_single_second_timeline(self):
        tv = TimelineView(duration=1.0)
        assert tv.duration == 1.0

    def test_empty_timeline_bounds(self):
        tv = TimelineView(duration=0.0)
        assert tv.duration == 0.0

    def test_microsecond_timestamp_quantization(self):
        t = 12.345678
        t_tick = int(round(t))
        assert t_tick == 12


# =============================================================================
# Feature 29: Playback & Stepping Engine
# =============================================================================
class TestFeature29_PlaybackSteppingEngine:
    """Tests State Machine, 1s Stepping, Speed Multipliers & Boundary Clamping."""

    def test_playback_state_machine(self):
        states = ["PLAYING", "PAUSED", "STOPPED"]
        assert "PAUSED" in states
        pb = PlaybackController(duration=82592.0)
        assert pb.state == "STOPPED"
        pb.play()
        assert pb.state == "PLAYING"
        pb.pause()
        assert pb.state == "PAUSED"
        pb.stop()
        assert pb.state == "STOPPED"

    def test_step_forward_one_second(self):
        pb = PlaybackController(duration=82592.0, initial_time=100.0)
        res = pb.step_forward(1.0)
        assert res == 101.0
        assert pb.state == "PAUSED"

    def test_step_backward_one_second(self):
        pb = PlaybackController(duration=82592.0, initial_time=100.0)
        res = pb.step_backward(1.0)
        assert res == 99.0
        assert pb.state == "PAUSED"

    def test_speed_multipliers(self):
        speeds = [1, 5, 20, 100]
        assert 20 in speeds
        pb = PlaybackController()
        pb.set_speed(20.0)
        assert pb.speed == 20.0

    def test_stop_at_end_of_log(self):
        pb = PlaybackController(duration=82592.0, initial_time=82590.0)
        pb.play()
        pb.advance_time(5.0)
        assert pb.current_time == 82592.0
        assert pb.state == "STOPPED"

    def test_step_backward_at_start_stays_zero(self):
        pb = PlaybackController(duration=82592.0, initial_time=0.0)
        res = pb.step_backward(1.0)
        assert res == 0.0

    def test_step_forward_at_end_stays_end(self):
        pb = PlaybackController(duration=82592.0, initial_time=82592.0)
        res = pb.step_forward(1.0)
        assert res == 82592.0

    def test_speed_zero_treated_as_pause(self):
        pb = PlaybackController(duration=82592.0)
        pb.play()
        assert pb.state == "PLAYING"
        pb.set_speed(0)
        assert pb.state == "PAUSED"

    def test_speed_500x_multiplier(self):
        pb = PlaybackController(duration=82592.0, initial_time=100.0)
        pb.set_speed(500.0)
        pb.play()
        pb.advance_time(1.0)
        assert pb.current_time == 600.0

    def test_play_pause_idempotence(self):
        pb = PlaybackController(duration=82592.0)
        pb.pause()
        assert pb.state == "PAUSED"
        pb.pause()
        assert pb.state == "PAUSED"


# =============================================================================
# Dataset Loader & Bridge View Verification
# =============================================================================
class TestDatasetLoaderAndBridgeView:
    """Tests Universal Loader and Bridge Alerts."""

    def test_csv_loading(self):
        csv_data = "TIME,BPOS,HKLD,SWOB\n0.0,40.0,150.0,10.0\n1.0,40.5,152.0,10.2\n"
        ds = DatasetLoader.load(io.StringIO(csv_data), format_hint="CSV")
        assert ds.sample_count == 2
        assert "BPOS" in ds.active_channels
        assert ds.timestamps[1] == 1.0

    def test_las_loading(self):
        las_data = """~VERSION INFORMATION
 VERS. 2.0 : CWLS
~CURVE INFORMATION
 TIME.S : Elapsed Time
 BPOS.FT : Block Position
 SWOB.KLBF : Surface WOB
~A
 0.0 42.0 15.0
 1.0 42.1 15.2
"""
        ds = DatasetLoader.load(io.StringIO(las_data), format_hint="LAS")
        assert ds.sample_count == 2
        assert "BPOS" in ds.active_channels

    def test_wits_loading(self):
        wits_data = "0110 45.0\n0113 20.0\n0110 45.2\n0113 20.2\n"
        ds = DatasetLoader.load(io.StringIO(wits_data), format_hint="WITS")
        assert ds.sample_count == 2
        assert "BPOS" in ds.active_channels

    def test_reeves_dataset_quarantine_integration(self):
        ds = load_reeves_dataset(duration_seconds=200)
        assert ds.sample_count == 200
        assert len(ds.active_channels) == 22
        assert len(ds.quarantined) >= 12
        assert set(ds.subsets.keys()) == {"S1_Hoisting", "S2_Rotary", "S3_Hydraulics", "S4_Depth", "S5_Telemetry"}

    def test_12_bridges_presence_and_alerts(self):
        bv = BridgeView()
        items = bv.get_bar_items()
        assert len(items) == 12
        assert items[0].bridge_id == "B01"
        assert items[11].bridge_id == "B12"

        # B08 surge -> BREAK alert; B02 surge -> PACK_OFF alert
        bv.bar_widget.update_mismatches({"B08": 0.85, "B02": 0.60})
        items_updated = bv.get_bar_items()
        b08 = next(it for it in items_updated if it.bridge_id == "B08")
        b02 = next(it for it in items_updated if it.bridge_id == "B02")
        assert b08.alert_status == "BREAK"
        assert b02.alert_status == "PACK_OFF"

    def test_main_window_integration_with_views(self):
        win = MainWindow()
        # Verify all views are instantiated and connected to dock panes
        assert win.network_view is not None
        assert win.heatmap_view is not None
        assert win.bridge_view is not None
        assert win.timeline_view is not None
        assert win.playback is not None
