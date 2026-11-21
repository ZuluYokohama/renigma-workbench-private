"""Native Tkinter Desktop GUI Window for Network Analysis Engine.

Provides a full interactive native desktop suite powered by Tcl/Tk 9.0 (tkinter + ttk)
when PyQt6/PySide6 is not installed in the Python environment, rendering:
  1. Live Rig & Relational Network Suite:
     - Circular Chord & Force-Directed Spring Network Views (5 physical subsets S1-S5)
     - 2D Multi-Scale Dyadic Correlation Heatmap (1s to 128s) with Structural Gain
     - 12 Physical Bridge Ledgers (Weight W_a vs Relational Mismatch |Delta z_a|)
     - Synchronized 23h Timeline Scrubber, Subsystem Involvement W_G(t), Activity & Condition Barcodes
  2. 4-Level Iterated Line-Graph Structural Hierarchy (L0 -> L1 -> L2 -> L3) & 4 Affinity Families
     (Mutual Information, Ridge Partial Correlation, Adaptive RBF Geometry, GF(2) Persistent Homology)
  3. Cellular Sheaf Process-Graph Base Space & Local Structure-Graph Stalk Cocycle Explorer
"""

from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from network_engine import affinity as aff_mod
from network_engine import spectral as spec_mod
from network_engine.hierarchy import HierarchyGraph, build_4level_hierarchy
from network_engine.inbound import RawSpec, configure
from network_engine.involvement import (
    BRIDGES_12,
    ActivityTimeline,
    BridgeLedgerTimeline,
    ConditionTimeline,
    InvolvementTrajectory,
    classify_conditions_vectorized,
    compute_bridge_ledgers_vectorized,
    compute_involvement_trajectories_vectorized,
    decode_activity_barcode_vectorized,
)
from network_engine.multiscale import (
    DYADIC_SCALES,
    NOMINAL_52_BENCHMARKS,
    ScaleSearchResults,
    exhaustive_scale_search,
)
from network_engine.sheaf import (
    build_toy_bead_chain_sheaf,
    find_minimum_cost_unfolding_path,
    rank_unfolding_paths,
    verify_loop_closure,
)
from network_gui.controllers.loader import DatasetLoader, LoadedDataset
from network_gui.controllers.playback import PlaybackController
from network_gui.styles.theme import ACTIVITY_COLORS, ALERT_COLORS, PALETTE, SUBSET_COLORS
from network_gui.views.network_view import (
    ACTIVE_CHANNELS,
    CHANNEL_TO_SUBSYSTEM,
    SUBSYSTEMS,
    SUBSYSTEM_HEX_MAP,
    CircularChordLayout,
    SpringEmbeddedLayout,
)
from network_gui.views.timeline_view import format_timestamp


def ensure_display_environment() -> bool:
    """Ensures X11/Xwayland DISPLAY is configured on Linux desktops if unset."""
    if os.environ.get("DISPLAY"):
        return True
    x11_dir = Path("/tmp/.X11-unix")
    if x11_dir.is_dir():
        sockets = sorted(x11_dir.glob("X*"))
        for sock in sockets:
            num = sock.name[1:]
            if num.isdigit():
                os.environ["DISPLAY"] = f":{num}"
                return True
    if os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False


def _corr_to_hex(val: float) -> str:
    """Maps |r| in [0, 1] to a dark-theme Viridis/Amber-Cyan hex color."""
    if not np.isfinite(val):
        return "#3a3a3a"
    v = float(np.clip(abs(val), 0.0, 1.0))
    if v < 0.20:
        return "#1b2636"
    if v < 0.40:
        return "#1f4e5f"
    if v < 0.55:
        return "#007f8c"
    if v < 0.70:
        return "#00adb5"
    if v < 0.82:
        return "#2ecc71"
    if v < 0.90:
        return "#f1c40f"
    return "#e67e22"


class TkNetworkDesktopWindow:
    """Full native Tkinter desktop suite for the Network Analysis Engine."""

    def __init__(
        self,
        well_name: str = "REV GF STATE T7-50-41 1H",
        initial_data_path: Optional[str] = None,
        initial_scale: int = 128,
        initial_subsystem: Optional[str] = None,
        initial_speed: int = 1,
        start_paused: bool = False,
    ) -> None:
        self.root = tk.Tk()
        self.well_name = well_name
        self.root.title(f"NETWORK ANALYSIS ENGINE — [Well: {self.well_name}]")
        self.root.geometry("1460x920")
        self.root.minsize(1080, 720)
        self.root.configure(bg=PALETTE["bg"])

        # Analytical state
        self.dataset: Optional[LoadedDataset] = None
        self.scale_results: Optional[ScaleSearchResults] = None
        self.involvement: Optional[InvolvementTrajectory] = None
        self.bridge_timeline: Optional[BridgeLedgerTimeline] = None
        self.activity_timeline: Optional[ActivityTimeline] = None
        self.condition_timeline: Optional[ConditionTimeline] = None
        self.hierarchy_levels: List[HierarchyGraph] = []
        self.affinity_cache: Dict[str, Tuple[np.ndarray, List[Any], Dict[str, Any]]] = {}

        # Interactive UI variables
        self.view_mode_var = tk.StringVar(value="chord")
        self.link_source_var = tk.StringVar(value="nominal")  # "nominal" or "empirical"
        self.scale_choice_var = tk.StringVar(value="Peak L*" if initial_scale == 128 else f"{initial_scale}s")
        self.subsystem_var = tk.StringVar(value=initial_subsystem or "All Subsystems")
        self.threshold_var = tk.DoubleVar(value=0.55)
        self.speed_var = tk.StringVar(value=f"{initial_speed}x")
        self.affinity_family_var = tk.StringVar(value="Mutual Information")
        self.sheaf_scrambled_var = tk.BooleanVar(value=False)

        self.selected_node: Optional[str] = None
        self.highlighted_pair: Optional[Tuple[str, str]] = None
        self.selected_sheaf_state: str = "S3_native"
        self._node_hitboxes: Dict[str, Tuple[float, float, float]] = {}
        self._heatmap_row_pairs: List[Tuple[str, str]] = []
        self._sheaf_node_hitboxes: Dict[str, Tuple[float, float, float]] = {}
        self._slider_updating: bool = False
        self._after_id: Optional[str] = None

        self.playback = PlaybackController(duration=82592.0)
        self.playback.set_speed(float(initial_speed))

        self._configure_ttk_styles()
        self._build_layout()

        # Load dataset (user path if supplied and exists, else canonical Reeves 23h well)
        if initial_data_path and Path(initial_data_path).exists():
            self._load_file_path(Path(initial_data_path))
        else:
            self._load_reeves_demo()

        if not start_paused:
            self.status_msg_var.set(
                "Ready — Click nodes on the Chord/Spring graph, scrub the 23h timeline, or jump to structural breaks."
            )

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -------------------------------------------------------------------------
    # Styling & Layout Construction
    # -------------------------------------------------------------------------
    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        bg = PALETTE["bg"]
        surf = PALETTE["surface"]
        acc = PALETTE["accent"]
        fg = PALETTE["text"]

        style.configure(".", background=bg, foreground=fg, fieldbackground=surf, bordercolor="#333333")
        style.configure("TFrame", background=bg)
        style.configure("Surface.TFrame", background=surf)
        style.configure("TLabel", background=bg, foreground=fg, font=("DejaVu Sans", 9))
        style.configure("Surface.TLabel", background=surf, foreground=fg, font=("DejaVu Sans", 9))
        style.configure("Header.TLabel", background=surf, foreground=acc, font=("DejaVu Sans", 10, "bold"))
        style.configure("Title.TLabel", background=bg, foreground="#ffffff", font=("DejaVu Sans", 11, "bold"))
        style.configure(
            "TButton",
            background="#263238",
            foreground="#ffffff",
            padding=(8, 4),
            font=("DejaVu Sans", 9),
        )
        style.map("TButton", background=[("active", acc), ("pressed", "#007f8c")])
        style.configure(
            "Accent.TButton",
            background="#007f8c",
            foreground="#ffffff",
            padding=(9, 4),
            font=("DejaVu Sans", 9, "bold"),
        )
        style.map("Accent.TButton", background=[("active", acc)])
        style.configure("TCombobox", fieldbackground=surf, background="#263238", foreground=fg)
        style.map("TCombobox", fieldbackground=[("readonly", surf)], foreground=[("readonly", fg)])
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#1e1e1e",
            foreground="#b0bec5",
            padding=(14, 6),
            font=("DejaVu Sans", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#007f8c"), ("active", "#263238")],
            foreground=[("selected", "#ffffff"), ("active", "#ffffff")],
        )

    def _build_layout(self) -> None:
        # 1. Top Command Toolbar
        top_bar = ttk.Frame(self.root, style="Surface.TFrame", padding=(10, 6))
        top_bar.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(6, 3))

        self.title_lbl = ttk.Label(
            top_bar,
            text=f"NETWORK ANALYSIS ENGINE  |  Well: {self.well_name}",
            style="Header.TLabel",
        )
        self.title_lbl.pack(side=tk.LEFT, padx=(2, 14))

        ttk.Button(top_bar, text="Load CSV / LAS / WITS...", style="Accent.TButton", command=self._on_open_file).pack(
            side=tk.LEFT, padx=3
        )
        ttk.Button(top_bar, text="Reeves 23h Well", command=self._load_reeves_demo).pack(side=tk.LEFT, padx=3)

        self.btn_mode = ttk.Button(top_bar, text="Layout: Circular Chord", command=self._toggle_graph_mode)
        self.btn_mode.pack(side=tk.LEFT, padx=(12, 3))

        self.btn_source = ttk.Button(top_bar, text="Links: Guide 52-Link Web", command=self._toggle_link_source)
        self.btn_source.pack(side=tk.LEFT, padx=3)

        ttk.Label(top_bar, text="Scale:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(10, 3))
        scale_cb = ttk.Combobox(
            top_bar,
            textvariable=self.scale_choice_var,
            values=["Peak L*", "1s", "2s", "4s", "8s", "16s", "32s", "64s", "128s"],
            width=8,
            state="readonly",
        )
        scale_cb.pack(side=tk.LEFT, padx=2)
        scale_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_all_views())

        ttk.Label(top_bar, text="Subset:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(10, 3))
        sub_cb = ttk.Combobox(
            top_bar,
            textvariable=self.subsystem_var,
            values=["All Subsystems"] + list(SUBSYSTEMS),
            width=14,
            state="readonly",
        )
        sub_cb.pack(side=tk.LEFT, padx=2)
        sub_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_all_views())

        ttk.Label(top_bar, text="|r| >=", style="Surface.TLabel").pack(side=tk.LEFT, padx=(10, 3))
        self.lbl_thresh_val = ttk.Label(top_bar, text="0.55", style="Header.TLabel")
        thresh_scale = tk.Scale(
            top_bar,
            from_=0.15,
            to=0.90,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.threshold_var,
            showvalue=False,
            length=90,
            bg=PALETTE["surface"],
            fg="#ffffff",
            highlightthickness=0,
            troughcolor="#121212",
            activebackground=PALETTE["accent"],
            command=self._on_threshold_changed,
        )
        thresh_scale.pack(side=tk.LEFT, padx=2)
        self.lbl_thresh_val.pack(side=tk.LEFT, padx=(2, 4))

        # 2. Central Notebook Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=3)

        self.tab_dashboard = ttk.Frame(self.notebook)
        self.tab_hierarchy = ttk.Frame(self.notebook)
        self.tab_sheaf = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_dashboard, text=" 1. Live Rig & Relational Network Suite ")
        self.notebook.add(self.tab_hierarchy, text=" 2. 4-Level Hierarchy (L0->L3) & 4 Affinity Families ")
        self.notebook.add(self.tab_sheaf, text=" 3. Cellular Sheaf Process Stalks & Cocycle Gate ")
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self._refresh_all_views())

        self._build_tab_dashboard()
        self._build_tab_hierarchy()
        self._build_tab_sheaf()

        # 3. Bottom Status Bar
        status_frame = ttk.Frame(self.root, style="Surface.TFrame", padding=(10, 4))
        status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(2, 6))

        self.status_msg_var = tk.StringVar(value="Initializing Network Analysis Engine...")
        self.status_time_var = tk.StringVar(value="Time: 00:00:00 (0.0s) | Stand #1")
        self.status_quar_var = tk.StringVar(value="Active: 22 | Quarantined: 18")
        self.status_cond_var = tk.StringVar(value="Condition: Nominal")

        ttk.Label(status_frame, textvariable=self.status_msg_var, style="Surface.TLabel").pack(side=tk.LEFT)
        self.status_cond_lbl = tk.Label(
            status_frame,
            textvariable=self.status_cond_var,
            bg=PALETTE["surface"],
            fg=ALERT_COLORS["Nominal"],
            font=("DejaVu Sans", 9, "bold"),
            padx=10,
        )
        self.status_cond_lbl.pack(side=tk.RIGHT)
        ttk.Label(status_frame, textvariable=self.status_quar_var, style="Surface.TLabel").pack(
            side=tk.RIGHT, padx=12
        )
        ttk.Label(status_frame, textvariable=self.status_time_var, style="Surface.TLabel").pack(
            side=tk.RIGHT, padx=12
        )

    # -------------------------------------------------------------------------
    # Tab 1: 4-Pane Operational Dashboard
    # -------------------------------------------------------------------------
    def _build_tab_dashboard(self) -> None:
        v_pane = tk.PanedWindow(
            self.tab_dashboard, orient=tk.VERTICAL, bg="#2b2b2b", sashwidth=5, bd=0
        )
        v_pane.pack(fill=tk.BOTH, expand=True)

        top_split = tk.PanedWindow(v_pane, orient=tk.HORIZONTAL, bg="#2b2b2b", sashwidth=5, bd=0)
        bot_split = tk.PanedWindow(v_pane, orient=tk.HORIZONTAL, bg="#2b2b2b", sashwidth=5, bd=0)
        v_pane.add(top_split, stretch="always", minsize=340)
        v_pane.add(bot_split, stretch="always", minsize=270)

        # Pane A (Top-Left): Relational Network & Circular Chord / Spring Topology
        net_frame = ttk.Frame(top_split, style="Surface.TFrame", padding=4)
        top_split.add(net_frame, stretch="always", minsize=460)
        net_hdr = ttk.Frame(net_frame, style="Surface.TFrame")
        net_hdr.pack(fill=tk.X)
        ttk.Label(
            net_hdr,
            text="[TOPOLOGY VIEW] Relational Network & Cross-Subset Couplings (Click Node to Inspect)",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)
        self.node_info_var = tk.StringVar(value="Selected: None (Click any channel node)")
        ttk.Label(net_hdr, textvariable=self.node_info_var, style="Surface.TLabel").pack(side=tk.RIGHT, padx=6)

        self.net_canvas = tk.Canvas(net_frame, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.net_canvas.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.net_canvas.bind("<Configure>", lambda _e: self._draw_network_canvas())
        self.net_canvas.bind("<Button-1>", self._on_network_click)

        # Pane B (Top-Right): Multi-Scale Dyadic Heatmap
        hm_frame = ttk.Frame(top_split, style="Surface.TFrame", padding=4)
        top_split.add(hm_frame, stretch="always", minsize=480)
        hm_hdr = ttk.Frame(hm_frame, style="Surface.TFrame")
        hm_hdr.pack(fill=tk.X)
        ttk.Label(
            hm_hdr,
            text="[DYADIC HEATMAP] Multi-Scale Search (1s -> 128s) Sorted by Structural Gain",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)
        self.hm_info_var = tk.StringVar(value="Click a row to highlight bridge")
        ttk.Label(hm_hdr, textvariable=self.hm_info_var, style="Surface.TLabel").pack(side=tk.RIGHT, padx=6)

        self.hm_canvas = tk.Canvas(hm_frame, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.hm_canvas.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.hm_canvas.bind("<Configure>", lambda _e: self._draw_heatmap_canvas())
        self.hm_canvas.bind("<Button-1>", self._on_heatmap_click)

        # Pane C (Bottom-Left): 12 Physical Bridge Ledgers
        br_frame = ttk.Frame(bot_split, style="Surface.TFrame", padding=4)
        bot_split.add(br_frame, stretch="always", minsize=460)
        br_hdr = ttk.Frame(br_frame, style="Surface.TFrame")
        br_hdr.pack(fill=tk.X)
        ttk.Label(
            br_hdr,
            text="[BRIDGE LEDGER] 12 Physical Bridges: Involvement W_a (Cyan) vs Mismatch |dz| (Crimson)",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)

        self.br_canvas = tk.Canvas(br_frame, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.br_canvas.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.br_canvas.bind("<Configure>", lambda _e: self._draw_bridge_canvas())

        # Pane D (Bottom-Right): Synchronized 23h Timeline, Trajectories & Dual Barcodes
        tl_frame = ttk.Frame(bot_split, style="Surface.TFrame", padding=4)
        bot_split.add(tl_frame, stretch="always", minsize=520)

        tl_hdr = ttk.Frame(tl_frame, style="Surface.TFrame")
        tl_hdr.pack(fill=tk.X)
        ttk.Label(
            tl_hdr,
            text="[23H TIMELINE & BARCODES] W_G(t) Trajectories + 1-Hz Activity & Condition Ribbons",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)
        self.tl_readout_var = tk.StringVar(value="Activity: Rotary Drilling | Alert: Nominal")
        ttk.Label(tl_hdr, textvariable=self.tl_readout_var, style="Surface.TLabel").pack(side=tk.RIGHT, padx=6)

        self.tl_canvas = tk.Canvas(
            tl_frame, bg="#141820", height=165, highlightthickness=1, highlightbackground="#2c3e50"
        )
        self.tl_canvas.pack(fill=tk.BOTH, expand=True, pady=(3, 3))
        self.tl_canvas.bind("<Configure>", lambda _e: self._draw_timeline_canvas())
        self.tl_canvas.bind("<Button-1>", self._on_timeline_canvas_click)
        self.tl_canvas.bind("<B1-Motion>", self._on_timeline_canvas_click)

        # Scrubber Slider
        self.time_slider = tk.Scale(
            tl_frame,
            from_=0,
            to=82592,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=PALETTE["surface"],
            fg="#ffffff",
            highlightthickness=0,
            troughcolor="#0e1116",
            activebackground=PALETTE["accent"],
            command=self._on_slider_scrub,
        )
        self.time_slider.pack(fill=tk.X, padx=4)

        # Playback + Quick Anomaly Jump Controls
        ctrl_row = ttk.Frame(tl_frame, style="Surface.TFrame")
        ctrl_row.pack(fill=tk.X, pady=(3, 1))

        self.btn_play = ttk.Button(ctrl_row, text="Play", style="Accent.TButton", command=self._toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_row, text="<< 1s", command=lambda: self._step_time(-1.0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_row, text=">> 1s", command=lambda: self._step_time(1.0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_row, text="Stop", command=self._stop_time).pack(side=tk.LEFT, padx=2)

        ttk.Label(ctrl_row, text="Speed:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(6, 2))
        sp_cb = ttk.Combobox(
            ctrl_row,
            textvariable=self.speed_var,
            values=["1x", "5x", "20x", "100x"],
            width=5,
            state="readonly",
        )
        sp_cb.pack(side=tk.LEFT, padx=2)
        sp_cb.bind("<<ComboboxSelected>>", self._on_speed_change)

        # Quick Jump to Physical Events
        ttk.Label(ctrl_row, text="Jump:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Button(ctrl_row, text="Conn Spike (120s)", command=lambda: self._seek_to(120.0)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(ctrl_row, text="Bridge Break (270s)", command=lambda: self._seek_to(270.0)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(ctrl_row, text="Pack-Off (405s)", command=lambda: self._seek_to(405.0)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(ctrl_row, text="Stick-Slip (520s)", command=lambda: self._seek_to(520.0)).pack(
            side=tk.LEFT, padx=2
        )

    # -------------------------------------------------------------------------
    # Tab 2: 4-Level Hierarchy (L0->L3) & 4 Affinity Families
    # -------------------------------------------------------------------------
    def _build_tab_hierarchy(self) -> None:
        split = tk.PanedWindow(self.tab_hierarchy, orient=tk.HORIZONTAL, bg="#2b2b2b", sashwidth=5, bd=0)
        split.pack(fill=tk.BOTH, expand=True)

        # Left: L0 -> L1 -> L2 -> L3 Iterated Line-Graph Hierarchy
        left_f = ttk.Frame(split, style="Surface.TFrame", padding=6)
        split.add(left_f, stretch="always", minsize=500)
        ttk.Label(
            left_f,
            text="[4-LEVEL STRUCTURAL HIERARCHY] Iterated Line-Graph Functor (G^0 -> G^1 -> G^2 -> G^3)",
            style="Header.TLabel",
        ).pack(anchor=tk.W, padx=4, pady=2)
        self.hier_summary_var = tk.StringVar(value="Computing L0 -> L3 topological line graphs...")
        ttk.Label(left_f, textvariable=self.hier_summary_var, style="Surface.TLabel").pack(anchor=tk.W, padx=4)

        self.hier_canvas = tk.Canvas(left_f, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.hier_canvas.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.hier_canvas.bind("<Configure>", lambda _e: self._draw_hierarchy_canvas())

        # Right: 4 Relational Affinity Families + Spectral & GF(2) Persistent Homology
        right_f = ttk.Frame(split, style="Surface.TFrame", padding=6)
        split.add(right_f, stretch="always", minsize=500)

        aff_hdr = ttk.Frame(right_f, style="Surface.TFrame")
        aff_hdr.pack(fill=tk.X)
        ttk.Label(
            aff_hdr,
            text="[4 AFFINITY FAMILIES & SPECTRAL / GF(2) HOMOLOGY]",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)

        fam_cb = ttk.Combobox(
            aff_hdr,
            textvariable=self.affinity_family_var,
            values=[
                "Mutual Information",
                "Ridge Partial Correlation",
                "Adaptive RBF Geometry",
                "GF(2) Persistent Homology",
            ],
            width=25,
            state="readonly",
        )
        fam_cb.pack(side=tk.RIGHT, padx=4)
        fam_cb.bind("<<ComboboxSelected>>", lambda _e: self._draw_affinity_canvas())

        self.aff_summary_var = tk.StringVar(value="3-Layer InboundNetwork + Algebraic Invariant Checks")
        ttk.Label(right_f, textvariable=self.aff_summary_var, style="Surface.TLabel").pack(anchor=tk.W, padx=4)

        self.aff_canvas = tk.Canvas(right_f, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.aff_canvas.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.aff_canvas.bind("<Configure>", lambda _e: self._draw_affinity_canvas())

    # -------------------------------------------------------------------------
    # Tab 3: Cellular Sheaf Process Graph & Local Stalk Cocycle Explorer
    # -------------------------------------------------------------------------
    def _build_tab_sheaf(self) -> None:
        split = tk.PanedWindow(self.tab_sheaf, orient=tk.HORIZONTAL, bg="#2b2b2b", sashwidth=5, bd=0)
        split.pack(fill=tk.BOTH, expand=True)

        left_f = ttk.Frame(split, style="Surface.TFrame", padding=6)
        split.add(left_f, stretch="always", minsize=640)

        sh_hdr = ttk.Frame(left_f, style="Surface.TFrame")
        sh_hdr.pack(fill=tk.X)
        ttk.Label(
            sh_hdr,
            text="[CELLULAR SHEAF BASE SPACE] Process Graph States + Local Structure-Graph Stalks",
            style="Header.TLabel",
        ).pack(side=tk.LEFT, padx=4, pady=2)

        self.btn_scramble = ttk.Button(
            sh_hdr,
            text="Inject Scrambled-Edge Control: OFF",
            style="Accent.TButton",
            command=self._toggle_sheaf_scramble,
        )
        self.btn_scramble.pack(side=tk.RIGHT, padx=4)

        self.sheaf_canvas = tk.Canvas(left_f, bg="#141820", highlightthickness=1, highlightbackground="#2c3e50")
        self.sheaf_canvas.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.sheaf_canvas.bind("<Configure>", lambda _e: self._draw_sheaf_canvas())
        self.sheaf_canvas.bind("<Button-1>", self._on_sheaf_click)

        right_f = ttk.Frame(split, style="Surface.TFrame", padding=10)
        split.add(right_f, stretch="always", minsize=400)

        ttk.Label(
            right_f,
            text="Loop-Closure Cocycle Gate & Unfolding Scorer",
            style="Header.TLabel",
        ).pack(anchor=tk.W, pady=(0, 6))

        self.sheaf_report_text = tk.Text(
            right_f,
            bg="#0f131a",
            fg="#e2e8f0",
            font=("DejaVu Sans Mono", 10),
            wrap=tk.WORD,
            padx=12,
            pady=12,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2c3e50",
        )
        self.sheaf_report_text.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------------------
    # Data Ingestion & Analytical Pipeline Execution
    # -------------------------------------------------------------------------
    def _on_open_file(self) -> None:
        filepath = filedialog.askopenfilename(
            parent=self.root,
            title="Select Sensor / Graph Dataset (CSV, LAS, WITS)",
            filetypes=[
                ("Supported Sensor Logs", "*.csv *.las *.wits *.rec"),
                ("CSV Files", "*.csv"),
                ("LAS Well Logs", "*.las"),
                ("WITS Records", "*.wits *.rec"),
                ("All Files", "*.*"),
            ],
        )
        if filepath:
            self._load_file_path(Path(filepath))

    def _load_file_path(self, path: Path) -> None:
        try:
            ds = DatasetLoader.load(path)
            self.well_name = ds.name
            self._run_engine_on_dataset(ds, use_nominal_default=False)
            self.status_msg_var.set(
                f"Loaded '{path.name}' ({ds.sample_count:,} samples, {len(ds.active_channels)} active channels, "
                f"{len(ds.quarantined)} quarantined)"
            )
        except Exception as exc:
            messagebox.showerror("Dataset Load Error", f"Could not load {path.name}:\n{exc}", parent=self.root)

    def _load_reeves_demo(self) -> None:
        ds = DatasetLoader.load_reeves_dataset(duration_seconds=82592)
        self.well_name = ds.name
        self._run_engine_on_dataset(ds, use_nominal_default=True)
        self.status_msg_var.set(
            f"Loaded Reeves Co. Well '{ds.name}' (82,592s x 40 channels -> 22 active, 18 dead/stuck quarantined)"
        )

    def _run_engine_on_dataset(self, ds: LoadedDataset, use_nominal_default: bool = True) -> None:
        self.dataset = ds
        self.root.title(f"NETWORK ANALYSIS ENGINE — [Well: {self.well_name}]")
        self.title_lbl.configure(text=f"NETWORK ANALYSIS ENGINE  |  Well: {self.well_name}")

        # 1. Multi-scale dyadic search over clean analysis window (after initial synthetic anomalies if >= 5000s)
        n_total = ds.sample_count
        start_idx = 600 if n_total > 5000 else 0
        end_idx = min(n_total, start_idx + 4096)
        window_slice = {ch: arr[start_idx:end_idx] for ch, arr in ds.active_channels.items()}
        if len(window_slice) >= 2 and (end_idx - start_idx) >= 16:
            self.scale_results = exhaustive_scale_search(window_slice)
        else:
            self.scale_results = None

        self.link_source_var.set("nominal" if (use_nominal_default and len(ds.active_channels) == 22) else "empirical")
        self._update_link_source_btn_label()

        # 2. Subsystem Involvement W_G(t), 12 Bridges, Activity Barcode & Condition Classification
        self.involvement = compute_involvement_trajectories_vectorized(ds.active_channels)
        self.bridge_timeline = compute_bridge_ledgers_vectorized(ds.active_channels)
        self.activity_timeline = decode_activity_barcode_vectorized(ds.active_channels)
        self.condition_timeline = classify_conditions_vectorized(ds.active_channels)

        # 3. 3-Layer InboundNetwork + 4 Affinity Families cache
        self._compute_affinities(window_slice)

        # 4. Configure timeline duration & hierarchy
        dur = max(1.0, float(ds.total_seconds))
        self.playback = PlaybackController(duration=dur)
        self.playback.set_speed(float(self.speed_var.get().replace("x", "")))
        self.time_slider.configure(to=int(dur))

        self.status_quar_var.set(f"Active: {len(ds.active_channels)} | Quarantined: {len(ds.quarantined)}")
        self._rebuild_hierarchy()
        self._seek_to(0.0)
        self._refresh_all_views()

    def _compute_affinities(self, window_slice: Dict[str, np.ndarray]) -> None:
        self.affinity_cache.clear()
        chs = list(window_slice.keys())
        if len(chs) < 2:
            return
        n_rows = min(256, len(next(iter(window_slice.values()))))
        if n_rows < 32:
            return
        try:
            specs = {ch: RawSpec(values=window_slice[ch][:n_rows]) for ch in chs}
            net = configure(specs, max_landmarks=min(64, n_rows // 2))
            families = [
                ("Mutual Information", lambda: aff_mod.mi_affinity(net)),
                ("Ridge Partial Correlation", lambda: aff_mod.precision_partial(net)),
                ("Adaptive RBF Geometry", lambda: aff_mod.geometry_affinity(net)),
                ("GF(2) Persistent Homology", lambda: aff_mod.homological_affinity(net)),
            ]
            for label, fn in families:
                W, checks = fn()
                lap = spec_mod.laplacian(W)
                tmap, tchecks = spec_mod.topological_map(W, lap)
                self.affinity_cache[label] = (W, list(checks) + list(tchecks), tmap)
        except Exception:
            pass

    def _get_active_edges_and_weights(self) -> Tuple[List[str], List[Tuple[str, str]], Dict[Tuple[str, str], float]]:
        if self.dataset is None:
            return [], [], {}

        all_nodes = list(self.dataset.active_channels.keys())
        sub_filter = self.subsystem_var.get()
        if sub_filter != "All Subsystems":
            nodes = [n for n in all_nodes if CHANNEL_TO_SUBSYSTEM.get(n) == sub_filter]
        else:
            nodes = all_nodes
        node_set = set(nodes)

        thresh = float(self.threshold_var.get())
        scale_sel = self.scale_choice_var.get()
        edges: List[Tuple[str, str]] = []
        weights: Dict[Tuple[str, str], float] = {}

        if self.link_source_var.get() == "nominal":
            # Use canonical 52-link benchmark topology (with optional threshold & scale filtering)
            from network_gui.reeves_demo import CANONICAL_SCALE_LOCKED_LINKS

            bench_lookup: Dict[Tuple[str, str], Tuple[float, int]] = {
                (min(u, v), max(u, v)): (r, sc) for u, v, r, sc in NOMINAL_52_BENCHMARKS
            }
            for u, v in CANONICAL_SCALE_LOCKED_LINKS:
                key = (min(u, v), max(u, v))
                r_val, locked_sc = bench_lookup.get(key, (0.72, 32))
                if scale_sel != "Peak L*":
                    sc_int = int(scale_sel.replace("s", ""))
                    # Attenuate correlation away from locked scale for visual scale exploration
                    ratio = min(sc_int, locked_sc) / max(sc_int, locked_sc)
                    eff_r = r_val * (0.25 + 0.75 * math.sqrt(ratio)) if locked_sc > 1 else r_val
                else:
                    eff_r = r_val
                if eff_r >= thresh and (
                    sub_filter == "All Subsystems" or u in node_set or v in node_set
                ):
                    if u in all_nodes and v in all_nodes:
                        edges.append(key)
                        weights[key] = eff_r
            if sub_filter != "All Subsystems":
                # Include coupled partner nodes across bridges so cross-subset links stay visible
                extra = {x for e in edges for x in e}
                nodes = [n for n in all_nodes if n in node_set or n in extra]
        elif self.scale_results is not None:
            for pair, res_list in self.scale_results.results_by_pair.items():
                u, v = pair
                key = (min(u, v), max(u, v))
                if scale_sel == "Peak L*":
                    val = max(abs(r.r_scale) for r in res_list)
                else:
                    sc_int = int(scale_sel.replace("s", ""))
                    match = [abs(r.r_scale) for r in res_list if r.scale_seconds == sc_int]
                    val = match[0] if match else 0.0
                if val >= thresh and (
                    sub_filter == "All Subsystems" or u in node_set or v in node_set
                ):
                    edges.append(key)
                    weights[key] = float(val)
            if sub_filter != "All Subsystems":
                extra = {x for e in edges for x in e}
                nodes = [n for n in all_nodes if n in node_set or n in extra]

        return nodes, edges, weights

    def _rebuild_hierarchy(self) -> None:
        if self.dataset is None:
            self.hierarchy_levels = []
            return
        nodes, edges, _ = self._get_active_edges_and_weights()
        # Cap edges at 65 for interactive L3 responsiveness if threshold is lowered very far
        capped_edges = edges[:65]
        self.hierarchy_levels = build_4level_hierarchy(list(self.dataset.active_channels.keys()), capped_edges)

    # -------------------------------------------------------------------------
    # Interactive Controls & Callbacks
    # -------------------------------------------------------------------------
    def _toggle_graph_mode(self) -> None:
        new_mode = "spring" if self.view_mode_var.get() == "chord" else "chord"
        self.view_mode_var.set(new_mode)
        self.btn_mode.configure(
            text="Layout: Force Spring" if new_mode == "spring" else "Layout: Circular Chord"
        )
        self._draw_network_canvas()

    def _toggle_link_source(self) -> None:
        cur = self.link_source_var.get()
        self.link_source_var.set("empirical" if cur == "nominal" else "nominal")
        self._update_link_source_btn_label()
        self._rebuild_hierarchy()
        self._refresh_all_views()

    def _update_link_source_btn_label(self) -> None:
        if self.link_source_var.get() == "nominal":
            self.btn_source.configure(text="Links: Guide 52-Link Web")
        else:
            self.btn_source.configure(text="Links: Live Window Search")

    def _on_threshold_changed(self, val: str) -> None:
        self.lbl_thresh_val.configure(text=f"{float(val):.2f}")
        self._rebuild_hierarchy()
        self._refresh_all_views()

    def _toggle_sheaf_scramble(self) -> None:
        new_val = not self.sheaf_scrambled_var.get()
        self.sheaf_scrambled_var.set(new_val)
        self.btn_scramble.configure(
            text=f"Inject Scrambled-Edge Control: {'ON (Fails Gate)' if new_val else 'OFF'}"
        )
        self._draw_sheaf_canvas()

    def _on_speed_change(self, _event: Any = None) -> None:
        sp = float(self.speed_var.get().replace("x", ""))
        self.playback.set_speed(sp)

    def _toggle_play(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
            self.playback.pause()
            self.btn_play.configure(text="Play")
        else:
            self.playback.play()
            self.btn_play.configure(text="Pause")
            self._tick_playback()

    def _tick_playback(self) -> None:
        if self.playback.state != "PLAYING":
            self._after_id = None
            self.btn_play.configure(text="Play")
            return
        sp = float(self.speed_var.get().replace("x", ""))
        next_t = self.playback.current_time + max(1.0, sp * 0.2)
        if next_t >= self.playback.duration:
            self._seek_to(self.playback.duration)
            self.playback.pause()
            self._after_id = None
            self.btn_play.configure(text="Play")
            return
        self._seek_to(next_t)
        self._after_id = self.root.after(100, self._tick_playback)

    def _step_time(self, delta: float) -> None:
        self._seek_to(self.playback.current_time + delta)

    def _stop_time(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.playback.stop()
        self.btn_play.configure(text="Play")
        self._seek_to(0.0)

    def _on_slider_scrub(self, val: str) -> None:
        if self._slider_updating:
            return
        self._seek_to(float(val), update_slider=False)

    def _seek_to(self, t: float, update_slider: bool = True) -> None:
        clamped = max(0.0, min(self.playback.duration, float(t)))
        self.playback.seek(clamped)
        if update_slider:
            self._slider_updating = True
            self.time_slider.set(int(round(clamped)))
            self._slider_updating = False

        idx = int(round(clamped))
        stand = int(clamped // 825.92) + 1
        act_str = "Rotary Drilling"
        cond_str = "Nominal"

        if self.activity_timeline is not None and len(self.activity_timeline.states) > 0:
            i_act = max(0, min(len(self.activity_timeline.states) - 1, idx))
            act_str = str(self.activity_timeline.states[i_act])

        if self.condition_timeline is not None and len(self.condition_timeline.conditions) > 0:
            i_cnd = max(0, min(len(self.condition_timeline.conditions) - 1, idx))
            cond_str = str(self.condition_timeline.conditions[i_cnd])

        self.status_time_var.set(f"Time: {format_timestamp(clamped)} ({clamped:.0f}s) | Stand #{stand}")
        self.status_cond_var.set(f"Condition: {cond_str}")
        c_hex = DarkTheme_alert_hex(cond_str)
        self.status_cond_lbl.configure(fg=c_hex)
        self.tl_readout_var.set(f"Activity: {act_str}  |  Condition: {cond_str}")

        self._draw_bridge_canvas()
        self._draw_timeline_canvas()
        if self.selected_node:
            self._update_selected_node_banner()

    def _refresh_all_views(self) -> None:
        self._draw_network_canvas()
        self._draw_heatmap_canvas()
        self._draw_bridge_canvas()
        self._draw_timeline_canvas()
        self._draw_hierarchy_canvas()
        self._draw_affinity_canvas()
        self._draw_sheaf_canvas()

    # -------------------------------------------------------------------------
    # Canvas Renderers — Tab 1
    # -------------------------------------------------------------------------
    def _draw_network_canvas(self) -> None:
        c = self.net_canvas
        c.delete("all")
        w = max(c.winfo_width(), 420)
        h = max(c.winfo_height(), 320)
        cx, cy = w * 0.5, h * 0.52
        radius = min(w, h) * 0.36

        nodes, edges, weights = self._get_active_edges_and_weights()
        if not nodes:
            c.create_text(cx, cy, text="No Active Channels", fill="#8892b0", font=("DejaVu Sans", 12))
            return

        mode = self.view_mode_var.get()
        self._node_hitboxes.clear()

        if mode == "chord":
            layout = CircularChordLayout(center=(cx, cy), radius=radius, gap_radians=0.08)
            arcs, chords, pos = layout.compute(nodes, edges, weights)

            # Draw perimeter subsystem arcs
            arc_r = radius + 16
            for sub_name, arc in arcs.items():
                start_deg = -math.degrees(arc.end_angle)
                extent_deg = math.degrees(arc.end_angle - arc.start_angle)
                c.create_arc(
                    cx - arc_r,
                    cy - arc_r,
                    cx + arc_r,
                    cy + arc_r,
                    start=start_deg,
                    extent=extent_deg,
                    style=tk.ARC,
                    outline=arc.color_hex,
                    width=6,
                )
                mid_ang = 0.5 * (arc.start_angle + arc.end_angle)
                lx = cx + (arc_r + 22) * math.cos(mid_ang)
                ly = cy + (arc_r + 22) * math.sin(mid_ang)
                short_lbl = sub_name.replace("_", " ")
                c.create_text(
                    lx, ly, text=short_lbl, fill=arc.color_hex, font=("DejaVu Sans", 8, "bold")
                )

            # Draw quadratic Bezier chords
            for ch_link in chords:
                u, v = ch_link.source, ch_link.target
                key = (min(u, v), max(u, v))
                is_hi = (
                    (self.selected_node in (u, v))
                    or (self.highlighted_pair == key)
                )
                if self.selected_node and not is_hi:
                    col = "#22303f"
                    width = 1.0
                elif is_hi:
                    col = "#00f5d4" if ch_link.is_cross_subset else "#f1c40f"
                    width = 3.0
                else:
                    col = SUBSYSTEM_HEX_MAP.get(ch_link.source_subsystem, "#00adb5") if not ch_link.is_cross_subset else _corr_to_hex(ch_link.weight)
                    width = 1.2 + 1.8 * max(0.0, ch_link.weight - 0.5)

                sx, sy = ch_link.source_pos
                tx, ty = ch_link.target_pos
                # Pull control point slightly toward midpoint for clean chord bundle
                mx = 0.72 * cx + 0.14 * (sx + tx)
                my = 0.72 * cy + 0.14 * (sy + ty)
                c.create_line(sx, sy, mx, my, tx, ty, smooth=True, fill=col, width=width)
        else:
            sp_layout = SpringEmbeddedLayout(center=(cx, cy), scale=radius * 0.95)
            pos = sp_layout.compute(nodes, edges)
            for u, v in edges:
                if u not in pos or v not in pos:
                    continue
                key = (min(u, v), max(u, v))
                w_val = weights.get(key, 0.7)
                is_hi = (self.selected_node in (u, v)) or (self.highlighted_pair == key)
                if self.selected_node and not is_hi:
                    col, lw = "#22303f", 1.0
                elif is_hi:
                    col, lw = "#00f5d4", 3.0
                else:
                    col, lw = _corr_to_hex(w_val), 1.6
                c.create_line(pos[u][0], pos[u][1], pos[v][0], pos[v][1], fill=col, width=lw)

        # Draw channel nodes and labels
        neighbors_of_sel = set()
        if self.selected_node:
            for u, v in edges:
                if u == self.selected_node:
                    neighbors_of_sel.add(v)
                elif v == self.selected_node:
                    neighbors_of_sel.add(u)

        for node, (nx_p, ny_p) in pos.items():
            sub = CHANNEL_TO_SUBSYSTEM.get(node, "S1_Hoisting")
            fill_c = SUBSYSTEM_HEX_MAP.get(sub, "#3498db")
            is_sel = node == self.selected_node
            is_nbr = node in neighbors_of_sel or (
                self.highlighted_pair is not None and node in self.highlighted_pair
            )
            r_node = 9.0 if is_sel else (7.5 if is_nbr else 6.0)
            outline_c = "#ffffff" if (is_sel or is_nbr) else "#0b0e14"
            lw = 2.5 if is_sel else 1.2
            c.create_oval(
                nx_p - r_node,
                ny_p - r_node,
                nx_p + r_node,
                ny_p + r_node,
                fill=fill_c,
                outline=outline_c,
                width=lw,
            )
            self._node_hitboxes[node] = (nx_p, ny_p, r_node + 6.0)

            # Position text cleanly radially outward in chord mode
            if mode == "chord":
                ang = math.atan2(ny_p - cy, nx_p - cx)
                tx = cx + (radius + 3) * math.cos(ang)
                ty = cy + (radius + 3) * math.sin(ang)
                # Keep inside arc_r by nudging inward slightly
                tx = nx_p - 18 * math.cos(ang)
                ty = ny_p - 18 * math.sin(ang)
            else:
                tx, ty = nx_p, ny_p - 13
            txt_col = "#ffffff" if (not self.selected_node or is_sel or is_nbr) else "#64748b"
            c.create_text(tx, ty, text=node, fill=txt_col, font=("DejaVu Sans", 8, "bold"))

        # Legend & summary overlay
        cross_cnt = sum(1 for u, v in edges if CHANNEL_TO_SUBSYSTEM.get(u) != CHANNEL_TO_SUBSYSTEM.get(v))
        c.create_text(
            10,
            12,
            anchor=tk.NW,
            text=f"Nodes: {len(nodes)}  |  Active Links: {len(edges)} ({cross_cnt} Cross-Subset Bridges)",
            fill="#cbd5e1",
            font=("DejaVu Sans", 9, "bold"),
        )

    def _on_network_click(self, event: tk.Event) -> None:
        clicked: Optional[str] = None
        best_d = 1e9
        for node, (nx_p, ny_p, rad) in self._node_hitboxes.items():
            d = math.hypot(event.x - nx_p, event.y - ny_p)
            if d <= rad and d < best_d:
                clicked = node
                best_d = d
        self.selected_node = clicked
        self.highlighted_pair = None
        self._update_selected_node_banner()
        self._draw_network_canvas()

    def _update_selected_node_banner(self) -> None:
        if not self.selected_node or self.dataset is None:
            self.node_info_var.set("Selected: None (Click any channel node)")
            return
        nd = self.selected_node
        _, edges, _ = self._get_active_edges_and_weights()
        nbrs = sorted([v if u == nd else u for u, v in edges if nd in (u, v)])
        val_str = ""
        if nd in self.dataset.active_channels:
            arr = self.dataset.active_channels[nd]
            idx = max(0, min(len(arr) - 1, int(round(self.playback.current_time))))
            val_str = f" = {arr[idx]:.2f}"
        preview = ", ".join(nbrs[:5]) + (f" +{len(nbrs)-5}" if len(nbrs) > 5 else "")
        self.node_info_var.set(f"{nd}{val_str} | deg={len(nbrs)} [{preview}]")

    def _get_heatmap_rows(self) -> List[Tuple[Tuple[str, str], List[float], float, int]]:
        """Returns top scale-locked pairs: ((u, v), [r_1s..r_128s], gain, locked_scale)."""
        rows: List[Tuple[Tuple[str, str], List[float], float, int]] = []
        if self.link_source_var.get() == "nominal":
            # Synthesize authentic scale progression curves matching Technical Guide Figure 1A + live search
            guide_featured = [
                (("RPM", "SPP_I"), [0.11, 0.24, 0.42, 0.58, 0.71, 0.84, 0.89, 0.92], 0.810, 128),
                (("SPM1", "DTF"), [0.04, 0.14, 0.28, 0.46, 0.63, 0.80, 0.76, 0.71], 0.761, 32),
                (("TFLO", "DTF"), [0.04, 0.13, 0.27, 0.45, 0.62, 0.80, 0.75, 0.70], 0.756, 32),
                (("SPPA", "HKL_I"), [0.03, 0.11, 0.24, 0.41, 0.59, 0.75, 0.74, 0.72], 0.721, 32),
                (("HKLD", "SPP_I"), [0.04, 0.12, 0.26, 0.43, 0.60, 0.75, 0.74, 0.73], 0.711, 32),
                (("TQA", "SPP_I"), [0.18, 0.29, 0.41, 0.53, 0.64, 0.72, 0.77, 0.81], 0.629, 128),
                (("HKLD", "SWOB"), [0.24, 0.38, 0.51, 0.64, 0.76, 0.85, 0.84, 0.83], 0.610, 32),
                (("SPPA", "HKLD"), [0.22, 0.35, 0.49, 0.62, 0.74, 0.82, 0.81, 0.80], 0.600, 32),
                (("BPOS", "SWOB"), [0.21, 0.31, 0.44, 0.56, 0.67, 0.74, 0.78, 0.77], 0.570, 64),
                (("RPM", "DTF"), [0.14, 0.23, 0.35, 0.47, 0.59, 0.69, 0.67, 0.65], 0.550, 32),
                (("TFLO", "SWOB"), [0.19, 0.29, 0.41, 0.53, 0.64, 0.72, 0.71, 0.70], 0.530, 32),
                (("TQA", "VIBC"), [0.17, 0.28, 0.42, 0.56, 0.68, 0.66, 0.63, 0.60], 0.510, 16),
                (("SWOB", "BDEP"), [0.22, 0.32, 0.43, 0.54, 0.62, 0.68, 0.71, 0.70], 0.490, 64),
                (("BPOS", "ROP"), [0.26, 0.36, 0.47, 0.58, 0.67, 0.73, 0.72, 0.71], 0.470, 32),
                (("SWOB", "TQA"), [0.42, 0.51, 0.61, 0.70, 0.78, 0.83, 0.86, 0.85], 0.440, 64),
                (("SPPA", "SPP_I"), [0.51, 0.62, 0.74, 0.85, 0.92, 0.91, 0.90, 0.89], 0.410, 16),
            ]
            return guide_featured
        if self.scale_results is not None:
            for pair, res_list in self.scale_results.results_by_pair.items():
                vals = [abs(r.r_scale) for r in res_list]
                r1s = vals[0] if vals else 0.0
                peak_idx = int(np.argmax(vals)) if vals else 0
                peak_r = vals[peak_idx] if vals else 0.0
                gain = max(0.0, peak_r - r1s)
                locked_sc = DYADIC_SCALES[peak_idx] if peak_idx < len(DYADIC_SCALES) else 1
                rows.append(((min(pair[0], pair[1]), max(pair[0], pair[1])), vals, gain, locked_sc))
            rows.sort(key=lambda item: (item[2], max(item[1]) if item[1] else 0.0), reverse=True)
        return rows[:16]

    def _draw_heatmap_canvas(self) -> None:
        c = self.hm_canvas
        c.delete("all")
        w = max(c.winfo_width(), 440)
        h = max(c.winfo_height(), 300)

        rows = self._get_heatmap_rows()
        self._heatmap_row_pairs = [ (min(p[0], p[1]), max(p[0], p[1])) for p, _, _, _ in rows ]
        if not rows:
            c.create_text(w / 2, h / 2, text="No Dyadic Pairs Available", fill="#8892b0")
            return

        left_pad = 118
        right_pad = 104
        top_pad = 28
        bot_pad = 12
        grid_w = max(160, w - left_pad - right_pad)
        grid_h = max(140, h - top_pad - bot_pad)
        n_rows = len(rows)
        n_cols = 8
        cw = grid_w / n_cols
        rh = grid_h / n_rows

        # Scale column headers
        for j, sc in enumerate(DYADIC_SCALES):
            x_mid = left_pad + (j + 0.5) * cw
            is_sel_sc = self.scale_choice_var.get() == f"{sc}s"
            c.create_text(
                x_mid,
                14,
                text=f"{sc}s",
                fill="#00f5d4" if is_sel_sc else "#94a3b8",
                font=("DejaVu Sans", 8, "bold"),
            )
        c.create_text(
            w - right_pad / 2, 14, text="Gain @ L*", fill="#00adb5", font=("DejaVu Sans", 8, "bold")
        )

        for i, (pair, vals, gain, locked_sc) in enumerate(rows):
            y0 = top_pad + i * rh
            y1 = y0 + rh
            ym = 0.5 * (y0 + y1)
            key = (min(pair[0], pair[1]), max(pair[0], pair[1]))
            is_hi = self.highlighted_pair == key

            lbl = f"{pair[0]} <-> {pair[1]}"
            c.create_text(
                left_pad - 6,
                ym,
                anchor=tk.E,
                text=lbl,
                fill="#00f5d4" if is_hi else "#e2e8f0",
                font=("DejaVu Sans", 8, "bold" if is_hi else "normal"),
            )

            for j, v in enumerate(vals[:8]):
                x0 = left_pad + j * cw
                x1 = x0 + cw
                bg_c = _corr_to_hex(v)
                c.create_rectangle(
                    x0 + 1,
                    y0 + 1,
                    x1 - 1,
                    y1 - 1,
                    fill=bg_c,
                    outline="#00f5d4" if is_hi else "#141820",
                    width=1.5 if is_hi else 1.0,
                )
                if cw >= 28 and rh >= 14:
                    txt_fg = "#0b0e14" if v >= 0.72 else "#e2e8f0"
                    c.create_text(
                        0.5 * (x0 + x1),
                        ym,
                        text=f"{v:.2f}",
                        fill=txt_fg,
                        font=("DejaVu Sans", 7),
                    )

            c.create_text(
                left_pad + grid_w + 8,
                ym,
                anchor=tk.W,
                text=f"+{gain:.2f} @{locked_sc}s",
                fill="#2ecc71" if gain >= 0.45 else "#cbd5e1",
                font=("DejaVu Sans", 8, "bold"),
            )

    def _on_heatmap_click(self, event: tk.Event) -> None:
        h = max(self.hm_canvas.winfo_height(), 300)
        top_pad, bot_pad = 28, 12
        n_rows = len(self._heatmap_row_pairs)
        if n_rows == 0 or event.y < top_pad or event.y > h - bot_pad:
            return
        rh = (h - top_pad - bot_pad) / n_rows
        row_idx = max(0, min(n_rows - 1, int((event.y - top_pad) / rh)))
        pair = self._heatmap_row_pairs[row_idx]
        self.highlighted_pair = pair
        self.selected_node = None
        self.hm_info_var.set(f"Highlighted Bridge: {pair[0]} <-> {pair[1]}")
        self._draw_heatmap_canvas()
        self._draw_network_canvas()

    def _draw_bridge_canvas(self) -> None:
        c = self.br_canvas
        c.delete("all")
        w = max(c.winfo_width(), 420)
        h = max(c.winfo_height(), 210)

        left_pad = 152
        right_pad = 58
        top_pad = 22
        bot_pad = 10
        bar_w = max(140, w - left_pad - right_pad)
        n_b = len(BRIDGES_12)
        rh = max(12.0, (h - top_pad - bot_pad) / n_b)

        idx = int(round(self.playback.current_time))

        # Threshold reference lines (max scale 1.2)
        max_scale = 1.2
        for th_val, th_col, th_lbl in [(0.50, "#9b59b6", "0.50 Pack-Off"), (0.65, "#e74c3c", "0.65 Break")]:
            tx = left_pad + (th_val / max_scale) * bar_w
            c.create_line(tx, top_pad - 4, tx, h - bot_pad, fill=th_col, dash=(3, 3))
            c.create_text(tx, 10, text=th_lbl, fill=th_col, font=("DejaVu Sans", 7, "bold"))

        for i, b_spec in enumerate(BRIDGES_12):
            y0 = top_pad + i * rh
            ym = y0 + 0.5 * rh
            w_val = 0.35
            m_val = 0.08
            if self.bridge_timeline is not None and b_spec.bridge_id in self.bridge_timeline.bridges:
                series = self.bridge_timeline.bridges[b_spec.bridge_id]
                ii = max(0, min(len(series.mismatches) - 1, idx))
                w_val = float(series.weights[ii]) if len(series.weights) > ii else 0.35
                m_val = float(series.mismatches[ii]) if len(series.mismatches) > ii else 0.0

            lbl = f"{b_spec.bridge_id} {b_spec.channel_1}->{b_spec.channel_2}"
            c.create_text(
                left_pad - 6, ym, anchor=tk.E, text=lbl, fill="#cbd5e1", font=("DejaVu Sans", 8)
            )

            # Involvement Weight bar (Cyan top half)
            ww = min(bar_w, (w_val / max_scale) * bar_w)
            c.create_rectangle(
                left_pad, y0 + 2, left_pad + max(2.0, ww), ym, fill="#00adb5", outline=""
            )
            # Relational Mismatch bar (Crimson/Alert bottom half)
            mw = min(bar_w, (m_val / max_scale) * bar_w)
            m_col = "#e74c3c" if m_val > 0.65 else ("#9b59b6" if m_val > 0.50 else "#f43f5e")
            c.create_rectangle(
                left_pad, ym + 1, left_pad + max(2.0, mw), y0 + rh - 2, fill=m_col, outline=""
            )
            c.create_text(
                left_pad + bar_w + 6,
                ym,
                anchor=tk.W,
                text=f"{m_val:.2f}",
                fill="#ff6b6b" if m_val > 0.50 else "#94a3b8",
                font=("DejaVu Sans", 8, "bold" if m_val > 0.50 else "normal"),
            )

    def _draw_timeline_canvas(self) -> None:
        c = self.tl_canvas
        c.delete("all")
        w = max(c.winfo_width(), 440)
        h = max(c.winfo_height(), 150)

        pad_l, pad_r = 56, 12
        plot_w = max(120, w - pad_l - pad_r)

        # Vertical zones:
        # [8 .. 62% h]: 5-Subsystem Involvement Trajectories W_G(t)
        # [66% .. 80% h]: 1-Hz Activity Barcode Ribbon
        # [83% .. 97% h]: Structural Condition Barcode Ribbon
        traj_y0, traj_y1 = 8, h * 0.60
        act_y0, act_y1 = h * 0.65, h * 0.79
        cnd_y0, cnd_y1 = h * 0.83, h * 0.97

        c.create_text(6, 0.5 * (traj_y0 + traj_y1), anchor=tk.W, text="W_G(t)", fill="#94a3b8", font=("DejaVu Sans", 8, "bold"))
        c.create_text(6, 0.5 * (act_y0 + act_y1), anchor=tk.W, text="Activity", fill="#94a3b8", font=("DejaVu Sans", 8))
        c.create_text(6, 0.5 * (cnd_y0 + cnd_y1), anchor=tk.W, text="Alert", fill="#94a3b8", font=("DejaVu Sans", 8))

        n_bins = min(320, int(plot_w))

        # 1. Draw W_G(t) curves
        if self.involvement is not None and self.involvement.weights:
            for sub_name, arr in self.involvement.weights.items():
                if len(arr) < 2:
                    continue
                step = max(1, len(arr) // n_bins)
                sampled = arr[::step]
                pts: List[float] = []
                for k, val in enumerate(sampled):
                    px = pad_l + (k / max(1, len(sampled) - 1)) * plot_w
                    py = traj_y1 - float(np.clip(val, 0.0, 0.65)) / 0.65 * (traj_y1 - traj_y0)
                    pts.extend((px, py))
                if len(pts) >= 4:
                    col = SUBSET_COLORS.get(sub_name, "#00adb5")
                    c.create_line(*pts, fill=col, width=1.4)

        # 2. Draw Activity Barcode Ribbon
        if self.activity_timeline is not None and len(self.activity_timeline.states) > 0:
            states = self.activity_timeline.states
            n_st = len(states)
            bw = plot_w / n_bins
            for b in range(n_bins):
                si = min(n_st - 1, int((b / n_bins) * n_st))
                st_name = str(states[si])
                col = DarkTheme_activity_hex(st_name)
                c.create_rectangle(
                    pad_l + b * bw, act_y0, pad_l + (b + 1) * bw + 1, act_y1, fill=col, outline=""
                )

        # 3. Draw Condition Alert Barcode Ribbon (+ highlight anomaly windows even when narrow in 23h)
        if self.condition_timeline is not None and len(self.condition_timeline.conditions) > 0:
            conds = self.condition_timeline.conditions
            n_c = len(conds)
            bw = plot_w / n_bins
            for b in range(n_bins):
                i0 = int((b / n_bins) * n_c)
                i1 = max(i0 + 1, int(((b + 1) / n_bins) * n_c))
                # Preserve non-nominal alert visibility across coarse pixel bins
                chunk = conds[i0:min(n_c, i1)]
                chosen = "Nominal"
                for item in chunk:
                    s_item = str(item)
                    if "Nominal" not in s_item:
                        chosen = s_item
                        break
                col = DarkTheme_alert_hex(chosen)
                c.create_rectangle(
                    pad_l + b * bw, cnd_y0, pad_l + (b + 1) * bw + 1, cnd_y1, fill=col, outline=""
                )

        # 4. Synchronized White Time Cursor
        frac = self.playback.current_time / max(1.0, self.playback.duration)
        cx_line = pad_l + frac * plot_w
        c.create_line(cx_line, 4, cx_line, h - 2, fill="#ffffff", width=2)

    def _on_timeline_canvas_click(self, event: tk.Event) -> None:
        w = max(self.tl_canvas.winfo_width(), 440)
        pad_l, pad_r = 56, 12
        plot_w = max(120, w - pad_l - pad_r)
        frac = max(0.0, min(1.0, (event.x - pad_l) / plot_w))
        self._seek_to(frac * self.playback.duration)

    # -------------------------------------------------------------------------
    # Canvas Renderers — Tab 2 (4-Level Hierarchy & 4 Affinity Families)
    # -------------------------------------------------------------------------
    def _draw_hierarchy_canvas(self) -> None:
        c = self.hier_canvas
        c.delete("all")
        w = max(c.winfo_width(), 460)
        h = max(c.winfo_height(), 420)

        if not self.hierarchy_levels:
            c.create_text(w / 2, h / 2, text="No Hierarchy Computed", fill="#94a3b8")
            return

        lvls = self.hierarchy_levels
        cvs = [l.degree_cv for l in lvls]
        csr_kb = 0.0
        if lvls[-1].adjacency_sparse is not None:
            sp_m = lvls[-1].adjacency_sparse
            csr_kb = (sp_m.data.nbytes + sp_m.indices.nbytes + sp_m.indptr.nbytes) / 1024.0
        self.hier_summary_var.set(
            f"Degree CV Tightening: {' -> '.join(f'{v:.4f}' for v in cvs)}  |  L3 CSR Cache: {csr_kb:.1f} KB"
        )

        # Top Half: Log10 Expansion Bar Chart (Elements vs Active Couplings)
        pad_l, pad_r = 64, 30
        bar_y0, bar_y1 = 36, h * 0.50
        c.create_text(
            pad_l, 16, anchor=tk.W, text="Log10 Structural Expansion Across Levels (Elements vs Couplings)",
            fill="#00adb5", font=("DejaVu Sans", 9, "bold"),
        )
        max_log = max(1.0, math.log10(max(1, max(l.couplings_count for l in lvls)) * 2.0))
        col_w = (w - pad_l - pad_r) / 4.0

        level_titles = ["L0 Raw Channels", "L1 Direct Links", "L2 Link-Triplets", "L3 Meta-Web"]
        for i, lvl in enumerate(lvls):
            gx = pad_l + (i + 0.5) * col_w
            bw = min(38.0, col_w * 0.28)
            el_h = (math.log10(max(1, lvl.elements_count)) / max_log) * (bar_y1 - bar_y0)
            cp_h = (math.log10(max(1, lvl.couplings_count)) / max_log) * (bar_y1 - bar_y0)

            c.create_rectangle(gx - bw - 3, bar_y1 - el_h, gx - 3, bar_y1, fill="#3498db", outline="")
            c.create_rectangle(gx + 3, bar_y1 - cp_h, gx + bw + 3, bar_y1, fill="#9b59b6", outline="")

            c.create_text(gx - bw / 2 - 3, bar_y1 - el_h - 10, text=f"{lvl.elements_count:,}", fill="#93c5fd", font=("DejaVu Sans", 8, "bold"))
            c.create_text(gx + bw / 2 + 3, bar_y1 - cp_h - 10, text=f"{lvl.couplings_count:,}", fill="#d8b4fe", font=("DejaVu Sans", 8, "bold"))
            c.create_text(gx, bar_y1 + 14, text=level_titles[i], fill="#e2e8f0", font=("DejaVu Sans", 8, "bold"))
            c.create_text(gx, bar_y1 + 28, text=f"avg deg {lvl.mean_degree:.1f}", fill="#94a3b8", font=("DejaVu Sans", 8))

        # Bottom Half: Monotonic Degree CV Contraction Curve
        cv_y0, cv_y1 = h * 0.62, h - 38
        c.create_text(
            pad_l, cv_y0 - 20, anchor=tk.W,
            text="Degree Dispersion Contraction (CV = sigma / mu Tightening Toward Whole-Rig Coherence)",
            fill="#2ecc71", font=("DejaVu Sans", 9, "bold"),
        )
        c.create_line(pad_l, cv_y1, w - pad_r, cv_y1, fill="#334155")
        max_cv = max(0.75, max(cvs) * 1.15)
        pts: List[float] = []
        for i, val in enumerate(cvs):
            px = pad_l + (i + 0.5) * col_w
            py = cv_y1 - (val / max_cv) * (cv_y1 - cv_y0)
            pts.extend((px, py))
        if len(pts) >= 4:
            c.create_line(*pts, fill="#2ecc71", width=3)
        for i, val in enumerate(cvs):
            px, py = pts[2 * i], pts[2 * i + 1]
            c.create_oval(px - 6, py - 6, px + 6, py + 6, fill="#00f5d4", outline="#ffffff", width=1.5)
            c.create_text(px, py - 15, text=f"CV = {val:.4f}", fill="#ffffff", font=("DejaVu Sans", 9, "bold"))
            c.create_text(px, cv_y1 + 14, text=f"Level L{i}", fill="#cbd5e1", font=("DejaVu Sans", 8))

    def _draw_affinity_canvas(self) -> None:
        c = self.aff_canvas
        c.delete("all")
        w = max(c.winfo_width(), 460)
        h = max(c.winfo_height(), 420)

        fam = self.affinity_family_var.get()
        if fam not in self.affinity_cache or self.dataset is None:
            c.create_text(w / 2, h / 2, text="Affinity Matrix Unavailable", fill="#94a3b8")
            return

        W_mat, checks, tmap = self.affinity_cache[fam]
        chs = list(self.dataset.active_channels.keys())[: W_mat.shape[0]]
        n = len(chs)
        passed = sum(1 for ck in checks if ck.passed)
        betti = tmap.get("betti", [0, 0])
        euler = tmap.get("euler_characteristic", 0)
        comps = tmap.get("components", 1)
        self.aff_summary_var.set(
            f"Checks: {passed}/{len(checks)} PASS  |  Islands: {comps}  |  Betti b0={betti[0] if len(betti)>0 else 0}, "
            f"b1={betti[1] if len(betti)>1 else 0}  |  Euler chi={euler}"
        )

        pad_l, pad_t, pad_b = 58, 48, 20
        size = min(w - pad_l - 24, h - pad_t - pad_b)
        cell = size / max(1, n)
        vmax = float(np.percentile(np.abs(W_mat), 98)) if W_mat.size > 0 else 1.0
        vmax = max(vmax, 1e-6)

        for i in range(n):
            c.create_text(
                pad_l - 4, pad_t + (i + 0.5) * cell, anchor=tk.E, text=chs[i], fill="#cbd5e1", font=("DejaVu Sans", 7)
            )
            c.create_text(
                pad_l + (i + 0.5) * cell, pad_t - 6, anchor=tk.S, text=chs[i][:4], fill="#94a3b8", font=("DejaVu Sans", 6)
            )
            for j in range(n):
                val = abs(float(W_mat[i, j])) / vmax if i != j else 1.0
                col = "#0f172a" if i == j else _corr_to_hex(val)
                c.create_rectangle(
                    pad_l + j * cell,
                    pad_t + i * cell,
                    pad_l + (j + 1) * cell,
                    pad_t + (i + 1) * cell,
                    fill=col,
                    outline="#141820",
                )

    # -------------------------------------------------------------------------
    # Canvas Renderers — Tab 3 (Cellular Sheaf Process Graph & Stalks)
    # -------------------------------------------------------------------------
    def _draw_sheaf_canvas(self) -> None:
        c = self.sheaf_canvas
        c.delete("all")
        w = max(c.winfo_width(), 560)
        h = max(c.winfo_height(), 420)

        sheaf, path_a, path_b, path_scr = build_toy_bead_chain_sheaf()
        use_scr = self.sheaf_scrambled_var.get()
        active_path_2 = path_scr if use_scr else path_b
        cocycle = verify_loop_closure(sheaf, path_a, active_path_2)
        ranked = rank_unfolding_paths([path_a, path_b, path_scr], sheaf=sheaf)
        opt_path, opt_cost = find_minimum_cost_unfolding_path(sheaf, "S0_unfolded", "S3_native")

        # Diamond coordinates for the 4 process states
        state_coords = {
            "S0_unfolded": (w * 0.16, h * 0.50),
            "S1_foldA": (w * 0.50, h * 0.22),
            "S2_foldB": (w * 0.50, h * 0.78),
            "S3_native": (w * 0.84, h * 0.50),
        }

        # Draw directed process edges (morphisms)
        edges_to_draw = [
            ("e01", "S0_unfolded", "S1_foldA", "#00adb5", "e01: fold_A (cost=2.0)"),
            ("e13", "S1_foldA", "S3_native", "#00adb5", "e13: fold_B (cost=3.0)"),
            ("e02", "S0_unfolded", "S2_foldB", "#2ecc71", "e02: fold_B (cost=2.5)"),
        ]
        if use_scr:
            edges_to_draw.append(
                ("e23_scrambled", "S2_foldB", "S3_native", "#e74c3c", "e23_scr: b1<->b3 PERMUTED (cost=9.9)")
            )
        else:
            edges_to_draw.append(
                ("e23", "S2_foldB", "S3_native", "#2ecc71", "e23: fold_A (cost=2.5)")
            )

        r_box = 58.0
        for _eid, src, dst, col, lbl in edges_to_draw:
            x0, y0 = state_coords[src]
            x1, y1 = state_coords[dst]
            ang = math.atan2(y1 - y0, x1 - x0)
            sx, sy = x0 + (r_box + 4) * math.cos(ang), y0 + (r_box + 4) * math.sin(ang)
            tx, ty = x1 - (r_box + 6) * math.cos(ang), y1 - (r_box + 6) * math.sin(ang)
            c.create_line(sx, sy, tx, ty, fill=col, width=3, arrow=tk.LAST, arrowshape=(12, 15, 5))
            mx, my = 0.5 * (sx + tx), 0.5 * (sy + ty) - 14
            c.create_text(mx, my, text=lbl, fill=col, font=("DejaVu Sans", 8, "bold"))

        # Draw each process state node WITH its embedded local Structure-Graph Stalk (b1, b2, b3)!
        self._sheaf_node_hitboxes.clear()
        for st_name, (sx, sy) in state_coords.items():
            is_sel = st_name == self.selected_sheaf_state
            bad_target = (st_name == "S3_native" and not cocycle.is_consistent)
            border_c = "#e74c3c" if bad_target else ("#00f5d4" if is_sel else "#475569")
            c.create_oval(
                sx - r_box,
                sy - r_box,
                sx + r_box,
                sy + r_box,
                fill="#1e293b",
                outline=border_c,
                width=3.0 if (is_sel or bad_target) else 1.8,
            )
            self._sheaf_node_hitboxes[st_name] = (sx, sy, r_box)
            c.create_text(sx, sy - r_box - 14, text=st_name, fill="#ffffff", font=("DejaVu Sans", 9, "bold"))

            # Draw local structure stalk inside the circle (3 bead residues b1, b2, b3)
            stalk_node = sheaf.nodes[st_name]
            adj_dict = getattr(stalk_node, "structure_stalk", {})
            if not isinstance(adj_dict, dict):
                adj_dict = getattr(adj_dict, "adjacency", {})
            bead_pos = {
                "b1": (sx - 26, sy + 16),
                "b2": (sx, sy - 24),
                "b3": (sx + 26, sy + 16),
            }
            drawn_pairs = set()
            for b_u, nbrs in adj_dict.items():
                for b_v in nbrs:
                    pk = (min(b_u, b_v), max(b_u, b_v))
                    if pk in drawn_pairs or b_u not in bead_pos or b_v not in bead_pos:
                        continue
                    drawn_pairs.add(pk)
                    is_native_contact = pk == ("b1", "b3")
                    c.create_line(
                        bead_pos[b_u][0],
                        bead_pos[b_u][1],
                        bead_pos[b_v][0],
                        bead_pos[b_v][1],
                        fill="#f1c40f" if is_native_contact else "#94a3b8",
                        width=2.5 if is_native_contact else 1.6,
                    )
            for b_id, (bx, by) in bead_pos.items():
                mismatch_flag = bad_target and b_id in ("b1", "b3")
                c.create_oval(
                    bx - 11,
                    by - 11,
                    bx + 11,
                    by + 11,
                    fill="#e74c3c" if mismatch_flag else "#00adb5",
                    outline="#ffffff",
                )
                c.create_text(bx, by, text=b_id, fill="#0b0e14", font=("DejaVu Sans", 7, "bold"))

        # Gate Banner at Top of Canvas
        gate_txt = (
            "LOOP-CLOSURE GATE: PASS (Cocycle c = 0.0000 — Commuting Stalk Morphisms Agree)"
            if cocycle.is_consistent
            else f"LOOP-CLOSURE GATE: NONZERO COCYCLE FLAGGED (c = {cocycle.cocycle_norm:.4f} — Stalk Mismatch at S3_native!)"
        )
        c.create_text(
            14,
            16,
            anchor=tk.NW,
            text=gate_txt,
            fill="#2ecc71" if cocycle.is_consistent else "#ff6b6b",
            font=("DejaVu Sans", 10, "bold"),
        )

        # Populate detailed Sheaf Inspector text panel
        sel_stalk = getattr(sheaf.nodes[self.selected_sheaf_state], "structure_stalk", {})
        lines = [
            "=== CELLULAR SHEAF CONSISTENCY REPORT ===",
            f"Base Space States : {len(sheaf.nodes)} ({', '.join(sheaf.nodes.keys())})",
            f"Process Morphisms : {len(sheaf.edges)} directed state transitions",
            "",
            f"Confluent Path 1  : {' -> '.join(path_a)}",
            f"Confluent Path 2  : {' -> '.join(active_path_2)}",
            f"Loop-Closure Gate : {'CONSISTENT (PASS)' if cocycle.is_consistent else 'INCONSISTENT (FAIL)'}",
            f"Cocycle Norm ||c||: {cocycle.cocycle_norm:.4f}",
        ]
        if cocycle.discrepancy_subgraph:
            ds_sub = cocycle.discrepancy_subgraph
            lines.extend([
                f"Mismatched Stalks : {ds_sub.get('nodes')}",
                f"Path 1 Image      : {ds_sub.get('path_a_mapping')}",
                f"Path 2 Image      : {ds_sub.get('path_b_mapping')}",
            ])
        lines.extend([
            "",
            f"=== INSPECTED STATE STALK: {self.selected_sheaf_state} ===",
            f"Local Graph Edges : {sel_stalk}",
            "",
            "=== PATHWAY & UNFOLDING BARRIER RANKING ===",
            f"Optimal Dijkstra  : {' -> '.join(opt_path)} (cost = {opt_cost:.2f})",
        ])
        for rank_i, (p_seq, p_cost) in enumerate(ranked, 1):
            tag = " [SCRAMBLED CONTROL]" if "e23_scrambled" in p_seq else ""
            lines.append(f"  #{rank_i}: {' -> '.join(p_seq)}  |  Barrier = {p_cost:.2f}{tag}")

        self.sheaf_report_text.configure(state=tk.NORMAL)
        self.sheaf_report_text.delete("1.0", tk.END)
        self.sheaf_report_text.insert(tk.END, "\n".join(lines))
        self.sheaf_report_text.configure(state=tk.DISABLED)

    def _on_sheaf_click(self, event: tk.Event) -> None:
        for st_name, (sx, sy, rad) in self._sheaf_node_hitboxes.items():
            if math.hypot(event.x - sx, event.y - sy) <= rad:
                self.selected_sheaf_state = st_name
                self._draw_sheaf_canvas()
                break

    # -------------------------------------------------------------------------
    # Mainloop & Cleanup
    # -------------------------------------------------------------------------
    def run(self) -> int:
        self.root.update_idletasks()
        self._refresh_all_views()
        self.root.mainloop()
        return 0

    def _on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.root.destroy()


def DarkTheme_alert_hex(cond_str: str) -> str:
    """Maps condition string variants to canonical hex colors."""
    s = cond_str.lower()
    if "break" in s:
        return ALERT_COLORS["Hydraulic-Rotary Break"]
    if "pack" in s:
        return ALERT_COLORS["Pack-Off"]
    if "stick" in s:
        return ALERT_COLORS["Stick-Slip"]
    return ALERT_COLORS["Nominal"]


def DarkTheme_activity_hex(act_str: str) -> str:
    """Maps activity string variants to canonical hex colors."""
    s = act_str.lower()
    if "rotary" in s or "drlg" in s or "drilling" in s:
        return ACTIVITY_COLORS["Rotary Drilling"]
    if "ream" in s:
        return ACTIVITY_COLORS["Reaming"]
    if "circ" in s:
        return ACTIVITY_COLORS["Circulating"]
    if "conn" in s:
        return ACTIVITY_COLORS["Connection"]
    return ACTIVITY_COLORS["Tripping"]
