"""Interactive Graph Visualization Views (Feature 26).

Provides dual graph visualization:
  1. Circular Chord view: displays 5 physical subsystem arcs and cross-subset chord ribbons.
  2. Spring-Embedded view: force-directed node-edge network layout with subsystem coloring.
Includes interactive node selection, neighbor highlighting, and empty graph fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    import networkx as nx
except ImportError:
    nx = None

# Import Qt primitives from compatibility layer
from network_gui._qt_compat import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPointF,
    QRectF,
    Qt,
    QWidget,
    pyqtSignal,
)


# =============================================================================
# Subsystem Definitions and Color Mappings (Feature 26 & E2E Tests)
# =============================================================================
SUBSYSTEMS: tuple[str, ...] = (
    "S1_Hoisting",
    "S2_Rotary",
    "S3_Hydraulics",
    "S4_Depth",
    "S5_Telemetry",
)

SUBSYSTEM_CHANNELS: dict[str, tuple[str, ...]] = {
    "S1_Hoisting": ("BPOS", "HKLD", "HKL_I", "KPOSI", "PSPD"),
    "S2_Rotary": ("SWOB", "TQA", "RPM", "ROP"),
    "S3_Hydraulics": ("SPM1", "SPM2", "TFLO", "SPPA", "SPP_I"),
    "S4_Depth": ("DEPT", "BDEP", "BTVD", "HDEP"),
    "S5_Telemetry": ("GRC", "DTF", "VIBC", "VIBXYG"),
}

ACTIVE_CHANNELS: list[str] = [
    ch for group in SUBSYSTEM_CHANNELS.values() for ch in group
]

CHANNEL_TO_SUBSYSTEM: dict[str, str] = {
    ch: sub for sub, channels in SUBSYSTEM_CHANNELS.items() for ch in channels
}

SUBSYSTEM_COLOR_MAP: dict[str, str] = {
    "S1_Hoisting": "Blue",
    "S2_Rotary": "Orange",
    "S3_Hydraulics": "Cyan",
    "S4_Depth": "Gold",
    "S5_Telemetry": "Violet",
}

SUBSYSTEM_HEX_MAP: dict[str, str] = {
    "S1_Hoisting": "#3498db",
    "S2_Rotary": "#e67e22",
    "S3_Hydraulics": "#00adb5",
    "S4_Depth": "#f1c40f",
    "S5_Telemetry": "#9b59b6",
}


# =============================================================================
# Graph Model & Selection State
# =============================================================================
@dataclass
class SelectionState:
    """Tracks interactive node selection and highlighted neighbor links."""
    selected_node: Optional[str] = None
    highlighted_neighbors: list[str] = field(default_factory=list)
    highlighted_edges: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_node": self.selected_node,
            "highlighted_neighbors": list(self.highlighted_neighbors),
        }


class NetworkGraphModel:
    """Underlying data and adjacency model for graph views."""

    def __init__(
        self,
        nodes: Optional[Sequence[str]] = None,
        edges: Optional[Sequence[tuple[str, str]]] = None,
        weights: Optional[dict[tuple[str, str], float]] = None,
    ):
        self.nodes: list[str] = list(nodes) if nodes is not None else []
        self.edges: list[tuple[str, str]] = [tuple(sorted(e)) for e in edges] if edges is not None else []
        self.weights: dict[tuple[str, str], float] = weights or {}
        self.empty_message: str = "No Active Couplings"
        self._adj: dict[str, set[str]] = {n: set() for n in self.nodes}
        self._rebuild_adj()

    def _rebuild_adj(self) -> None:
        self._adj = {n: set() for n in self.nodes}
        for u, v in self.edges:
            if u in self._adj and v in self._adj:
                self._adj[u].add(v)
                self._adj[v].add(u)

    def set_graph(
        self,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        weights: Optional[dict[tuple[str, str], float]] = None,
    ) -> None:
        self.nodes = list(nodes)
        self.edges = [tuple(sorted(e)) for e in edges]
        self.weights = weights or {}
        self._rebuild_adj()

    def is_empty(self) -> bool:
        return len(self.nodes) == 0

    def get_neighbors(self, node: str) -> list[str]:
        if node not in self._adj:
            return []
        return sorted(self._adj[node])

    def degree(self, node: str) -> int:
        return len(self._adj.get(node, ()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": list(self.edges),
            "empty_message": self.empty_message,
        }


# =============================================================================
# Layout Engines
# =============================================================================
@dataclass
class ChordArc:
    """Perimeter angular arc representing a physical subsystem."""
    subsystem: str
    start_angle: float
    end_angle: float
    color_name: str
    color_hex: str
    channels: list[str]
    channel_angles: dict[str, float]


@dataclass
class ChordLink:
    """Internal bezier chord curve representing a structural coupling."""
    source: str
    target: str
    source_subsystem: str
    target_subsystem: str
    source_pos: tuple[float, float]
    target_pos: tuple[float, float]
    control_pos: tuple[float, float]
    weight: float
    is_cross_subset: bool


class CircularChordLayout:
    """Computes circular chord geometry with subset arcs and chord curves."""

    def __init__(
        self,
        center: tuple[float, float] = (0.0, 0.0),
        radius: float = 180.0,
        gap_radians: float = 0.06,
    ):
        self.cx, self.cy = center
        self.radius = radius
        self.gap_radians = gap_radians

    def compute(
        self,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        weights: Optional[dict[tuple[str, str], float]] = None,
    ) -> tuple[dict[str, ChordArc], list[ChordLink], dict[str, tuple[float, float]]]:
        if not nodes:
            return {}, [], {}

        # Partition nodes by subsystem
        subsystem_groups: dict[str, list[str]] = {sub: [] for sub in SUBSYSTEMS}
        for n in nodes:
            sub = CHANNEL_TO_SUBSYSTEM.get(n, "S1_Hoisting")
            if sub in subsystem_groups:
                subsystem_groups[sub].append(n)
            else:
                subsystem_groups["S1_Hoisting"].append(n)

        active_subs = [s for s in SUBSYSTEMS if subsystem_groups[s]]
        if not active_subs:
            active_subs = list(SUBSYSTEMS)

        n_subs = len(active_subs)
        total_nodes = len(nodes)
        total_gap = self.gap_radians * n_subs
        available_angle = 2.0 * np.pi - total_gap

        arcs: dict[str, ChordArc] = {}
        node_positions: dict[str, tuple[float, float]] = {}
        current_angle = 0.0

        for sub in active_subs:
            chs = subsystem_groups[sub]
            k = max(1, len(chs))
            arc_span = available_angle * (len(chs) / max(1, total_nodes)) if total_nodes > 0 else (available_angle / n_subs)
            start_ang = current_angle
            end_ang = current_angle + arc_span

            ch_angles: dict[str, float] = {}
            for i, ch in enumerate(chs):
                ang = start_ang + (i + 0.5) * (arc_span / k)
                ch_angles[ch] = ang
                px = self.cx + self.radius * np.cos(ang)
                py = self.cy + self.radius * np.sin(ang)
                node_positions[ch] = (float(px), float(py))

            arcs[sub] = ChordArc(
                subsystem=sub,
                start_angle=float(start_ang),
                end_angle=float(end_ang),
                color_name=SUBSYSTEM_COLOR_MAP.get(sub, "Blue"),
                color_hex=SUBSYSTEM_HEX_MAP.get(sub, "#3498db"),
                channels=chs,
                channel_angles=ch_angles,
            )
            current_angle = end_ang + self.gap_radians

        weights_dict = weights or {}
        chords: list[ChordLink] = []
        for u, v in edges:
            if u not in node_positions or v not in node_positions:
                continue
            pu = node_positions[u]
            pv = node_positions[v]
            sub_u = CHANNEL_TO_SUBSYSTEM.get(u, "")
            sub_v = CHANNEL_TO_SUBSYSTEM.get(v, "")
            ctrl = (self.cx, self.cy)
            w = weights_dict.get((min(u, v), max(u, v)), 1.0)
            chords.append(
                ChordLink(
                    source=u,
                    target=v,
                    source_subsystem=sub_u,
                    target_subsystem=sub_v,
                    source_pos=pu,
                    target_pos=pv,
                    control_pos=ctrl,
                    weight=w,
                    is_cross_subset=(sub_u != sub_v),
                )
            )

        return arcs, chords, node_positions


class SpringEmbeddedLayout:
    """Computes force-directed spring layout positions."""

    def __init__(
        self,
        center: tuple[float, float] = (0.0, 0.0),
        scale: float = 160.0,
        seed: int = 42,
    ):
        self.cx, self.cy = center
        self.scale = scale
        self.seed = seed

    def compute(
        self,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
    ) -> dict[str, tuple[float, float]]:
        if not nodes:
            return {}
        if len(nodes) == 1:
            return {nodes[0]: (self.cx, self.cy)}

        if nx is not None:
            g = nx.Graph()
            g.add_nodes_from(nodes)
            g.add_edges_from(edges)
            raw_pos = nx.spring_layout(g, seed=self.seed, k=1.0 / np.sqrt(max(1, len(nodes))))
            return {
                node: (
                    float(self.cx + pos[0] * self.scale),
                    float(self.cy + pos[1] * self.scale),
                )
                for node, pos in raw_pos.items()
            }

        positions: dict[str, tuple[float, float]] = {}
        n = len(nodes)
        for i, node in enumerate(nodes):
            ang = 2.0 * np.pi * i / n
            positions[node] = (
                float(self.cx + self.scale * np.cos(ang)),
                float(self.cy + self.scale * np.sin(ang)),
            )
        return positions


# =============================================================================
# NetworkView Widget
# =============================================================================
class NetworkView(QWidget):
    """Dual graph visualization widget with Chord and Spring views."""

    node_selected = pyqtSignal(str)
    selection_cleared = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.model = NetworkGraphModel()
        self.selection = SelectionState()
        self.view_mode: str = "chord"  # "chord" or "spring"
        self.chord_layout = CircularChordLayout(radius=180.0)
        self.spring_layout = SpringEmbeddedLayout(scale=160.0)

        self._chord_arcs: dict[str, ChordArc] = {}
        self._chord_links: list[ChordLink] = []
        self._node_positions: dict[str, tuple[float, float]] = {}

    def set_graph(
        self,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        weights: Optional[dict[tuple[str, str], float]] = None,
    ) -> None:
        self.model.set_graph(nodes, edges, weights)
        if self.selection.selected_node not in self.model.nodes:
            self.clear_selection()
        else:
            self.select_node(self.selection.selected_node)
        self._recompute_layout()
        if hasattr(self, "update"):
            self.update()

    def _recompute_layout(self) -> None:
        if self.model.is_empty():
            self._chord_arcs = {}
            self._chord_links = []
            self._node_positions = {}
            return

        self._chord_arcs, self._chord_links, chord_pos = self.chord_layout.compute(
            self.model.nodes, self.model.edges, self.model.weights
        )

        if self.view_mode == "spring":
            self._node_positions = self.spring_layout.compute(
                self.model.nodes, self.model.edges
            )
        else:
            self._node_positions = chord_pos

    def set_view_mode(self, mode: str) -> None:
        if mode not in ("chord", "spring"):
            raise ValueError(f"Invalid view mode '{mode}': must be 'chord' or 'spring'")
        self.view_mode = mode
        self._recompute_layout()
        if hasattr(self, "update"):
            self.update()

    def toggle_view_mode(self) -> str:
        self.set_view_mode("spring" if self.view_mode == "chord" else "chord")
        return self.view_mode

    def select_node(self, node: Optional[str]) -> None:
        if node is None or node not in self.model.nodes:
            self.clear_selection()
            return

        self.selection.selected_node = node
        self.selection.highlighted_neighbors = self.model.get_neighbors(node)
        self.selection.highlighted_edges = [
            e for e in self.model.edges if node in e
        ]
        if hasattr(self.node_selected, "emit"):
            self.node_selected.emit(node)
        if hasattr(self, "update"):
            self.update()

    def clear_selection(self) -> None:
        self.selection.selected_node = None
        self.selection.highlighted_neighbors = []
        self.selection.highlighted_edges = []
        if hasattr(self.selection_cleared, "emit"):
            self.selection_cleared.emit()
        if hasattr(self, "update"):
            self.update()

    def get_selection_state(self) -> dict[str, Any]:
        return self.selection.to_dict()

    def get_node_positions(self) -> dict[str, tuple[float, float]]:
        return dict(self._node_positions)

    def get_chord_arcs(self) -> dict[str, ChordArc]:
        return dict(self._chord_arcs)

    def get_chord_links(self) -> list[ChordLink]:
        return list(self._chord_links)

    @staticmethod
    def get_subsystem_color(subsystem: str, as_hex: bool = False) -> str:
        if as_hex:
            return SUBSYSTEM_HEX_MAP.get(subsystem, "#808080")
        return SUBSYSTEM_COLOR_MAP.get(subsystem, "Gray")

    @staticmethod
    def get_node_color(node: str, as_hex: bool = False) -> str:
        sub = CHANNEL_TO_SUBSYSTEM.get(node, "S1_Hoisting")
        return NetworkView.get_subsystem_color(sub, as_hex=as_hex)

    def render_headless(self, width: int = 800, height: int = 800) -> dict[str, Any]:
        """Provides structured headless inspection report for automated tests."""
        return {
            "mode": self.view_mode,
            "nodes_count": len(self.model.nodes),
            "edges_count": len(self.model.edges),
            "empty": self.model.is_empty(),
            "empty_message": self.model.empty_message if self.model.is_empty() else None,
            "selected_node": self.selection.selected_node,
            "highlighted_neighbors": list(self.selection.highlighted_neighbors),
            "chord_arcs_count": len(self._chord_arcs),
            "chord_links_count": len(self._chord_links),
            "node_positions": self.get_node_positions(),
        }
