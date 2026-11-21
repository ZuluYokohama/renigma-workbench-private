"""12 Physical Bridge Ledgers Bar & Mismatch Curves View (Features 15 & 28).

Implements:
- 12 Physical bridge ledger bar chart (instantaneous weight W_a vs mismatch |Delta z_a| for B01-B12)
- Bridge mismatch curves time-series (12 curves tracking |Delta z_a|(t))
- Threshold alerts:
  - Red Alert when B08 mismatch > 0.65 (Hydraulic-Rotary Break)
  - Purple Alert when B02 mismatch > 0.50 (Pack-Off Loading)
- Interactive bridge selection and synchronized cursor integration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

# Import Qt primitives from compatibility layer
from network_gui._qt_compat import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
    Qt,
    pyqtSignal,
)

from network_engine.involvement.bridges import (
    BRIDGES_12,
    BridgeSpec,
    BridgeLedger,
    BridgeLedgerTimeline,
)


@dataclass
class BridgeBarItem:
    """Individual bridge bar entry data."""
    bridge_id: str
    category: str
    channel_1: str
    channel_2: str
    nominal_weight: float
    current_mismatch: float
    alert_status: str  # NOMINAL, PACK_OFF, BREAK, HIGH_MISMATCH


class BridgeLedgerBarWidget(QWidget):
    """Bar chart widget for 12 physical bridges displaying Weight vs Mismatch."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.bridge_specs: List[BridgeSpec] = list(BRIDGES_12)
        self.current_mismatches: Dict[str, float] = {b.bridge_id: 0.0 for b in BRIDGES_12}
        self.current_weights: Dict[str, float] = {
            b.bridge_id: getattr(b, "nominal_threshold", 0.20) for b in BRIDGES_12
        }

    def update_mismatches(self, mismatches: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> None:
        """Updates current mismatch values for all 12 bridges."""
        for b_id, val in mismatches.items():
            self.current_mismatches[b_id] = float(val)
        if weights:
            for b_id, w in weights.items():
                self.current_weights[b_id] = float(w)
        if hasattr(self, "update"):
            self.update()

    def get_items(self) -> List[BridgeBarItem]:
        """Returns list of all 12 bridge bar status items."""
        items = []
        for b in self.bridge_specs:
            mismatch = self.current_mismatches.get(b.bridge_id, 0.0)
            weight = self.current_weights.get(b.bridge_id, getattr(b, "nominal_threshold", 0.20))

            # Alert evaluation
            if b.bridge_id == "B08" and mismatch > 0.65:
                status = "BREAK"
            elif b.bridge_id == "B02" and mismatch > 0.50:
                status = "PACK_OFF"
            elif mismatch > 0.70:
                status = "HIGH_MISMATCH"
            else:
                status = "NOMINAL"

            items.append(BridgeBarItem(
                bridge_id=b.bridge_id,
                category=getattr(b, "category", ""),
                channel_1=b.channel_1,
                channel_2=b.channel_2,
                nominal_weight=weight,
                current_mismatch=mismatch,
                alert_status=status,
            ))
        return items


class BridgeMismatchCurveWidget(QWidget):
    """Time-series curve widget for 12 physical bridge mismatch trajectories."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # Store 12 curves
        self.curves: Dict[str, np.ndarray] = {b.bridge_id: np.zeros(0, dtype=np.float64) for b in BRIDGES_12}
        self.timestamps: np.ndarray = np.zeros(0, dtype=np.float64)
        self.current_time: float = 0.0
        self.active_bridges: set[str] = {b.bridge_id for b in BRIDGES_12}

    def set_curves(self, curves: Dict[str, np.ndarray], timestamps: Optional[np.ndarray] = None) -> None:
        """Sets curve arrays for the 12 bridges."""
        for b in BRIDGES_12:
            if b.bridge_id in curves:
                self.curves[b.bridge_id] = np.asarray(curves[b.bridge_id], dtype=np.float64)
            else:
                self.curves[b.bridge_id] = np.zeros(0, dtype=np.float64)

        if timestamps is not None:
            self.timestamps = np.asarray(timestamps, dtype=np.float64)
        elif len(self.curves["B01"]) > 0:
            self.timestamps = np.arange(len(self.curves["B01"]), dtype=np.float64)

        if hasattr(self, "update"):
            self.update()

    def sync_time(self, t: float) -> None:
        """Synchronizes time cursor on mismatch curves."""
        self.current_time = float(t)
        if hasattr(self, "update"):
            self.update()

    def toggle_bridge(self, bridge_id: str, visible: bool) -> None:
        """Toggles visibility of a specific bridge curve."""
        if visible:
            self.active_bridges.add(bridge_id)
        else:
            self.active_bridges.discard(bridge_id)
        if hasattr(self, "update"):
            self.update()


class BridgeView(QWidget):
    """Compound widget presenting 12 Physical Bridge Ledgers & Mismatch Curves."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.bar_widget = BridgeLedgerBarWidget(self)
        self.curve_widget = BridgeMismatchCurveWidget(self)
        self._init_ui()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        self.setLayout(main_layout)

        # Header Title
        lbl_title = QLabel("12 PHYSICAL BRIDGE LEDGERS & RELATIONAL MISMATCH (|Δz_a|)")
        main_layout.addWidget(lbl_title)

        # Splitter with Bar Ledger on Left, Curves on Right
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.bar_widget)
        splitter.addWidget(self.curve_widget)
        main_layout.addWidget(splitter)

    def set_bridge_data(
        self,
        curves: Dict[str, np.ndarray],
        timestamps: Optional[np.ndarray] = None,
    ) -> None:
        """Loads 12 bridge mismatch curves into the view."""
        self.curve_widget.set_curves(curves, timestamps=timestamps)

    def sync_time(self, t: float) -> None:
        """Synchronizes current time and updates instantaneous mismatch bar readings."""
        self.curve_widget.sync_time(t)
        # Extract instantaneous mismatch values at time t
        if len(self.curve_widget.timestamps) > 0:
            idx = int(round(np.interp(t, self.curve_widget.timestamps, np.arange(len(self.curve_widget.timestamps)))))
            idx = max(0, min(len(self.curve_widget.timestamps) - 1, idx))
            instant_mismatches = {
                b_id: float(arr[idx]) if len(arr) > idx else 0.0
                for b_id, arr in self.curve_widget.curves.items()
            }
            self.bar_widget.update_mismatches(instant_mismatches)

    def get_curves(self) -> Dict[str, np.ndarray]:
        """Returns 12 bridge mismatch curves dictionary."""
        return self.curve_widget.curves

    def get_bar_items(self) -> List[BridgeBarItem]:
        """Returns instantaneous bar ledger items."""
        return self.bar_widget.get_items()
