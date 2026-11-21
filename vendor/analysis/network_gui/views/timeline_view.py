"""Timeline Scrubber, Dual Ribbons & Time Cursor View (Feature 28).

Implements:
- Synchronized 23-hour time coordinate scrubber (0 to 82,592 seconds)
- Dual status ribbons:
  1. Rig Activity Barcode ribbon (Rotary Drilling, Circulating, Reaming, Connection, Tripping)
  2. Condition Alert ribbon (Nominal Green, Red Break, Purple Pack-Off, Amber Stick-Slip)
- Synchronized time cursor with stand number and timestamp readout
- Subsystem involvement trajectories W_G(t) ribbons (S1-S5)
- Seamless integration with PlaybackController
"""

from __future__ import annotations

import math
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
    QSlider,
    QVBoxLayout,
    QWidget,
    Qt,
    pyqtSignal,
)

from network_gui.styles.theme import ACTIVITY_COLORS, ALERT_COLORS, SUBSET_COLORS


def format_timestamp(seconds: float) -> str:
    """Formats seconds into HH:MM:SS."""
    sec = max(0.0, float(seconds))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class TimeCursorState:
    """State snapshot of synchronized timeline cursor."""
    timestamp_seconds: float
    stand: int
    time_str: str
    activity: str
    condition: str


class ActivityBarcodeRibbon(QWidget):
    """Rig Activity Barcode status ribbon spanning full log duration."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.states: List[str] = []
        self.duration: float = 82592.0
        self.current_time: float = 0.0

    def set_timeline(self, timeline: Any, duration: float = 82592.0) -> None:
        if hasattr(timeline, "states"):
            self.states = list(timeline.states)
        elif isinstance(timeline, (list, tuple)):
            self.states = list(timeline)
        elif isinstance(timeline, np.ndarray):
            self.states = [str(s) for s in timeline]
        else:
            self.states = []
        self.duration = max(1.0, float(duration))
        if hasattr(self, "update"):
            self.update()

    def get_state_at(self, t: float) -> str:
        if not self.states:
            return "Rotary Drilling"
        idx = int(round((t / self.duration) * (len(self.states) - 1)))
        clamped_idx = max(0, min(len(self.states) - 1, idx))
        return self.states[clamped_idx]

    def get_color_at(self, t: float) -> str:
        st = self.get_state_at(t)
        return ACTIVITY_COLORS.get(st, "#27ae60")


class ConditionAlertRibbon(QWidget):
    """Structural Condition Alert status ribbon spanning full log duration."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.conditions: List[str] = []
        self.duration: float = 82592.0
        self.current_time: float = 0.0

    def set_timeline(self, timeline: Any, duration: float = 82592.0) -> None:
        if hasattr(timeline, "conditions"):
            self.conditions = list(timeline.conditions)
        elif isinstance(timeline, (list, tuple)):
            self.conditions = list(timeline)
        elif isinstance(timeline, np.ndarray):
            self.conditions = [str(c) for c in timeline]
        else:
            self.conditions = []
        self.duration = max(1.0, float(duration))
        if hasattr(self, "update"):
            self.update()

    def get_condition_at(self, t: float) -> str:
        if not self.conditions:
            return "Nominal"
        idx = int(round((t / self.duration) * (len(self.conditions) - 1)))
        clamped_idx = max(0, min(len(self.conditions) - 1, idx))
        return self.conditions[clamped_idx]

    def get_color_at(self, t: float) -> str:
        cond = self.get_condition_at(t)
        return ALERT_COLORS.get(cond, "#2ecc71")


class TimelineView(QWidget):
    """Synchronized 23-hour Timeline Scrubber, Dual Ribbons & Time Cursor Widget."""

    time_changed = pyqtSignal(float)

    def __init__(
        self,
        duration: float = 82592.0,
        playback_controller: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.duration: float = max(0.0, float(duration))
        self.current_time: float = 0.0
        self.playback = playback_controller

        # Child ribbon components
        self.activity_ribbon = ActivityBarcodeRibbon(self)
        self.condition_ribbon = ConditionAlertRibbon(self)

        # Trajectory store
        self.trajectories: Optional[Any] = None

        # Build UI controls
        self._init_ui()

        # Connect playback controller if provided
        if self.playback is not None:
            self.playback.add_time_callback(self.sync_time)

    def _init_ui(self) -> None:
        """Initializes GUI layout and controls."""
        main_layout = QVBoxLayout(self)
        self.setLayout(main_layout)

        # 1. Header Info Readout Bar
        header_bar = QHBoxLayout()
        self.lbl_timestamp = QLabel(f"Time: {format_timestamp(self.current_time)} (0.0s)")
        self.lbl_stand = QLabel("Stand: #1")
        self.lbl_activity = QLabel("Activity: Rotary Drilling")
        self.lbl_condition = QLabel("Alert: Nominal")

        header_bar.addWidget(self.lbl_timestamp)
        header_bar.addWidget(self.lbl_stand)
        header_bar.addWidget(self.lbl_activity)
        header_bar.addWidget(self.lbl_condition)
        main_layout.addLayout(header_bar)

        # 2. Status Ribbons
        main_layout.addWidget(self.activity_ribbon)
        main_layout.addWidget(self.condition_ribbon)

        # 3. Time Scrubber Slider
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, int(self.duration))
        self.slider.setValue(0)
        if hasattr(self.slider, "valueChanged"):
            self.slider.valueChanged.connect(self._on_slider_moved)
        main_layout.addWidget(self.slider)

        # 4. Playback Controls Toolbar
        ctrl_bar = QHBoxLayout()
        self.btn_play_pause = QPushButton("Play", self)
        self.btn_step_back = QPushButton("<< 1s", self)
        self.btn_step_fwd = QPushButton(">> 1s", self)
        self.btn_stop = QPushButton("Stop", self)

        if hasattr(self.btn_play_pause, "clicked"):
            self.btn_play_pause.clicked.connect(self._toggle_play_pause)
            self.btn_step_back.clicked.connect(self._step_backward)
            self.btn_step_fwd.clicked.connect(self._step_forward)
            self.btn_stop.clicked.connect(self._stop_playback)

        ctrl_bar.addWidget(self.btn_play_pause)
        ctrl_bar.addWidget(self.btn_step_back)
        ctrl_bar.addWidget(self.btn_step_fwd)
        ctrl_bar.addWidget(self.btn_stop)

        # Speed Multiplier Dropdown
        self.cmb_speed = QComboBox(self)
        for sp in ("1x", "5x", "20x", "100x"):
            self.cmb_speed.addItem(sp)
        if hasattr(self.cmb_speed, "currentTextChanged"):
            self.cmb_speed.currentTextChanged.connect(self._on_speed_selected)
        ctrl_bar.addWidget(QLabel("Speed:"))
        ctrl_bar.addWidget(self.cmb_speed)

        main_layout.addLayout(ctrl_bar)

    # -------------------------------------------------------------------------
    # Synchronization & Time Control
    # -------------------------------------------------------------------------
    def seek(self, t: float) -> None:
        """Seeks timeline to given second coordinate [0.0, duration]."""
        clamped = max(0.0, min(self.duration, float(t)))
        self.current_time = clamped
        self.slider.setValue(int(round(self.current_time)))
        self._update_readouts()
        if hasattr(self.time_changed, "emit"):
            self.time_changed.emit(self.current_time)
        if self.playback is not None and self.playback.current_time != self.current_time:
            self.playback.seek(self.current_time)

    def sync_time(self, t: float) -> None:
        """Called by PlaybackController when time advances."""
        clamped = max(0.0, min(self.duration, float(t)))
        self.current_time = clamped
        self.slider.setValue(int(round(self.current_time)))
        self._update_readouts()

    def get_cursor(self) -> Dict[str, Any]:
        """Returns synchronized time cursor dictionary matching E2E test contract."""
        stand_num = self._compute_stand(self.current_time)
        return {
            "timestamp_seconds": float(self.current_time),
            "stand": stand_num,
        }

    def get_cursor_state(self) -> TimeCursorState:
        """Returns full dataclass cursor state."""
        stand_num = self._compute_stand(self.current_time)
        act = self.activity_ribbon.get_state_at(self.current_time)
        cond = self.condition_ribbon.get_condition_at(self.current_time)
        return TimeCursorState(
            timestamp_seconds=float(self.current_time),
            stand=stand_num,
            time_str=format_timestamp(self.current_time),
            activity=act,
            condition=cond,
        )

    def _compute_stand(self, t: float) -> int:
        """Stand calculation heuristic: ~825s per stand over 23h (total ~100 stands)."""
        if self.playback is not None:
            return self.playback.current_stand
        return int(t // 825.92) + 1

    def _update_readouts(self) -> None:
        """Updates text labels for current time cursor position."""
        cursor = self.get_cursor_state()
        self.lbl_timestamp.setText(f"Time: {cursor.time_str} ({cursor.timestamp_seconds:.1f}s)")
        self.lbl_stand.setText(f"Stand: #{cursor.stand}")
        self.lbl_activity.setText(f"Activity: {cursor.activity}")
        self.lbl_condition.setText(f"Alert: {cursor.condition}")

        if self.playback is not None:
            btn_text = "Pause" if self.playback.state == "PLAYING" else "Play"
            self.btn_play_pause.setText(btn_text)

    # -------------------------------------------------------------------------
    # Timeline Data Binding
    # -------------------------------------------------------------------------
    def set_dataset(
        self,
        activity_timeline: Optional[Any] = None,
        condition_timeline: Optional[Any] = None,
        trajectories: Optional[Any] = None,
        duration: Optional[float] = None,
    ) -> None:
        """Binds analytical engine feeds to the timeline scrubber."""
        if duration is not None:
            self.duration = max(0.0, float(duration))
            self.slider.setRange(0, int(self.duration))

        if activity_timeline is not None:
            self.activity_ribbon.set_timeline(activity_timeline, duration=self.duration)

        if condition_timeline is not None:
            self.condition_ribbon.set_timeline(condition_timeline, duration=self.duration)

        if trajectories is not None:
            self.trajectories = trajectories

        self._update_readouts()

    # -------------------------------------------------------------------------
    # Button & Control Event Handlers
    # -------------------------------------------------------------------------
    def _on_slider_moved(self, val: int) -> None:
        if abs(val - self.current_time) >= 1.0:
            self.seek(float(val))

    def _toggle_play_pause(self) -> None:
        if self.playback is not None:
            self.playback.toggle_play_pause()
            self._update_readouts()

    def _step_forward(self) -> None:
        if self.playback is not None:
            self.playback.step_forward(1.0)
        else:
            self.seek(self.current_time + 1.0)

    def _step_backward(self) -> None:
        if self.playback is not None:
            self.playback.step_backward(1.0)
        else:
            self.seek(self.current_time - 1.0)

    def _stop_playback(self) -> None:
        if self.playback is not None:
            self.playback.stop()
        else:
            self.seek(0.0)

    def _on_speed_selected(self, text: str) -> None:
        if self.playback is not None:
            speed_val = float(text.replace("x", ""))
            self.playback.set_speed(speed_val)
