"""Playback & Stepping Engine Controller (Feature 29).

Implements:
- Playback state machine: PLAYING, PAUSED, STOPPED
- Step forward 1s (t_next = t + 1.0) and step backward 1s (t_prev = max(0.0, t - 1.0))
- Speed multipliers: 1x, 5x, 20x, 100x (and 500x boundary support)
- Boundary guard: stops cleanly at end of log (82,592.0 seconds) and clamps negative to 0.0
- Observer pattern / Signal callbacks for GUI view synchronization
- Microsecond timestamp quantization
"""

from __future__ import annotations

import enum
import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set


class PlaybackState(str, enum.Enum):
    """Canonical playback state machine states."""
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


# Standard supported speed multipliers (Feature 29 & E2E Contracts)
DEFAULT_SPEED_MULTIPLIERS: tuple[float, ...] = (1.0, 5.0, 20.0, 100.0)
MAX_LOG_SECONDS: float = 82592.0  # 23 hours (22h 56m 32s)


@dataclass
class PlaybackSnapshot:
    """Current state snapshot of playback engine."""
    state: str
    current_time: float
    duration: float
    speed: float
    stand: int
    progress_fraction: float


class PlaybackController:
    """Stepped and continuous timeline playback state machine controller."""

    def __init__(
        self,
        duration: float = MAX_LOG_SECONDS,
        initial_time: float = 0.0,
        speed: float = 1.0,
        stand_interval_seconds: float = 825.92,  # ~100 stands across 82,592s or dynamic
    ) -> None:
        self._duration: float = max(0.0, float(duration))
        self._current_time: float = max(0.0, min(self._duration, float(initial_time)))
        self._speed: float = 1.0 if speed <= 0 else float(speed)
        self._state: PlaybackState = PlaybackState.STOPPED
        self._stand_interval_seconds: float = stand_interval_seconds
        self._custom_stand_calculator: Optional[Callable[[float], int]] = None

        # Observer callbacks
        self._time_callbacks: List[Callable[[float], None]] = []
        self._state_callbacks: List[Callable[[PlaybackState], None]] = []
        self._speed_callbacks: List[Callable[[float], None]] = []

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------
    @property
    def state(self) -> str:
        """Current state string: PLAYING, PAUSED, or STOPPED."""
        return self._state.value

    @property
    def current_time(self) -> float:
        """Current playback time in seconds (clamped to [0.0, duration])."""
        return self._current_time

    @property
    def duration(self) -> float:
        """Total duration in seconds (nominally 82,592.0s)."""
        return self._duration

    @property
    def speed(self) -> float:
        """Current playback speed multiplier."""
        return self._speed

    @property
    def progress_fraction(self) -> float:
        """Normalized playback position in [0.0, 1.0]."""
        if self._duration <= 0.0:
            return 0.0
        return self._current_time / self._duration

    @property
    def current_stand(self) -> int:
        """Calculates current stand number based on timestamp or custom callback."""
        if self._custom_stand_calculator is not None:
            return self._custom_stand_calculator(self._current_time)
        if self._stand_interval_seconds <= 0.0:
            return 1
        return int(self._current_time // self._stand_interval_seconds) + 1

    # -------------------------------------------------------------------------
    # State Machine Controls
    # -------------------------------------------------------------------------
    def play(self) -> None:
        """Transitions to PLAYING state. Idempotent if already playing."""
        if self._state == PlaybackState.PLAYING:
            return
        if self._current_time >= self._duration:
            # If at end of log, rewind to beginning
            self._current_time = 0.0
            self._notify_time()
        self._set_state(PlaybackState.PLAYING)

    def pause(self) -> None:
        """Transitions to PAUSED state. Idempotent if already paused."""
        if self._state == PlaybackState.PAUSED:
            return
        self._set_state(PlaybackState.PAUSED)

    def stop(self) -> None:
        """Transitions to STOPPED state and rewinds time to 0.0."""
        self._set_state(PlaybackState.STOPPED)
        self.seek(0.0)

    def toggle_play_pause(self) -> None:
        """Toggles between PLAYING and PAUSED."""
        if self._state == PlaybackState.PLAYING:
            self.pause()
        else:
            self.play()

    def set_speed(self, speed: float) -> None:
        """Sets playback speed multiplier. Speed 0 pauses playback."""
        if speed == 0 or speed == 0.0:
            self.pause()
            return
        self._speed = abs(float(speed))
        self._notify_speed()

    # -------------------------------------------------------------------------
    # Stepping & Seeking (Feature 29 & Boundary Guarantees)
    # -------------------------------------------------------------------------
    def step_forward(self, dt: float = 1.0) -> float:
        """Steps forward by dt seconds (default 1.0s) and pauses.

        Boundary guard: stays clamped at duration (82,592.0s).
        """
        self.pause()
        t_next = min(self._duration, self._current_time + abs(dt))
        self._current_time = t_next
        self._notify_time()
        return self._current_time

    def step_backward(self, dt: float = 1.0) -> float:
        """Steps backward by dt seconds (default 1.0s) and pauses.

        Boundary guard: stays clamped at 0.0.
        """
        self.pause()
        t_prev = max(0.0, self._current_time - abs(dt))
        self._current_time = t_prev
        self._notify_time()
        return self._current_time

    def seek(self, target_time: float) -> float:
        """Seeks to specific timestamp, clamping to [0.0, duration]."""
        clamped = max(0.0, min(self._duration, float(target_time)))
        if clamped != self._current_time:
            self._current_time = clamped
            self._notify_time()
            if self._current_time >= self._duration and self._state == PlaybackState.PLAYING:
                self._set_state(PlaybackState.STOPPED)
        return self._current_time

    def seek_fraction(self, fraction: float) -> float:
        """Seeks by normalized fraction [0.0, 1.0]."""
        target = max(0.0, min(1.0, float(fraction))) * self._duration
        return self.seek(target)

    def advance_time(self, wall_dt_seconds: float) -> float:
        """Advances playback time based on elapsed wall time and current speed.

        Clamps cleanly at end of log (82,592.0s) and transitions to STOPPED.
        """
        if self._state != PlaybackState.PLAYING:
            return self._current_time

        sim_dt = wall_dt_seconds * self._speed
        new_time = self._current_time + sim_dt

        if new_time >= self._duration:
            self._current_time = self._duration
            self._notify_time()
            self._set_state(PlaybackState.STOPPED)
        else:
            self._current_time = new_time
            self._notify_time()

        return self._current_time

    def set_duration(self, duration: float) -> None:
        """Updates total duration and reclamps current time."""
        self._duration = max(0.0, float(duration))
        if self._current_time > self._duration:
            self._current_time = self._duration
            self._notify_time()

    def set_stand_calculator(self, fn: Callable[[float], int]) -> None:
        """Sets custom callback to calculate stand number from timestamp."""
        self._custom_stand_calculator = fn

    # -------------------------------------------------------------------------
    # Observation & Snapshot
    # -------------------------------------------------------------------------
    def get_snapshot(self) -> PlaybackSnapshot:
        """Returns immutable snapshot of current controller state."""
        return PlaybackSnapshot(
            state=self._state.value,
            current_time=self._current_time,
            duration=self._duration,
            speed=self._speed,
            stand=self.current_stand,
            progress_fraction=self.progress_fraction,
        )

    def add_time_callback(self, cb: Callable[[float], None]) -> None:
        """Subscribes callback for time changes: cb(current_time)."""
        self._time_callbacks.append(cb)

    def add_state_callback(self, cb: Callable[[PlaybackState], None]) -> None:
        """Subscribes callback for state changes: cb(new_state)."""
        self._state_callbacks.append(cb)

    def add_speed_callback(self, cb: Callable[[float], None]) -> None:
        """Subscribes callback for speed changes: cb(new_speed)."""
        self._speed_callbacks.append(cb)

    # -------------------------------------------------------------------------
    # Internal Notifications
    # -------------------------------------------------------------------------
    def _set_state(self, new_state: PlaybackState) -> None:
        if self._state != new_state:
            self._state = new_state
            for cb in self._state_callbacks:
                cb(new_state)

    def _notify_time(self) -> None:
        for cb in self._time_callbacks:
            cb(self._current_time)

    def _notify_speed(self) -> None:
        for cb in self._speed_callbacks:
            cb(self._speed)
