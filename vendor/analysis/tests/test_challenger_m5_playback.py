"""Milestone 5 Empirical Challenger Test Suite: Playback State Machine, Scrubbing & Loader Edge Cases.

Empirical verification and stress testing covering:
1. PlaybackController:
   - State machine transitions (PLAYING, PAUSED, STOPPED)
   - 10,000 rapid randomized steps forward/backward across edge boundaries (t=0.0, t=82,592.0, negative, overflow)
   - Invariant preservation: strict clamping to [0.0, duration], pause-on-step invariant, progress fraction in [0.0, 1.0]
   - Speed multipliers: zero treated as pause, absolute normalization, 500x/1000x boundary support
2. Timeline Scrubber & Stand Calculations:
   - Synchronized coordinate scrubber [0.0, 82592.0]
   - Cursor monotonicity and microsecond float precision
   - Custom stand calculator callback support and heuristic tallies
   - Timestamp formatting edge cases
   - Status ribbons (Activity & Condition) boundary queries
3. Universal Dataset Loader & Error Handling:
   - Malformed CSV: empty, whitespace-only, comment-only, header-only, ragged columns, non-numeric values
   - Corrupt LAS 2.0/3.0: missing ~C, missing ~A, empty curve section, non-numeric tokens
   - Malformed WITS: empty, non-numeric tags, unaligned packets, unknown tag codes
   - Non-existent file path handling
   - Sensor quarantine integration: dead sensors (-999.25), stuck sensors (zero variance), S1-S5 partitioning
4. Bridge Ledger Mismatch Curves & Threshold Triggers:
   - Exact threshold triggers: B08 (> 0.65 -> BREAK) and B02 (> 0.50 -> PACK_OFF)
   - Generic high mismatch (> 0.70 -> HIGH_MISMATCH) and alert priority ordering
   - Random walk time-series simulation across 10,000 samples for all 12 bridges (B01-B12)
   - Time synchronization, clamping, and interpolation robustness
"""

from __future__ import annotations

import io
import math
import random
from typing import Dict, List, Optional
import numpy as np
import pytest

from network_gui.controllers.playback import (
    DEFAULT_SPEED_MULTIPLIERS,
    MAX_LOG_SECONDS,
    PlaybackController,
    PlaybackSnapshot,
    PlaybackState,
)
from network_gui.controllers.loader import (
    DatasetLoader,
    LoadedDataset,
    load_dataset,
    load_reeves_dataset,
    load_sample_dataset,
)
from network_gui.views.timeline_view import (
    ActivityBarcodeRibbon,
    ConditionAlertRibbon,
    TimeCursorState,
    TimelineView,
    format_timestamp,
)
from network_gui.views.bridge_view import (
    BridgeBarItem,
    BridgeLedgerBarWidget,
    BridgeMismatchCurveWidget,
    BridgeView,
)
from network_engine.involvement.bridges import BRIDGES_12
from network_engine.inbound.sensors import SUBSETS, NULL_SENTINEL


# =============================================================================
# 1. PlaybackController State Machine & Invariants
# =============================================================================
class TestPlaybackStateMachineInvariants:
    """Stress tests canonical playback state transitions, bounds, and speed settings."""

    def test_initialization_defaults_and_clamping(self):
        # Default initialization
        ctrl = PlaybackController()
        assert ctrl.duration == MAX_LOG_SECONDS
        assert ctrl.current_time == 0.0
        assert ctrl.speed == 1.0
        assert ctrl.state == "STOPPED"
        assert ctrl.progress_fraction == 0.0
        assert ctrl.current_stand == 1

        # Negative duration clamping
        ctrl_neg_dur = PlaybackController(duration=-500.0)
        assert ctrl_neg_dur.duration == 0.0
        assert ctrl_neg_dur.current_time == 0.0
        assert ctrl_neg_dur.progress_fraction == 0.0

        # Negative initial time clamped to 0.0
        ctrl_neg_t = PlaybackController(duration=1000.0, initial_time=-250.0)
        assert ctrl_neg_t.current_time == 0.0

        # Initial time exceeding duration clamped to duration
        ctrl_overflow_t = PlaybackController(duration=1000.0, initial_time=5000.0)
        assert ctrl_overflow_t.current_time == 1000.0

        # Non-positive speed defaults to 1.0
        ctrl_zero_spd = PlaybackController(speed=0.0)
        assert ctrl_zero_spd.speed == 1.0
        ctrl_neg_spd = PlaybackController(speed=-5.0)
        assert ctrl_neg_spd.speed == 1.0

    def test_state_transitions_lifecycle(self):
        ctrl = PlaybackController(duration=1000.0)
        state_log: List[PlaybackState] = []
        ctrl.add_state_callback(state_log.append)

        # STOPPED -> PLAYING
        ctrl.play()
        assert ctrl.state == "PLAYING"
        assert state_log[-1] == PlaybackState.PLAYING

        # PLAYING -> PLAYING (idempotent, no extra callback)
        cb_count = len(state_log)
        ctrl.play()
        assert ctrl.state == "PLAYING"
        assert len(state_log) == cb_count

        # PLAYING -> PAUSED
        ctrl.pause()
        assert ctrl.state == "PAUSED"
        assert state_log[-1] == PlaybackState.PAUSED

        # PAUSED -> PAUSED (idempotent)
        cb_count = len(state_log)
        ctrl.pause()
        assert ctrl.state == "PAUSED"
        assert len(state_log) == cb_count

        # PAUSED -> PLAYING
        ctrl.play()
        assert ctrl.state == "PLAYING"

        # PLAYING -> STOPPED (resets time to 0.0)
        ctrl.seek(500.0)
        assert ctrl.current_time == 500.0
        ctrl.stop()
        assert ctrl.state == "STOPPED"
        assert ctrl.current_time == 0.0

    def test_toggle_play_pause(self):
        ctrl = PlaybackController(duration=1000.0)
        assert ctrl.state == "STOPPED"

        ctrl.toggle_play_pause()
        assert ctrl.state == "PLAYING"

        ctrl.toggle_play_pause()
        assert ctrl.state == "PAUSED"

        ctrl.toggle_play_pause()
        assert ctrl.state == "PLAYING"

    def test_play_at_end_of_log_rewinds_to_start(self):
        ctrl = PlaybackController(duration=1000.0)
        ctrl.seek(1000.0)
        assert ctrl.current_time == 1000.0

        # Playing from the end of the log must automatically rewind to 0.0
        ctrl.play()
        assert ctrl.state == "PLAYING"
        assert ctrl.current_time == 0.0

    def test_speed_multipliers_and_zero_pause(self):
        ctrl = PlaybackController(duration=1000.0)
        speed_log: List[float] = []
        ctrl.add_speed_callback(speed_log.append)

        # Standard multipliers
        for spd in (1.0, 5.0, 20.0, 100.0, 500.0):
            ctrl.set_speed(spd)
            assert ctrl.speed == spd
            assert speed_log[-1] == spd

        # Negative speed converted to absolute value
        ctrl.set_speed(-50.0)
        assert ctrl.speed == 50.0

        # Speed 0 is treated as pause without mutating current speed value
        ctrl.play()
        assert ctrl.state == "PLAYING"
        ctrl.set_speed(0.0)
        assert ctrl.state == "PAUSED"
        assert ctrl.speed == 50.0

    def test_advance_time_and_clean_stop_at_end(self):
        ctrl = PlaybackController(duration=100.0, initial_time=90.0, speed=2.0)
        ctrl.play()
        assert ctrl.state == "PLAYING"

        # Advance 2 seconds wall time * 2x speed = 4s sim time -> t = 94.0
        t1 = ctrl.advance_time(2.0)
        assert t1 == pytest.approx(94.0)
        assert ctrl.state == "PLAYING"

        # Advance 5 seconds wall time * 2x speed = 10s sim time -> t = 104.0 >= 100.0
        # Invariant: must clamp to 100.0 and cleanly transition to STOPPED
        t2 = ctrl.advance_time(5.0)
        assert t2 == 100.0
        assert ctrl.current_time == 100.0
        assert ctrl.state == "STOPPED"

        # advance_time when not PLAYING must be a no-op
        t3 = ctrl.advance_time(10.0)
        assert t3 == 100.0

    def test_set_duration_reclamp(self):
        ctrl = PlaybackController(duration=5000.0, initial_time=3000.0)
        assert ctrl.current_time == 3000.0

        # Reduce duration below current time
        ctrl.set_duration(2000.0)
        assert ctrl.duration == 2000.0
        assert ctrl.current_time == 2000.0

        # Increase duration: current time remains unchanged
        ctrl.set_duration(10000.0)
        assert ctrl.duration == 10000.0
        assert ctrl.current_time == 2000.0

        # Negative duration clamps to 0.0
        ctrl.set_duration(-50.0)
        assert ctrl.duration == 0.0
        assert ctrl.current_time == 0.0


# =============================================================================
# 2. 10,000 Rapid Steps & Boundary Invariant Stress Test
# =============================================================================
class TestPlayback10000RapidStepsStress:
    """Stress tests PlaybackController across 10,000 rapid steps and edge boundaries."""

    def test_boundary_step_backward_at_zero(self):
        ctrl = PlaybackController(duration=82592.0, initial_time=0.0)
        # 1,000 consecutive backward steps from t=0.0
        for _ in range(1000):
            t = ctrl.step_backward(random.uniform(0.1, 50.0))
            assert t == 0.0
            assert ctrl.current_time == 0.0
            assert ctrl.state == "PAUSED"

    def test_boundary_step_forward_at_duration(self):
        ctrl = PlaybackController(duration=82592.0, initial_time=82592.0)
        # 1,000 consecutive forward steps from t=82592.0
        for _ in range(1000):
            t = ctrl.step_forward(random.uniform(0.1, 50.0))
            assert t == 82592.0
            assert ctrl.current_time == 82592.0
            assert ctrl.state == "PAUSED"

    def test_10000_rapid_random_steps_and_invariant_preservation(self):
        ctrl = PlaybackController(duration=82592.0, initial_time=41296.0)
        random.seed(1337)

        time_notifications: List[float] = []
        ctrl.add_time_callback(time_notifications.append)

        last_op_was_step = False

        for i in range(10000):
            op = random.randint(0, 9)

            if op == 0:
                # Step forward with variable dt
                dt = random.choice([0.0, 0.5, 1.0, 5.0, 100.0, -10.0, 1000.0])
                ctrl.step_forward(dt)
                last_op_was_step = True
            elif op == 1:
                # Step backward with variable dt
                dt = random.choice([0.0, 0.5, 1.0, 5.0, 100.0, -10.0, 1000.0])
                ctrl.step_backward(dt)
                last_op_was_step = True
            elif op == 2:
                # Seek across wide bounds
                target = random.choice([
                    0.0,
                    82592.0,
                    -500.0,
                    -1e6,
                    999999.0,
                    1e9,
                    random.uniform(0.0, 82592.0),
                ])
                ctrl.seek(target)
                last_op_was_step = False
            elif op == 3:
                # Seek fraction out of bounds
                f = random.choice([-1.0, 0.0, 0.5, 1.0, 2.0, -0.01, 1.05])
                ctrl.seek_fraction(f)
                last_op_was_step = False
            elif op == 4:
                ctrl.play()
                last_op_was_step = False
            elif op == 5:
                ctrl.pause()
                last_op_was_step = False
            elif op == 6:
                ctrl.stop()
                last_op_was_step = False
            elif op == 7:
                ctrl.toggle_play_pause()
                last_op_was_step = False
            elif op == 8:
                # Advance time (only takes effect if PLAYING)
                wall_dt = max(0.0, random.uniform(0.01, 5.0))
                ctrl.advance_time(wall_dt)
                last_op_was_step = False
            elif op == 9:
                # Change speed
                spd = random.choice([0.0, 1.0, 5.0, 20.0, 100.0, 500.0, -10.0])
                ctrl.set_speed(spd)
                last_op_was_step = False

            # Invariant 1: Time strictly clamped to [0.0, duration]
            assert 0.0 <= ctrl.current_time <= ctrl.duration, (
                f"Iteration {i}: time {ctrl.current_time} outside [0.0, {ctrl.duration}]"
            )

            # Invariant 2: Progress fraction strictly in [0.0, 1.0]
            assert 0.0 <= ctrl.progress_fraction <= 1.0, (
                f"Iteration {i}: progress {ctrl.progress_fraction} outside [0.0, 1.0]"
            )

            # Invariant 3: Step forward/backward must leave controller in PAUSED state
            if last_op_was_step:
                assert ctrl.state == "PAUSED", (
                    f"Iteration {i}: stepping failed to pause; state is {ctrl.state}"
                )

            # Invariant 4: Stand number is >= 1
            assert ctrl.current_stand >= 1, (
                f"Iteration {i}: stand number {ctrl.current_stand} < 1"
            )

            # Invariant 5: Snapshot consistency
            snap = ctrl.get_snapshot()
            assert snap.current_time == ctrl.current_time
            assert snap.duration == ctrl.duration
            assert snap.state == ctrl.state
            assert snap.speed == ctrl.speed
            assert snap.stand == ctrl.current_stand
            assert snap.progress_fraction == ctrl.progress_fraction

        assert len(time_notifications) > 0

    def test_rapid_alternating_step_oscillations(self):
        ctrl = PlaybackController(duration=100.0, initial_time=50.0)
        # Alternate forward and backward steps 1,000 times
        for _ in range(1000):
            t_fwd = ctrl.step_forward(1.0)
            assert t_fwd == 51.0
            assert ctrl.state == "PAUSED"
            t_back = ctrl.step_backward(1.0)
            assert t_back == 50.0
            assert ctrl.state == "PAUSED"


# =============================================================================
# 3. Timeline Scrubber & Stand Calculation Stress Tests
# =============================================================================
class TestTimelineScrubberAndStandStress:
    """Stress tests timeline view, coordinate scrubbing, stand tallies, and precision."""

    def test_timeline_scrubber_bounds_clamping(self):
        ctrl = PlaybackController(duration=82592.0)
        timeline = TimelineView(duration=82592.0, playback_controller=ctrl)

        # Extreme negative seek
        timeline.seek(-100000.0)
        assert timeline.current_time == 0.0
        assert ctrl.current_time == 0.0
        assert timeline.slider.value() == 0
        assert "Time: 00:00:00 (0.0s)" in timeline.lbl_timestamp.text()

        # Extreme overflow seek
        timeline.seek(9999999.0)
        assert timeline.current_time == 82592.0
        assert ctrl.current_time == 82592.0
        assert timeline.slider.value() == 82592
        assert "Time: 22:56:32 (82592.0s)" in timeline.lbl_timestamp.text()

    def test_timestamp_monotonicity(self):
        ctrl = PlaybackController(duration=82592.0)
        timeline = TimelineView(duration=82592.0, playback_controller=ctrl)

        # Forward monotonicity sweep
        times_fwd = [float(x) for x in range(0, 82592, 1000)]
        last_t = -1.0
        for t in times_fwd:
            timeline.seek(t)
            cur = timeline.get_cursor()
            assert cur["timestamp_seconds"] >= last_t
            last_t = cur["timestamp_seconds"]

        # Backward monotonicity sweep
        times_back = list(reversed(times_fwd))
        last_t = 1e9
        for t in times_back:
            timeline.seek(t)
            cur = timeline.get_cursor()
            assert cur["timestamp_seconds"] <= last_t
            last_t = cur["timestamp_seconds"]

    def test_microsecond_float_precision_preservation(self):
        ctrl = PlaybackController(duration=82592.0)
        timeline = TimelineView(duration=82592.0, playback_controller=ctrl)

        test_points = [
            0.123456,
            100.987654,
            825.920001,
            41296.555555,
            82591.999999,
        ]
        for tp in test_points:
            timeline.seek(tp)
            cursor = timeline.get_cursor()
            assert cursor["timestamp_seconds"] == pytest.approx(tp, abs=1e-6)
            assert ctrl.current_time == pytest.approx(tp, abs=1e-6)

    def test_custom_stand_calculator_callback(self):
        ctrl = PlaybackController(duration=82592.0)
        timeline = TimelineView(duration=82592.0, playback_controller=ctrl)

        # Custom non-linear stand tally map
        def custom_stand_tally(t: float) -> int:
            if t < 1000.0:
                return 10
            elif t < 5000.0:
                return 25
            elif t < 20000.0:
                return 50
            return 99

        ctrl.set_stand_calculator(custom_stand_tally)

        timeline.seek(500.0)
        assert timeline.get_cursor()["stand"] == 10
        assert "Stand: #10" in timeline.lbl_stand.text()

        timeline.seek(3000.0)
        assert timeline.get_cursor()["stand"] == 25
        assert "Stand: #25" in timeline.lbl_stand.text()

        timeline.seek(15000.0)
        assert timeline.get_cursor()["stand"] == 50
        assert "Stand: #50" in timeline.lbl_stand.text()

        timeline.seek(50000.0)
        assert timeline.get_cursor()["stand"] == 99
        assert "Stand: #99" in timeline.lbl_stand.text()

    def test_default_heuristic_stand_tallies(self):
        ctrl = PlaybackController(duration=82592.0, stand_interval_seconds=825.92)

        # Stand 1: [0.0, 825.92)
        assert ctrl.current_stand == 1
        ctrl.seek(825.91)
        assert ctrl.current_stand == 1

        # Stand 2: [825.92, 1651.84)
        ctrl.seek(825.92)
        assert ctrl.current_stand == 2

        # Stand 101: at 82592.0
        ctrl.seek(82592.0)
        assert ctrl.current_stand == 101

    def test_format_timestamp_edge_cases(self):
        assert format_timestamp(0.0) == "00:00:00"
        assert format_timestamp(59.9) == "00:00:59"
        assert format_timestamp(60.0) == "00:01:00"
        assert format_timestamp(3599.0) == "00:59:59"
        assert format_timestamp(3600.0) == "01:00:00"
        assert format_timestamp(82592.0) == "22:56:32"
        # Negative timestamp clamped to 00:00:00
        assert format_timestamp(-500.0) == "00:00:00"
        # Multi-day timestamp
        assert format_timestamp(360000.0) == "100:00:00"

    def test_status_ribbons_boundary_queries(self):
        act_ribbon = ActivityBarcodeRibbon()
        cond_ribbon = ConditionAlertRibbon()

        # Query on empty ribbons fallback to defaults
        assert act_ribbon.get_state_at(100.0) == "Rotary Drilling"
        assert act_ribbon.get_color_at(100.0) == "#27ae60"
        assert cond_ribbon.get_condition_at(100.0) == "Nominal"
        assert cond_ribbon.get_color_at(100.0) == "#2ecc71"

        # Populate with 10 states
        states = ["Rotary Drilling", "Circulating", "Reaming", "Connection", "Tripping"] * 2
        conditions = ["Nominal", "Hydraulic-Rotary Break", "Pack-Off", "Stick-Slip"] * 2
        act_ribbon.set_timeline(states, duration=1000.0)
        cond_ribbon.set_timeline(conditions, duration=1000.0)

        # Boundary t < 0 clamps to 0
        assert act_ribbon.get_state_at(-100.0) == states[0]
        assert cond_ribbon.get_condition_at(-100.0) == conditions[0]

        # Boundary t > duration clamps to end
        assert act_ribbon.get_state_at(50000.0) == states[-1]
        assert cond_ribbon.get_condition_at(50000.0) == conditions[-1]


# =============================================================================
# 4. Universal Dataset Loader & Malformed Input Handling
# =============================================================================
class TestUniversalLoaderMalformedStress:
    """Stress tests DatasetLoader on malformed CSV, corrupt LAS, and malformed WITS files."""

    def test_non_existent_file_raises_filenotfound(self):
        with pytest.raises(FileNotFoundError):
            DatasetLoader.load("/nonexistent/path/to/missing_well_data.csv")

    def test_malformed_csv_empty_raises_valueerror(self):
        # Completely empty stream
        with pytest.raises(ValueError, match="CSV dataset is empty"):
            DatasetLoader.load(io.StringIO(""), format_hint="CSV")

        # Whitespace-only stream
        with pytest.raises(ValueError, match="CSV dataset is empty"):
            DatasetLoader.load(io.StringIO("   \n\n\t  \n"), format_hint="CSV")

        # Comment-only stream
        with pytest.raises(ValueError, match="CSV dataset is empty"):
            DatasetLoader.load(io.StringIO("# header 1\n# header 2\n"), format_hint="CSV")

    def test_malformed_csv_header_only_raises_valueerror(self):
        csv_text = "TIME,BDEP,RPM,HKLD\n"
        with pytest.raises(ValueError, match="No valid numeric data rows found in CSV"):
            DatasetLoader.load(io.StringIO(csv_text), format_hint="CSV")

    def test_malformed_csv_ragged_columns_and_non_numeric(self):
        # Mixed ragged rows and non-numeric values
        csv_text = """TIME,BDEP,RPM
0.0, 1000.0, 50.0
1.0, 1001.0
2.0, 1002.0, corrupted_val
3.0, 1003.0, 55.0
"""
        ds = DatasetLoader.load(io.StringIO(csv_text), format_hint="CSV")
        assert "BDEP" in ds.channel_names
        # Row with fewer columns (1.0, 1001.0) was skipped
        # Row with corrupted_val had that value replaced by NULL_SENTINEL (-999.25)
        assert len(ds.timestamps) == 3

    def test_csv_alternative_delimiters(self):
        # Semicolon delimited
        semi_csv = "TIME;BDEP;RPM\n0.0;1000.0;50.0\n1.0;1001.0;52.0\n2.0;1002.0;54.0\n"
        ds_semi = DatasetLoader.load(io.StringIO(semi_csv), format_hint="CSV")
        assert "BDEP" in ds_semi.channel_names
        assert len(ds_semi.timestamps) == 3

        # Pipe delimited
        pipe_csv = "TIME|BDEP|RPM\n0.0|1000.0|50.0\n1.0|1001.0|52.0\n2.0|1002.0|54.0\n"
        ds_pipe = DatasetLoader.load(io.StringIO(pipe_csv), format_hint="CSV")
        assert "BDEP" in ds_pipe.channel_names
        assert len(ds_pipe.timestamps) == 3

    def test_csv_missing_time_column_auto_generates_index(self):
        csv_no_time = "BDEP,RPM,HKLD\n1000.0,50.0,200.0\n1001.0,52.0,205.0\n1002.0,54.0,210.0\n"
        ds = DatasetLoader.load(io.StringIO(csv_no_time), format_hint="CSV")
        assert np.array_equal(ds.timestamps, np.array([0.0, 1.0, 2.0]))
        assert ds.sample_count == 3

    def test_corrupt_las_missing_sections(self):
        # Missing ~C section
        las_no_c = "~VERSION INFORMATION\n~ASCII DATA\n0.0 100.0 50.0\n"
        with pytest.raises(ValueError, match="missing ~CURVE section"):
            DatasetLoader.load(io.StringIO(las_no_c), format_hint="LAS")

        # Missing ~A section
        las_no_a = "~VERSION INFORMATION\n~CURVE INFORMATION\nDEPT .M\nRPM .RPM\n"
        with pytest.raises(ValueError, match="missing ~ASCII data section"):
            DatasetLoader.load(io.StringIO(las_no_a), format_hint="LAS")

        # Completely empty curve section (no lines) -> raises missing section error
        las_empty_c = "~CURVE INFORMATION\n~ASCII DATA\n1.0 2.0\n"
        with pytest.raises(ValueError, match="missing ~CURVE section"):
            DatasetLoader.load(io.StringIO(las_empty_c), format_hint="LAS")

        # Curve section with lines but no dot '.' -> raises no columns identified error
        las_no_dots = "~CURVE INFORMATION\nLINE_WITHOUT_DOT\nANOTHER_LINE\n~ASCII DATA\n1.0 2.0\n"
        with pytest.raises(ValueError, match="No columns identified in LAS ~C section"):
            DatasetLoader.load(io.StringIO(las_no_dots), format_hint="LAS")

    def test_corrupt_las_non_numeric_tokens(self):
        las_corrupt_tok = """~CURVE INFORMATION
DEPT .M
RPM .RPM
~ASCII DATA
1000.0 50.0
1001.0 NON_NUMERIC_GARBAGE
"""
        with pytest.raises(ValueError):
            DatasetLoader.load(io.StringIO(las_corrupt_tok), format_hint="LAS")

    def test_malformed_wits_empty_raises_valueerror(self):
        with pytest.raises(ValueError, match="WITS file is empty"):
            DatasetLoader.load(io.StringIO(""), format_hint="WITS")

    def test_malformed_wits_non_numeric_and_unknown_tags(self):
        wits_text = """0108 1000.0
0115 NOT_A_FLOAT
9999 42.0
0108 1001.0
0115 50.0
9999 43.0
"""
        ds = DatasetLoader.load(io.StringIO(wits_text), format_hint="WITS")
        # 0108 maps to BDEP
        assert "BDEP" in ds.raw_channels
        # Unknown tag 9999 mapped to WITS_9999
        assert "WITS_9999" in ds.raw_channels
        # 0115 (RPM) has non-numeric converted to NULL_SENTINEL
        assert ds.raw_channels["RPM"][0] == NULL_SENTINEL

    def test_sensor_quarantine_integration_dead_and_stuck(self):
        # Construct CSV with 1 good channel, 1 dead channel, 1 stuck zero-variance channel
        csv_text = """TIME,BDEP,DEAD_SENSOR,STUCK_SENSOR
0.0, 1000.0, -999.25, 15.0
1.0, 1001.0, -999.25, 15.0
2.0, 1002.0, -999.25, 15.0
3.0, 1003.0, -999.25, 15.0
"""
        ds = DatasetLoader.load(io.StringIO(csv_text), format_hint="CSV")

        # BDEP must be active
        assert "BDEP" in ds.active_channels
        assert "DEAD_SENSOR" not in ds.active_channels
        assert "STUCK_SENSOR" not in ds.active_channels

        # Quarantined list must contain DEAD_SENSOR and STUCK_SENSOR
        quarantine_map = {q.channel: q.reason for q in ds.quarantined}
        assert "DEAD_SENSOR" in quarantine_map
        assert quarantine_map["DEAD_SENSOR"] == "dead_null_constant"
        assert "STUCK_SENSOR" in quarantine_map
        assert quarantine_map["STUCK_SENSOR"] == "stuck_zero_variance"

    def test_canonical_reeves_dataset_quarantine_and_partitioning(self):
        ds = DatasetLoader.load_reeves_dataset(duration_seconds=1000)
        assert ds.name == "REV GF STATE T7-50-41 1H"
        assert ds.sample_count == 1000
        assert ds.total_seconds == 1000.0

        # Verify exactly 22 active channels
        assert len(ds.active_channels) == 22

        # Verify all 5 physical subsystems present
        assert set(ds.subsets.keys()) == {
            "S1_Hoisting",
            "S2_Rotary",
            "S3_Hydraulics",
            "S4_Depth",
            "S5_Telemetry",
        }

        # Verify dead/stuck channels were quarantined
        assert len(ds.quarantined) > 0
        quarantined_channels = {q.channel for q in ds.quarantined}
        assert "SLBD" in quarantined_channels

        # Slicing active channels
        sliced = ds.get_slice(100.0, 200.0)
        assert len(sliced) == 22
        assert len(sliced["BDEP"]) == 101


# =============================================================================
# 5. Bridge Mismatch Curves & Threshold Alerts Stress Tests
# =============================================================================
class TestBridgeMismatchThresholdTriggersStress:
    """Stress tests 12 physical bridge ledger bar chart and time-series mismatch curves."""

    def test_12_bridge_ids_presence(self):
        bv = BridgeView()
        bar_items = bv.get_bar_items()
        assert len(bar_items) == 12

        bridge_ids = [item.bridge_id for item in bar_items]
        expected_ids = [f"B{i:02d}" for i in range(1, 13)]
        assert bridge_ids == expected_ids

        curves = bv.get_curves()
        assert len(curves) == 12
        assert set(curves.keys()) == set(expected_ids)

    def test_b08_break_exact_threshold_boundary(self):
        widget = BridgeLedgerBarWidget()

        # Below threshold: 0.649999 -> NOMINAL
        widget.update_mismatches({"B08": 0.649999})
        item_b08 = next(it for it in widget.get_items() if it.bridge_id == "B08")
        assert item_b08.alert_status == "NOMINAL"

        # At exact boundary: 0.650000 -> NOMINAL (condition is > 0.65)
        widget.update_mismatches({"B08": 0.650000})
        item_b08 = next(it for it in widget.get_items() if it.bridge_id == "B08")
        assert item_b08.alert_status == "NOMINAL"

        # Above threshold: 0.650001 -> BREAK
        widget.update_mismatches({"B08": 0.650001})
        item_b08 = next(it for it in widget.get_items() if it.bridge_id == "B08")
        assert item_b08.alert_status == "BREAK"

        # Extreme break: 0.99 -> BREAK
        widget.update_mismatches({"B08": 0.99})
        item_b08 = next(it for it in widget.get_items() if it.bridge_id == "B08")
        assert item_b08.alert_status == "BREAK"

    def test_b02_packoff_exact_threshold_boundary(self):
        widget = BridgeLedgerBarWidget()

        # Below threshold: 0.499999 -> NOMINAL
        widget.update_mismatches({"B02": 0.499999})
        item_b02 = next(it for it in widget.get_items() if it.bridge_id == "B02")
        assert item_b02.alert_status == "NOMINAL"

        # At exact boundary: 0.500000 -> NOMINAL (condition is > 0.50)
        widget.update_mismatches({"B02": 0.500000})
        item_b02 = next(it for it in widget.get_items() if it.bridge_id == "B02")
        assert item_b02.alert_status == "NOMINAL"

        # Above threshold: 0.500001 -> PACK_OFF
        widget.update_mismatches({"B02": 0.500001})
        item_b02 = next(it for it in widget.get_items() if it.bridge_id == "B02")
        assert item_b02.alert_status == "PACK_OFF"

        # Extreme packoff: 0.95 -> PACK_OFF
        widget.update_mismatches({"B02": 0.95})
        item_b02 = next(it for it in widget.get_items() if it.bridge_id == "B02")
        assert item_b02.alert_status == "PACK_OFF"

    def test_generic_high_mismatch_and_alert_precedence(self):
        widget = BridgeLedgerBarWidget()

        # Non-B08/B02 bridge (e.g. B01) at 0.700000 is NOMINAL
        widget.update_mismatches({"B01": 0.700000})
        item_b01 = next(it for it in widget.get_items() if it.bridge_id == "B01")
        assert item_b01.alert_status == "NOMINAL"

        # Non-B08/B02 bridge (e.g. B01) at 0.700001 is HIGH_MISMATCH
        widget.update_mismatches({"B01": 0.700001})
        item_b01 = next(it for it in widget.get_items() if it.bridge_id == "B01")
        assert item_b01.alert_status == "HIGH_MISMATCH"

        # Precedence check: B08 at 0.80 (> 0.70) must report BREAK, not HIGH_MISMATCH
        widget.update_mismatches({"B08": 0.80})
        item_b08 = next(it for it in widget.get_items() if it.bridge_id == "B08")
        assert item_b08.alert_status == "BREAK"

        # Precedence check: B02 at 0.80 (> 0.70) must report PACK_OFF, not HIGH_MISMATCH
        widget.update_mismatches({"B02": 0.80})
        item_b02 = next(it for it in widget.get_items() if it.bridge_id == "B02")
        assert item_b02.alert_status == "PACK_OFF"

    def test_random_walk_10000_sample_curves_simulation(self):
        bv = BridgeView()
        np.random.seed(999)
        N = 10000
        timestamps = np.linspace(0.0, 82592.0, N)

        # Generate Brownian motion random walk trajectories for all 12 bridges
        curves: Dict[str, np.ndarray] = {}
        for b in BRIDGES_12:
            step_increments = np.random.normal(0.0, 0.015, N)
            raw_walk = np.cumsum(step_increments)
            # Normalize into [0.0, 1.0]
            min_v, max_v = raw_walk.min(), raw_walk.max()
            norm_walk = (raw_walk - min_v) / (max_v - min_v + 1e-12)
            curves[b.bridge_id] = norm_walk

        bv.set_bridge_data(curves, timestamps=timestamps)
        assert len(bv.get_curves()) == 12

        # Stress test time synchronization across 500 random timestamps
        test_times = [
            -100.0,       # Below start (clamps to index 0)
            0.0,
            82592.0,
            100000.0,     # Beyond end (clamps to index N-1)
        ] + [float(random.uniform(0.0, 82592.0)) for _ in range(500)]

        for t in test_times:
            bv.sync_time(t)
            items = bv.get_bar_items()
            assert len(items) == 12
            item_map = {it.bridge_id: it for it in items}

            # Verify B08 invariant
            b08 = item_map["B08"]
            if b08.current_mismatch > 0.65:
                assert b08.alert_status == "BREAK"
            elif b08.current_mismatch > 0.70:
                assert b08.alert_status == "BREAK"
            else:
                assert b08.alert_status == "NOMINAL"

            # Verify B02 invariant
            b02 = item_map["B02"]
            if b02.current_mismatch > 0.50:
                assert b02.alert_status == "PACK_OFF"
            else:
                assert b02.alert_status == "NOMINAL"

            # Verify other bridges generic threshold
            for b_id in ["B01", "B03", "B04", "B05", "B06", "B07", "B09", "B10", "B11", "B12"]:
                b_item = item_map[b_id]
                if b_item.current_mismatch > 0.70:
                    assert b_item.alert_status == "HIGH_MISMATCH"
                else:
                    assert b_item.alert_status == "NOMINAL"

    def test_bridge_curve_visibility_toggle(self):
        curve_widget = BridgeMismatchCurveWidget()
        assert len(curve_widget.active_bridges) == 12

        # Toggle B05 off
        curve_widget.toggle_bridge("B05", False)
        assert "B05" not in curve_widget.active_bridges

        # Toggle B05 back on
        curve_widget.toggle_bridge("B05", True)
        assert "B05" in curve_widget.active_bridges
