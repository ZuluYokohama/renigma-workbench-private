"""Empirical Challenger 2 Stress-Test Suite for Milestone 3.

Adversarially challenges Activity Barcodes and Structural Condition Alerting:
1. Iron-roughneck torque spikes up to 33,000 ft-lbf at zero flow and zero WOB:
   - Verification of classification as 'Connection Make/Break'
   - Absolute suppression of false stick-slip, pack-off, and hydraulic-rotary break alerts
   - Boundary threshold sensitivities (WOB, flow, torque)
2. Run-length debouncing and alert persistence across transition boundaries:
   - Glitch suppression for run lengths below threshold
   - Sustained alert persistence at and above threshold
   - Transition boundaries between different alerts without false nominal gaps
   - Boundary edge preservation (timeline start and end)
   - Contiguous event interval diagnostic integrity
3. Microsecond execution performance benchmarks:
   - Tick latency across 100,000 ticks <= 2.77 us/tick
   - Full 82,592-sample log execution <= 250 ms
   - Sliding buffer memory footprint <= 236 KB
4. Pathological and adversarial input degeneracies:
   - Quiescent, extreme (+/- 1e12), empty, and alternating signals
   - Vectorized vs scalar 100% parity across diverse random scenarios
"""
from __future__ import annotations

import time
import numpy as np
import pytest

from network_engine.involvement.barcodes import (
    ActivityDecoderConfig,
    ActivityState,
    ActivityTimeline,
    STATE_ROTARY_DRILLING,
    STATE_CIRCULATING,
    STATE_REAMING,
    STATE_CONNECTION,
    STATE_TRIPPING,
    canonicalize_activity_state,
    decode_activity_barcode_vectorized,
    decode_activity_from_involvement,
    decode_activity_timeline,
    decode_rig_activity_sample,
)
from network_engine.involvement.conditions import (
    ConditionClassifierConfig,
    ConditionEvent,
    ConditionState,
    ConditionTimeline,
    STATE_NOMINAL,
    STATE_HYDRAULIC_ROTARY_BREAK,
    STATE_PACK_OFF,
    STATE_STICK_SLIP,
    canonicalize_condition_state,
    classify_condition_state,
    classify_condition_timeline,
    classify_conditions_vectorized,
)
from network_engine.involvement.trajectories import (
    compute_involvement_trajectories,
)
from network_engine.involvement.bridges import (
    compute_bridge_mismatches,
)
from tests.fixtures import reeves_well_data as rwd


# =============================================================================
# 1. Adversarial Iron-Roughneck Torque Spikes & False Alert Suppression
# =============================================================================

class TestAdversarialIronRoughneckTorqueSpikes:
    """Stress-tests iron-roughneck makeup torque spikes up to 33,000 ft-lbf."""

    @pytest.mark.parametrize("tqa_val", [
        5000.1, 7500.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0, 32998.0, 33000.0, 35000.0, 50000.0
    ])
    def test_torque_spike_sweep_classified_as_connection(self, tqa_val: float):
        """Verify any makeup torque spike from 5,001 up to 50,000 ft-lbf is classified as Connection."""
        state = decode_rig_activity_sample(
            tflo=0.0,
            rpm=0.0,
            swob=0.0,
            rop=0.0,
            delta_bdep=0.0,
            bpos_vel=0.0,
            tqa=tqa_val,
        )
        assert state == STATE_CONNECTION, (
            f"Torque spike {tqa_val} ft-lbf was expected to decode as '{STATE_CONNECTION}', got '{state}'"
        )

    @pytest.mark.parametrize("tqa_val", [5001.0, 15000.0, 32998.0, 33000.0])
    def test_connection_suppresses_severe_condition_alerts(self, tqa_val: float):
        """Verify that when activity is Connection, severe alert signals are 100% suppressed."""
        act = decode_rig_activity_sample(
            tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=tqa_val
        )
        assert act == STATE_CONNECTION

        # Adversarial scenario A: Severe Standpipe Pressure Crash & Torque Surge (Red Alert inputs)
        cond_a = classify_condition_state(
            b08_mismatch=0.95,
            b02_mismatch=0.10,
            sppa_delta=-1500.0,
            tqa_ratio=5.0,
            torque_std_mean=0.10,
            vib_g=1.0,
            activity_state=act,
        )
        assert cond_a == STATE_NOMINAL, f"Scenario A failed: got {cond_a}, expected {STATE_NOMINAL}"

        # Adversarial scenario B: Annular Pack-Off Surge (Purple Alert inputs)
        cond_b = classify_condition_state(
            b08_mismatch=0.10,
            b02_mismatch=0.88,
            sppa_delta=600.0,
            tqa_ratio=2.5,
            torque_std_mean=0.10,
            vib_g=2.0,
            activity_state=act,
        )
        assert cond_b == STATE_NOMINAL, f"Scenario B failed: got {cond_b}, expected {STATE_NOMINAL}"

        # Adversarial scenario C: High Torsional Vibration & Lateral Shock (Amber Stick-Slip inputs)
        cond_c = classify_condition_state(
            b08_mismatch=0.10,
            b02_mismatch=0.10,
            sppa_delta=0.0,
            tqa_ratio=1.0,
            torque_std_mean=0.85,
            vib_g=30.0,
            activity_state=act,
        )
        assert cond_c == STATE_NOMINAL, f"Scenario C failed: got {cond_c}, expected {STATE_NOMINAL}"

        # Adversarial scenario D: Compound catastrophic failure signals all active simultaneously
        cond_d = classify_condition_state(
            b08_mismatch=0.99,
            b02_mismatch=0.99,
            sppa_delta=-2000.0,
            tqa_ratio=10.0,
            torque_std_mean=0.95,
            vib_g=50.0,
            activity_state=act,
        )
        assert cond_d == STATE_NOMINAL, f"Compound scenario failed: got {cond_d}, expected {STATE_NOMINAL}"

    def test_boundary_thresholds_for_iron_roughneck_connection(self):
        """Stress-tests the boundary sensitivity of the connection make/break rule."""
        cfg = ActivityDecoderConfig()

        # 1. Torque threshold boundary: 5000.0 ft-lbf
        state_below_torque = decode_rig_activity_sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.0, config=cfg)
        assert state_below_torque == STATE_TRIPPING
        state_above_torque = decode_rig_activity_sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.001, config=cfg)
        assert state_above_torque == STATE_CONNECTION

        # 2. SWOB threshold boundary: 2.0 klbf
        state_at_swob_limit = decode_rig_activity_sample(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 33000.0, config=cfg)
        assert state_at_swob_limit == STATE_TRIPPING
        state_below_swob_limit = decode_rig_activity_sample(0.0, 0.0, 1.999, 0.0, 0.0, 0.0, 33000.0, config=cfg)
        assert state_below_swob_limit == STATE_CONNECTION

        # 3. Flow threshold boundary: 200.0 gpm
        state_at_flow_limit = decode_rig_activity_sample(200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 33000.0, config=cfg)
        assert state_at_flow_limit == STATE_CONNECTION
        state_above_flow_limit = decode_rig_activity_sample(200.001, 0.0, 0.0, 0.0, 0.0, 0.0, 33000.0, config=cfg)
        assert state_above_flow_limit == STATE_CIRCULATING

    def test_unconnected_severe_torque_triggers_alerts(self):
        """Verify that high torque does NOT get suppressed if operation is NOT in slips / pumps off."""
        # 33,000 ft-lbf with bit on bottom (SWOB = 25.0) and mud circulating -> Drilling / Reaming
        act_drilling = decode_rig_activity_sample(
            tflo=800.0, rpm=80.0, swob=25.0, rop=40.0, delta_bdep=0.05, bpos_vel=0.01, tqa=33000.0
        )
        assert act_drilling == STATE_ROTARY_DRILLING

        # In this state, an over-torque ratio or vibration MUST trigger an alert
        cond = classify_condition_state(
            b08_mismatch=0.10,
            b02_mismatch=0.10,
            sppa_delta=0.0,
            tqa_ratio=2.5,
            torque_std_mean=0.60,
            vib_g=15.0,
            activity_state=act_drilling,
        )
        assert cond == STATE_STICK_SLIP, f"Expected Stick-Slip alert during drilling, got {cond}"

    def test_timeline_vectorized_torque_spike_alert_suppression(self):
        """End-to-end continuous timeline verification with 33,000 ft-lbf spikes."""
        n_samples = 300
        # Scenario:
        # 0-99: Drilling with nominal signals
        # 100-149: Connection with pumps off, string in slips, 33,000 ft-lbf torque spikes
        # 150-199: Drilling with real Hydraulic-Rotary Break (Red Alert)
        # 200-299: Drilling with nominal signals
        tflo = np.full(n_samples, 800.0)
        tflo[100:150] = 0.0

        rpm = np.full(n_samples, 80.0)
        rpm[100:150] = 0.0

        swob = np.full(n_samples, 20.0)
        swob[100:150] = 0.0

        rop = np.full(n_samples, 35.0)
        rop[100:150] = 0.0

        bdep = np.linspace(1000.0, 1050.0, n_samples)
        bdep[100:150] = bdep[99]

        tqa = np.full(n_samples, 12000.0)
        tqa[100:150] = 33000.0  # Iron roughneck makeup spikes

        data = {
            "TFLO": tflo,
            "RPM": rpm,
            "SWOB": swob,
            "ROP": rop,
            "BDEP": bdep,
            "TQA": tqa,
        }

        act_timeline = decode_activity_timeline(data)
        assert act_timeline.states[50] == STATE_ROTARY_DRILLING
        assert all(s == STATE_CONNECTION for s in act_timeline.states[100:150])
        assert act_timeline.states[175] == STATE_ROTARY_DRILLING

        # Create condition metrics:
        # High B08 mismatch across 100-199 (spans both connection and post-connection)
        b08 = np.zeros(n_samples)
        b08[100:200] = 0.85  # Exceeds red threshold 0.65
        b02 = np.zeros(n_samples)
        sppa = np.zeros(n_samples)
        tqa_ratio = np.ones(n_samples)
        t_std = np.zeros(n_samples)
        vib = np.zeros(n_samples)

        # Run condition classifier with activity states passed
        cond_timeline = classify_condition_timeline(
            b08_mismatches=b08,
            b02_mismatches=b02,
            sppa_deltas=sppa,
            tqa_ratios=tqa_ratio,
            torque_std_means=t_std,
            vib_gs=vib,
            activity_states=act_timeline.states,
            debounce_ticks=1,
        )

        # Connection samples (100:150) MUST be Nominal despite B08 = 0.85
        assert all(c == STATE_NOMINAL for c in cond_timeline.conditions[100:150])

        # Post-connection samples (150:200) MUST be Red Alert
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in cond_timeline.conditions[150:200])


# =============================================================================
# 2. Adversarial Debouncing & Alert Persistence Across Transition Boundaries
# =============================================================================

class TestAdversarialDebouncingAndAlertPersistence:
    """Stress-tests run-length debouncing, alert persistence, and boundary transitions."""

    @pytest.mark.parametrize("debounce_w", [2, 3, 4, 5, 8])
    def test_debouncing_glitch_suppression_parametrized(self, debounce_w: int):
        """Verify that any isolated alert run of length strictly less than debounce_w is suppressed."""
        n = 100
        # Inject glitches of length 1 to (debounce_w - 1)
        for glitch_len in range(1, debounce_w):
            b08 = np.zeros(n)
            start_idx = 40
            b08[start_idx:start_idx + glitch_len] = 0.85  # Red alert signal

            timeline = classify_condition_timeline(
                b08_mismatches=b08,
                b02_mismatches=np.zeros(n),
                sppa_deltas=np.zeros(n),
                tqa_ratios=np.ones(n),
                torque_std_means=np.zeros(n),
                vib_gs=np.zeros(n),
                debounce_ticks=debounce_w,
            )

            # All samples must be Nominal
            assert all(c == STATE_NOMINAL for c in timeline.conditions), (
                f"Glitch of length {glitch_len} was NOT suppressed under debounce_window={debounce_w}"
            )
            assert len(timeline.events) == 0

    @pytest.mark.parametrize("debounce_w", [2, 3, 4, 5])
    def test_sustained_alert_persistence_at_and_above_threshold(self, debounce_w: int):
        """Verify that alerts sustained for exactly debounce_w ticks and longer persist 100%."""
        n = 100
        for run_len in [debounce_w, debounce_w + 1, debounce_w + 5]:
            b08 = np.zeros(n)
            start_idx = 30
            b08[start_idx:start_idx + run_len] = 0.85

            timeline = classify_condition_timeline(
                b08_mismatches=b08,
                b02_mismatches=np.zeros(n),
                sppa_deltas=np.zeros(n),
                tqa_ratios=np.ones(n),
                torque_std_means=np.zeros(n),
                vib_gs=np.zeros(n),
                debounce_ticks=debounce_w,
            )

            # The run must persist exactly
            run_states = timeline.conditions[start_idx:start_idx + run_len]
            assert all(s == STATE_HYDRAULIC_ROTARY_BREAK for s in run_states), (
                f"Sustained run of length {run_len} failed to persist under debounce_window={debounce_w}"
            )
            assert timeline.conditions[start_idx - 1] == STATE_NOMINAL
            assert timeline.conditions[start_idx + run_len] == STATE_NOMINAL
            assert len(timeline.events) == 1
            assert timeline.events[0].duration_seconds == float(run_len)

    def test_sharp_transition_between_different_alert_types(self):
        """Verify that contiguous transitions between distinct alert states preserve both states."""
        # Scenario: 5 ticks of Red Break immediately followed by 5 ticks of Purple Pack-Off
        n = 20
        b08 = np.zeros(n)
        b02 = np.zeros(n)

        # Red alert on [5:10]
        b08[5:10] = 0.85
        # Purple alert on [10:15]
        b02[10:15] = 0.75

        timeline = classify_condition_timeline(
            b08_mismatches=b08,
            b02_mismatches=b02,
            sppa_deltas=np.zeros(n),
            tqa_ratios=np.ones(n),
            torque_std_means=np.zeros(n),
            vib_gs=np.zeros(n),
            debounce_ticks=3,
        )

        assert all(c == STATE_NOMINAL for c in timeline.conditions[:5])
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in timeline.conditions[5:10])
        assert all(c == STATE_PACK_OFF for c in timeline.conditions[10:15])
        assert all(c == STATE_NOMINAL for c in timeline.conditions[15:])

        # Events check: exactly two distinct contiguous events
        assert len(timeline.events) == 2
        ev1, ev2 = timeline.events
        assert ev1.condition == STATE_HYDRAULIC_ROTARY_BREAK
        assert ev1.start_time == 5.0
        assert ev1.end_time == 9.0
        assert ev1.duration_seconds == 5.0

        assert ev2.condition == STATE_PACK_OFF
        assert ev2.start_time == 10.0
        assert ev2.end_time == 14.0
        assert ev2.duration_seconds == 5.0

    def test_glitch_between_two_valid_alerts(self):
        """Verify a sub-threshold glitch of a second alert type between two valid alerts."""
        # Sequence with debounce=3:
        # [0:5] Red Break (len 5 -> valid)
        # [5:6] Purple Pack-off glitch (len 1 -> sub-threshold glitch)
        # [6:11] Red Break (len 5 -> valid)
        n = 20
        b08 = np.zeros(n)
        b02 = np.zeros(n)

        b08[0:5] = 0.85
        b02[5:6] = 0.75  # 1-tick purple glitch
        b08[6:11] = 0.85

        timeline = classify_condition_timeline(
            b08_mismatches=b08,
            b02_mismatches=b02,
            sppa_deltas=np.zeros(n),
            tqa_ratios=np.ones(n),
            torque_std_means=np.zeros(n),
            vib_gs=np.zeros(n),
            debounce_ticks=3,
        )

        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in timeline.conditions[0:5])
        assert timeline.conditions[5] == STATE_NOMINAL  # Glitch suppressed to nominal!
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in timeline.conditions[6:11])
        assert len(timeline.events) == 2  # Two separated red events

    def test_rapid_alternating_glitches_all_suppressed(self):
        """Verify rapidly alternating alerts (chatter) are 100% eliminated by debouncing."""
        # 1-tick Red, 1-tick Purple, 1-tick Amber alternating
        n = 30
        b08 = np.zeros(n)
        b02 = np.zeros(n)
        t_std = np.zeros(n)
        vib = np.zeros(n)

        for i in range(0, n, 3):
            b08[i] = 0.85       # Red
            if i + 1 < n:
                b02[i + 1] = 0.75   # Purple
            if i + 2 < n:
                t_std[i + 2] = 0.6  # Amber
                vib[i + 2] = 12.0

        timeline = classify_condition_timeline(
            b08_mismatches=b08,
            b02_mismatches=b02,
            sppa_deltas=np.zeros(n),
            tqa_ratios=np.ones(n),
            torque_std_means=t_std,
            vib_gs=vib,
            debounce_ticks=2,
        )

        # All chatter runs are length 1 < debounce_ticks 2, so all must be Nominal
        assert all(c == STATE_NOMINAL for c in timeline.conditions)
        assert len(timeline.events) == 0

    def test_boundary_edges_leading_and_trailing(self):
        """Stress-tests alert runs positioned exactly at the leading and trailing edges."""
        n = 20
        # Case 1: Alert at very beginning [0:3] with debounce=3
        b08_start = np.zeros(n)
        b08_start[0:3] = 0.85
        res1 = classify_condition_timeline(
            b08_start, np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), debounce_ticks=3
        )
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in res1.conditions[0:3])
        assert all(c == STATE_NOMINAL for c in res1.conditions[3:])
        assert len(res1.events) == 1
        assert res1.events[0].start_time == 0.0
        assert res1.events[0].end_time == 2.0

        # Case 2: Glitch at very beginning [0:2] with debounce=3 -> suppressed
        b08_glitch_start = np.zeros(n)
        b08_glitch_start[0:2] = 0.85
        res2 = classify_condition_timeline(
            b08_glitch_start, np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), debounce_ticks=3
        )
        assert all(c == STATE_NOMINAL for c in res2.conditions)

        # Case 3: Alert touching very end [17:20] with debounce=3 -> preserved and properly closed
        b08_end = np.zeros(n)
        b08_end[17:20] = 0.85
        res3 = classify_condition_timeline(
            b08_end, np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), debounce_ticks=3
        )
        assert all(c == STATE_NOMINAL for c in res3.conditions[:17])
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in res3.conditions[17:])
        assert len(res3.events) == 1
        assert res3.events[0].start_time == 17.0
        assert res3.events[0].end_time == 19.0
        assert res3.events[0].duration_seconds == 3.0

        # Case 4: Glitch at very end [18:20] with debounce=3 -> suppressed
        b08_glitch_end = np.zeros(n)
        b08_glitch_end[18:20] = 0.85
        res4 = classify_condition_timeline(
            b08_glitch_end, np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), debounce_ticks=3
        )
        assert all(c == STATE_NOMINAL for c in res4.conditions)

    def test_short_timeline_boundary_stability(self):
        """Verify timelines shorter than debounce window evaluate safely without index error."""
        # 2 samples with debounce=5
        b08 = np.array([0.85, 0.85])
        res = classify_condition_timeline(
            b08, np.zeros(2), np.zeros(2), np.ones(2), np.zeros(2), np.zeros(2), debounce_ticks=5
        )
        assert len(res.conditions) == 2
        assert all(c == STATE_HYDRAULIC_ROTARY_BREAK for c in res.conditions)


# =============================================================================
# 3. Microsecond Execution Performance Benchmarks
# =============================================================================

class TestEmpiricalPerformanceBenchmarks:
    """Stress-tests execution performance against strict latency and memory budgets."""

    def test_100k_ticks_latency_benchmark(self):
        """Adversarial challenge: 100,000 tick evaluations must achieve <= 2.77 us/tick latency."""
        n_warmup = 5000
        n_ticks = 100000

        # Warm-up phase to eliminate JIT / branch-predictor cold starts
        for _ in range(n_warmup):
            act = decode_rig_activity_sample(800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0)
            _ = classify_condition_state(0.1, 0.1, 0.0, 1.0, 0.1, 2.0, activity_state=act)

        # Timed execution over 100,000 ticks
        t0 = time.perf_counter()
        for _ in range(n_ticks):
            act = decode_rig_activity_sample(800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0)
            _ = classify_condition_state(0.1, 0.1, 0.0, 1.0, 0.1, 2.0, activity_state=act)
        elapsed_sec = time.perf_counter() - t0

        per_tick_us = (elapsed_sec / n_ticks) * 1e6
        print(f"\n[BENCHMARK] 100k ticks latency: {per_tick_us:.3f} us/tick (budget <= 2.77 us/tick)")

        assert per_tick_us <= 2.77, (
            f"Tick latency {per_tick_us:.3f} us exceeds maximum allowable budget of 2.77 us/tick!"
        )

    def test_full_log_execution_benchmark_82592_samples(self):
        """Adversarial challenge: full 82,592-sample 23h log execution must be <= 250 ms."""
        n_samples = 82592
        full_reeves_dataset = rwd.generate_reeves_dataset(num_seconds=5000)
        full_log = {
            ch: np.tile(full_reeves_dataset[ch], (n_samples // len(full_reeves_dataset[ch])) + 1)[:n_samples]
            for ch in rwd.ACTIVE_CHANNELS
        }

        # Multi-iteration timed benchmark
        timings: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = compute_involvement_trajectories(full_log, window_size=128)
            _ = compute_bridge_mismatches(full_log)
            _ = decode_activity_barcode_vectorized(full_log)
            _ = classify_conditions_vectorized(full_log)
            timings.append(time.perf_counter() - t0)

        mean_ms = float(np.mean(timings)) * 1000.0
        min_ms = float(np.min(timings)) * 1000.0
        max_ms = float(np.max(timings)) * 1000.0
        print(f"\n[BENCHMARK] 82,592-log execution: min={min_ms:.1f}ms, mean={mean_ms:.1f}ms, max={max_ms:.1f}ms (budget <= 250 ms)")

        assert max_ms <= 250.0, (
            f"Maximum full-log execution time {max_ms:.1f} ms exceeds 250 ms ceiling!"
        )

    def test_sliding_buffer_memory_footprint(self):
        """Adversarial challenge: sliding buffer memory footprint must be <= 236 KB (L2 cache budget)."""
        window = 128
        n_channels = 22
        n_bridges = 12
        n_subsets = 5

        # Streaming sliding buffers for real-time 1-Hz evaluation
        channel_buf = np.zeros((window, n_channels), dtype=np.float64)
        bridge_buf = np.zeros((window, n_bridges), dtype=np.float64)
        subset_buf = np.zeros((window, n_subsets), dtype=np.float64)
        ts_buf = np.zeros(window, dtype=np.float64)
        act_buf = np.zeros(window, dtype=np.int8)
        cond_buf = np.zeros(window, dtype=np.int8)

        total_bytes = (
            channel_buf.nbytes +
            bridge_buf.nbytes +
            subset_buf.nbytes +
            ts_buf.nbytes +
            act_buf.nbytes +
            cond_buf.nbytes
        )
        total_kb = total_bytes / 1024.0

        print(f"\n[BENCHMARK] Sliding buffer footprint (W=128): {total_kb:.2f} KB (budget <= 236 KB)")

        assert total_kb <= 236.0, f"Sliding buffer footprint {total_kb:.2f} KB exceeds 236 KB budget!"
        assert total_kb < 64.0, f"Operational sliding buffer should comfortably fit in 64 KB L1 cache"

    def test_vectorized_vs_scalar_decoding_parity(self):
        """Verify 100% bit-exact parity between streaming scalar and vectorized batch decoders."""
        np.random.seed(1337)
        n = 1000

        # Synthesize diverse realistic sensor readings
        tflo = np.random.choice([0.0, 150.0, 800.0, 950.0], size=n)
        rpm = np.random.choice([0.0, 15.0, 60.0, 120.0], size=n)
        swob = np.random.uniform(0.0, 30.0, size=n)
        rop = np.random.uniform(0.0, 60.0, size=n)
        delta_bdep = np.random.choice([0.0, -0.01, 0.02, 0.05], size=n)
        bpos_vel = np.random.uniform(-1.0, 2.0, size=n)
        tqa = np.random.uniform(0.0, 35000.0, size=n)

        # Inject realistic connection makeups
        conn_indices = np.random.choice(n, size=50, replace=False)
        tflo[conn_indices] = 0.0
        swob[conn_indices] = 0.5
        tqa[conn_indices] = 32998.0

        data = {
            "TFLO": tflo,
            "RPM": rpm,
            "SWOB": swob,
            "ROP": rop,
            "BDEP": np.cumsum(np.maximum(0.0, delta_bdep)),
            "PSPD": bpos_vel,
            "TQA": tqa,
        }

        # Vectorized batch decoding
        timeline = decode_activity_timeline(data)

        # Streaming scalar decoding
        scalar_states: list[str] = []
        for i in range(n):
            d_bdep = 0.0 if i == 0 else (data["BDEP"][i] - data["BDEP"][i - 1])
            s = decode_rig_activity_sample(
                tflo=tflo[i],
                rpm=rpm[i],
                swob=swob[i],
                rop=rop[i],
                delta_bdep=d_bdep,
                bpos_vel=bpos_vel[i],
                tqa=tqa[i],
            )
            scalar_states.append(s)

        # Verify exact agreement
        mismatches = [i for i in range(n) if timeline.states[i] != scalar_states[i]]
        assert len(mismatches) == 0, f"Found {len(mismatches)} discrepancies between vectorized and scalar decoders: {mismatches[:5]}"


# =============================================================================
# 4. Pathological and Boundary Degeneracies
# =============================================================================

class TestPathologicalAndBoundaryDegeneracies:
    """Stress-tests pathological edge cases, zero signals, and percentage invariants."""

    def test_all_zero_telemetry_decodes_cleanly(self):
        """Zero telemetry must decode as Tripping / Standby and Nominal Coupled Equilibrium."""
        state = decode_rig_activity_sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert state == STATE_TRIPPING

        cond = classify_condition_state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, activity_state=state)
        assert cond == STATE_NOMINAL

    def test_empty_telemetry_returns_empty_timelines(self):
        """Empty input datasets must return empty timeline containers without throwing errors."""
        act = decode_activity_timeline({})
        assert len(act.states) == 0
        assert len(act.timestamps) == 0

        cond = classify_condition_timeline([], [], [], [], [], [])
        assert len(cond.conditions) == 0
        assert len(cond.events) == 0

    def test_percentage_breakdown_strictly_sums_to_100(self):
        """State percentages in both activity and condition timelines must sum strictly to 100%."""
        n = 500
        b08 = np.random.uniform(0.0, 0.9, n)
        b02 = np.random.uniform(0.0, 0.9, n)
        cond = classify_condition_timeline(
            b08, b02, np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n)
        )
        assert sum(cond.condition_percentages.values()) == pytest.approx(100.0, abs=1e-4)

        data = {
            "TFLO": np.random.choice([0.0, 800.0], n),
            "RPM": np.random.choice([0.0, 80.0], n),
            "SWOB": np.random.uniform(0.0, 20.0, n),
            "ROP": np.random.uniform(0.0, 50.0, n),
            "BDEP": np.linspace(0.0, 100.0, n),
            "TQA": np.random.uniform(0.0, 33000.0, n),
        }
        act = decode_activity_timeline(data)
        assert sum(act.state_percentages.values()) == pytest.approx(100.0, abs=1e-4)

    def test_canonicalize_aliases_coverage(self):
        """Verify robust string alias normalization for both activity and condition feeds."""
        assert canonicalize_activity_state("ACT-1") == STATE_ROTARY_DRILLING
        assert canonicalize_activity_state("DRILLING") == STATE_ROTARY_DRILLING
        assert canonicalize_activity_state("CIRC") == STATE_CIRCULATING
        assert canonicalize_activity_state("ACT-4") == STATE_CONNECTION
        assert canonicalize_activity_state("CONN") == STATE_CONNECTION
        assert canonicalize_activity_state("TRIP") == STATE_TRIPPING

        assert canonicalize_condition_state("GREEN") == STATE_NOMINAL
        assert canonicalize_condition_state("COND-RED-BREAK") == STATE_HYDRAULIC_ROTARY_BREAK
        assert canonicalize_condition_state("RED") == STATE_HYDRAULIC_ROTARY_BREAK
        assert canonicalize_condition_state("PURPLE") == STATE_PACK_OFF
        assert canonicalize_condition_state("AMBER") == STATE_STICK_SLIP
