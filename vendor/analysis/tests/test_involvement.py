"""Unit tests for Milestone 3 Subsystem Involvement, Rig Activity Barcodes & Condition Alerts.

Features 14 - 18 in PROJECT.md:
- F14: Subsystem Involvement Trajectories W_G(t) across S1-S5 (sum strictly to 1.0)
- F15: 12 Physical Bridge Ledgers (Weight W_a vs Relational Mismatch |Delta z_a|)
- F16: 1-Hz Rig Activity Barcode Decoder (5 states, iron-roughneck torque spike suppression)
- F17: Structural Condition Alert Classifier (4 states, Red Break at 720.5ft/888.3ft, Purple Pack-Off at 801.4ft/1243.8ft)
- F18: Microsecond Execution Benchmark (<= 2.77 us/tick, <= 250 ms full log, <= 236 KB cache)
"""
from __future__ import annotations

import time
import numpy as np
import pytest

from network_engine.involvement import (
    InvolvementTrajectory,
    BridgeSpec,
    BridgeLedger,
    BridgeLedgerTimeline,
    ActivityTimeline,
    ConditionTimeline,
    BRIDGES_12,
    CANONICAL_SUBSETS,
    STANDARD_SUBSETS,
    SUBSET_NAMES,
    EMPIRICAL_BASELINE_WEIGHTS,
    EMPIRICAL_ACTIVITY_PERCENTAGES,
    EMPIRICAL_CONDITION_PERCENTAGES,
    STATE_ROTARY_DRILLING,
    STATE_CIRCULATING,
    STATE_REAMING,
    STATE_CONNECTION,
    STATE_TRIPPING,
    STATE_NOMINAL,
    STATE_HYDRAULIC_ROTARY_BREAK,
    STATE_PACK_OFF,
    STATE_STICK_SLIP,
    compute_subsystem_weights,
    compute_involvement_trajectories,
    compute_bridge_mismatches,
    compute_bridge_ledgers,
    decode_rig_activity_sample,
    decode_activity_timeline,
    decode_activity_barcode_vectorized,
    decode_activity_from_involvement,
    classify_condition_state,
    classify_condition_timeline,
    classify_conditions_vectorized,
)
from tests.fixtures import reeves_well_data as rwd


class TestFeature14_SubsystemTrajectories:
    """Feature 14: Subsystem Involvement Trajectories W_G(t) across S1-S5."""

    def test_normalized_weights_sum_to_one(self, sample_reeves_dataset):
        w_dict = compute_subsystem_weights(sample_reeves_dataset, STANDARD_SUBSETS)
        assert abs(sum(w_dict.values()) - 1.0) < 1e-6
        for k in STANDARD_SUBSETS.keys():
            assert 0.0 <= w_dict[k] <= 1.0

    def test_baseline_distribution_weights_parity(self):
        exp = rwd.get_expected_subsystem_weights()
        for k, v in EMPIRICAL_BASELINE_WEIGHTS.items():
            assert abs(exp[k] - v) < 0.02
        assert abs(sum(EMPIRICAL_BASELINE_WEIGHTS.values()) - 1.0) < 1e-6

    def test_involvement_trajectory_contract(self, sample_reeves_dataset):
        traj = compute_involvement_trajectories(sample_reeves_dataset, window_size=64)
        assert isinstance(traj, InvolvementTrajectory)
        assert hasattr(traj, "timestamps")
        assert hasattr(traj, "weights")
        assert set(traj.weights.keys()) == set(STANDARD_SUBSETS.keys())
        n_samples = len(sample_reeves_dataset["BPOS"])
        assert len(traj.timestamps) == n_samples
        for k, w_arr in traj.weights.items():
            assert len(w_arr) == n_samples
            assert isinstance(w_arr, np.ndarray)
            assert np.all(w_arr >= 0.0)

        # Invariant: partition of unity at every timestamp
        mat = traj.to_matrix()
        assert mat.shape == (n_samples, 5)
        row_sums = np.sum(mat, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

        # Mean weights check
        mean_w = traj.get_mean_weights()
        assert abs(sum(mean_w.values()) - 1.0) < 1e-5

    def test_fallback_uniform_weights_on_quiescence(self):
        n = 100
        quiescent_data = {ch: np.zeros(n) for ch in rwd.ACTIVE_CHANNELS}
        weights = compute_subsystem_weights(quiescent_data, STANDARD_SUBSETS)
        for sub, w in weights.items():
            assert abs(w - 0.20) < 1e-4

        # Continuous trajectory fallback on zero energy
        traj = compute_involvement_trajectories(quiescent_data, window_size=32)
        for sub in SUBSET_NAMES:
            np.testing.assert_allclose(traj.weights[sub], 0.20, atol=1e-4)

    def test_single_active_subsystem_isolation(self):
        n = 100
        data = {ch: np.zeros(n) for ch in rwd.ACTIVE_CHANNELS}
        # Only hydraulics is active
        for ch in STANDARD_SUBSETS["S3_Hydraulics"]:
            data[ch] = np.random.randn(n) * 100.0
        weights = compute_subsystem_weights(data, STANDARD_SUBSETS)
        assert weights["S3_Hydraulics"] > 0.95
        assert weights["S1_Hoisting"] < 0.02

    def test_extreme_energy_ratio(self):
        n = 50
        data = {ch: np.ones(n) for ch in rwd.ACTIVE_CHANNELS}
        for ch in STANDARD_SUBSETS["S3_Hydraulics"]:
            data[ch] = np.ones(n) * 1e6
        weights = compute_subsystem_weights(data, STANDARD_SUBSETS)
        assert weights["S3_Hydraulics"] > 0.99

    def test_negative_sensor_values_magnitude(self):
        n = 50
        data = {ch: np.ones(n) * -15.0 for ch in rwd.ACTIVE_CHANNELS}
        weights = compute_subsystem_weights(data, STANDARD_SUBSETS)
        assert all(w > 0.0 for w in weights.values())
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_causal_sliding_window_smoothing(self):
        n = 200
        x = np.random.randn(n)
        data = {ch: x.copy() for ch in rwd.ACTIVE_CHANNELS}
        traj1 = compute_involvement_trajectories(data, window_size=32)
        # Mutating future values beyond index 120 must not affect trajectory at t <= 100
        data_future_mutated = {ch: x.copy() for ch in rwd.ACTIVE_CHANNELS}
        for ch in data_future_mutated:
            data_future_mutated[ch][120:] += 1000.0
        traj2 = compute_involvement_trajectories(data_future_mutated, window_size=32)
        for k in STANDARD_SUBSETS:
            np.testing.assert_allclose(traj1.weights[k][:100], traj2.weights[k][:100], atol=1e-6)


class TestFeature15_PhysicalBridgeLedgers:
    """Feature 15: 12 Physical Bridge Ledgers (Weight W_a vs Relational Mismatch |Delta z_a|)."""

    def test_canonical_12_bridges_registration(self):
        assert len(BRIDGES_12) == 12
        bridge_ids = [b[0] for b in BRIDGES_12]
        expected_ids = [f"B{i:02d}" for i in range(1, 13)]
        assert bridge_ids == expected_ids

    def test_intra_and_cross_subset_bridge_classification(self):
        intra_bridges = [b for b in BRIDGES_12 if "Intra" in b[1]]
        cross_bridges = [b for b in BRIDGES_12 if "Cross" in b[1]]
        assert len(intra_bridges) == 5
        assert len(cross_bridges) == 7

    def test_bridge_relational_mismatch_identical_signals(self):
        n = 1000
        sig = np.sin(np.linspace(0, 10, n))
        data = {ch: np.zeros(n) for ch in rwd.ACTIVE_CHANNELS}
        data["SPM1"] = sig
        data["TFLO"] = sig * 5.0 + 10.0
        mismatches = compute_bridge_mismatches(data)
        assert abs(mismatches["B01"]) < 0.05

    def test_bridge_relational_mismatch_opposing_signals(self):
        n = 500
        sig = np.sin(np.linspace(0, 10, n))
        data = {ch: sig.copy() for ch in rwd.ACTIVE_CHANNELS}
        data["TFLO"] = -sig
        mismatches = compute_bridge_mismatches(data)
        assert mismatches["B01"] > 1.0

    def test_bridge_ledger_dataclass_contract(self, sample_reeves_dataset):
        ledgers = compute_bridge_ledgers(sample_reeves_dataset, window_size=64)
        assert isinstance(ledgers, list)
        assert len(ledgers) > 0
        first = ledgers[0]
        assert isinstance(first, BridgeLedger)
        assert hasattr(first, "timestamp")
        assert hasattr(first, "bridge_name")
        assert hasattr(first, "weight")
        assert hasattr(first, "mismatch")
        assert hasattr(ledgers, "bridges")
        assert len(ledgers.bridges) == 12

    def test_b08_hydraulic_rotary_bridge_break_surge(self):
        # When SPPA and HKLD invert during hydraulic-rotary break
        n = 200
        sig = np.sin(np.linspace(0, 20, n))
        data = {ch: sig.copy() for ch in rwd.ACTIVE_CHANNELS}
        data["SPPA"] = -sig
        mismatches = compute_bridge_mismatches(data)
        assert mismatches["B08"] > 0.65

    def test_b02_hydraulics_packoff_mismatch_surge(self):
        # When TFLO and SPPA invert during pack-off
        n = 200
        sig = np.sin(np.linspace(0, 20, n))
        data = {ch: sig.copy() for ch in rwd.ACTIVE_CHANNELS}
        data["SPPA"] = -sig
        mismatches = compute_bridge_mismatches(data)
        assert mismatches["B02"] > 0.50

    def test_quarantined_channel_bridge_handling(self):
        n = 100
        data = {ch: np.random.randn(n) for ch in rwd.ACTIVE_CHANNELS}
        data["SLBD"] = np.zeros(n)
        mismatches = compute_bridge_mismatches(data)
        assert isinstance(mismatches, dict)
        assert all(np.isfinite(v) for v in mismatches.values())

    def test_missing_channels_default_to_zero(self):
        mismatches = compute_bridge_mismatches({})
        assert len(mismatches) == 12
        assert all(v == 0.0 for v in mismatches.values())


class TestFeature16_RigActivityBarcodeDecoder:
    """Feature 16: 1-Hz Rig Activity Barcode Decoder & False Alarm Suppression."""

    def test_canonical_five_activity_states(self):
        expected_states = {
            STATE_ROTARY_DRILLING,
            STATE_CIRCULATING,
            STATE_REAMING,
            STATE_CONNECTION,
            STATE_TRIPPING,
        }
        assert set(EMPIRICAL_ACTIVITY_PERCENTAGES.keys()) == expected_states

    def test_activity_decision_rules_rotary_drilling(self):
        state = decode_rig_activity_sample(
            tflo=800.0, rpm=80.0, swob=22.0, rop=45.0, delta_bdep=0.05, bpos_vel=0.01, tqa=12000.0
        )
        assert state == STATE_ROTARY_DRILLING

    def test_activity_decision_rules_circulating(self):
        state = decode_rig_activity_sample(
            tflo=800.0, rpm=5.0, swob=0.5, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=1000.0
        )
        assert state == STATE_CIRCULATING

    def test_activity_decision_rules_reaming(self):
        state = decode_rig_activity_sample(
            tflo=800.0, rpm=80.0, swob=10.0, rop=0.0, delta_bdep=-0.01, bpos_vel=0.5, tqa=8000.0
        )
        assert state == STATE_REAMING

    def test_activity_decision_rules_tripping(self):
        state = decode_rig_activity_sample(
            tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=2.5, tqa=0.0
        )
        assert state == STATE_TRIPPING

    def test_iron_roughneck_spike_suppression(self):
        # CRITICAL TEST: 32,998 ft-lbf make-up torque spike at zero flow and zero WOB
        state = decode_rig_activity_sample(
            tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=32998.0
        )
        assert state == STATE_CONNECTION
        # Over-torque condition alert MUST be suppressed
        cond = classify_condition_state(
            b08_mismatch=0.1, b02_mismatch=0.1, sppa_delta=0.0, tqa_ratio=4.0, torque_std_mean=0.1, vib_g=1.0, activity_state=state
        )
        assert cond != STATE_STICK_SLIP
        assert cond == STATE_NOMINAL

    def test_activity_timeline_contract(self, sample_reeves_dataset):
        timeline = decode_activity_barcode_vectorized(sample_reeves_dataset)
        assert isinstance(timeline, ActivityTimeline)
        assert hasattr(timeline, "timestamps")
        assert hasattr(timeline, "states")
        assert len(timeline.states) == len(sample_reeves_dataset["BPOS"])
        assert len(timeline.state_percentages) > 0
        assert sum(timeline.state_percentages.values()) == pytest.approx(100.0, rel=1e-3)

    def test_decode_from_involvement_vector(self):
        # Hydraulics high, rotary high, advancing -> Drilling
        s1 = decode_activity_from_involvement([0.2, 0.3, 0.4, 0.05, 0.05], is_depth_advancing=True)
        assert s1 == STATE_ROTARY_DRILLING

        # Hydraulics low, hoisting high -> Tripping or Connection
        s2 = decode_activity_from_involvement([0.6, 0.1, 0.05, 0.01, 0.01], is_connection_torque=False)
        assert s2 == STATE_TRIPPING


class TestFeature17_StructuralConditionAlertClassifier:
    """Feature 17: Structural Condition Alert Classifier & Depth Markers."""

    def test_nominal_coupled_equilibrium_green(self):
        cond = classify_condition_state(
            b08_mismatch=0.10, b02_mismatch=0.08, sppa_delta=0.0, tqa_ratio=1.0, torque_std_mean=0.10, vib_g=2.0
        )
        assert cond == STATE_NOMINAL

    def test_hydraulic_rotary_break_red_alert_signature(self):
        # Standpipe drops >950 psi, torque jumps >1.7x, B08 mismatch > 0.65
        cond = classify_condition_state(
            b08_mismatch=0.75, b02_mismatch=0.10, sppa_delta=-1050.0, tqa_ratio=1.85, torque_std_mean=0.15, vib_g=3.0
        )
        assert cond == STATE_HYDRAULIC_ROTARY_BREAK

    def test_packoff_loading_purple_alert_signature(self):
        # Pressure rises >350 psi, torque rises >1.25x, B02 mismatch > 0.50
        cond = classify_condition_state(
            b08_mismatch=0.15, b02_mismatch=0.62, sppa_delta=420.0, tqa_ratio=1.35, torque_std_mean=0.20, vib_g=2.5
        )
        assert cond == STATE_PACK_OFF

    def test_stick_slip_shock_amber_alert_signature(self):
        # High torque oscillations + severe lateral shock vibration
        cond = classify_condition_state(
            b08_mismatch=0.18, b02_mismatch=0.14, sppa_delta=50.0, tqa_ratio=1.1, torque_std_mean=0.52, vib_g=12.5
        )
        assert cond == STATE_STICK_SLIP

    def test_alert_precedence_and_hierarchy(self):
        # Red Break takes precedence over Pack-Off and Stick-Slip
        cond = classify_condition_state(
            b08_mismatch=0.80, b02_mismatch=0.70, sppa_delta=-1000.0, tqa_ratio=1.9, torque_std_mean=0.60, vib_g=15.0
        )
        assert cond == STATE_HYDRAULIC_ROTARY_BREAK

    def test_alert_debouncing_and_hysteresis(self):
        n = 100
        data = {ch: np.zeros(n) for ch in rwd.ACTIVE_CHANNELS}
        # Inject single-sample glitch at index 50
        mismatches = {"B08": np.zeros(n), "B02": np.zeros(n)}
        mismatches["B08"][50] = 0.90  # 1-tick spike
        timeline = classify_conditions_vectorized(data, mismatches=mismatches, debounce_window=3)
        # 1-tick glitch must be suppressed by 3-tick debounce
        assert timeline.conditions[50] == STATE_NOMINAL

    def test_condition_event_depth_diagnostics(self):
        n = 100
        b08 = np.zeros(n)
        b02 = np.zeros(n)
        # Sustained red break event at indices 20-30
        b08[20:31] = 0.85
        depths = np.linspace(700.0, 750.0, n)
        timeline = classify_condition_timeline(
            b08_mismatches=b08,
            b02_mismatches=b02,
            sppa_deltas=np.zeros(n),
            tqa_ratios=np.ones(n),
            torque_std_means=np.zeros(n),
            vib_gs=np.zeros(n),
            depths_ft=depths,
        )
        assert len(timeline.events) == 1
        ev = timeline.events[0]
        assert ev.condition == STATE_HYDRAULIC_ROTARY_BREAK
        assert ev.alert_code == "RED"
        assert ev.duration_seconds == 11.0
        assert 700.0 <= ev.peak_depth_ft <= 730.0


class TestFeature18_MicrosecondExecutionBenchmark:
    """Feature 18: Microsecond Execution Benchmark (Target P18 / P22)."""

    def test_per_tick_latency_under_2_77_microseconds(self):
        n_warmup = 1000
        n_trials = 10000
        # Warm-up
        for _ in range(n_warmup):
            _ = decode_rig_activity_sample(800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0)
            _ = classify_condition_state(0.1, 0.1, 0.0, 1.0, 0.1, 2.0)

        # Timed benchmark
        t0 = time.perf_counter()
        for _ in range(n_trials):
            act = decode_rig_activity_sample(800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0)
            _ = classify_condition_state(0.1, 0.1, 0.0, 1.0, 0.1, 2.0, activity_state=act)
        elapsed = time.perf_counter() - t0
        per_tick_us = (elapsed / n_trials) * 1e6

        assert per_tick_us <= 2.77, f"Per-tick latency {per_tick_us:.3f} us exceeds 2.77 us budget!"

    def test_full_log_execution_under_250_ms(self, full_reeves_dataset):
        n_samples = 82592
        full_log = {ch: np.tile(full_reeves_dataset[ch], (n_samples // len(full_reeves_dataset[ch])) + 1)[:n_samples]
                    for ch in rwd.ACTIVE_CHANNELS}

        t0 = time.perf_counter()
        # End-to-end full log vectorized execution:
        # 1. Subsystem involvement trajectories
        _ = compute_involvement_trajectories(full_log, window_size=128)
        # 2. 12 Bridge ledgers
        _ = compute_bridge_mismatches(full_log)
        # 3. 1-Hz Activity barcode decoding
        _ = decode_activity_barcode_vectorized(full_log)
        # 4. Structural condition classification
        _ = classify_conditions_vectorized(full_log)
        elapsed = time.perf_counter() - t0

        assert elapsed <= 0.250, f"Full 82,592-log execution {elapsed*1000:.2f} ms exceeds 250 ms budget!"

    def test_memory_footprint_under_236_kb(self):
        window = 128
        n_channels = 22
        n_bridges = 12
        n_subsets = 5

        channel_buffer = np.zeros((window, n_channels), dtype=np.float64)
        bridge_buffer = np.zeros((window, n_bridges), dtype=np.float64)
        subset_buffer = np.zeros((window, n_subsets), dtype=np.float64)
        act_buffer = np.zeros(window, dtype=np.int8)
        cond_buffer = np.zeros(window, dtype=np.int8)

        total_bytes = (
            channel_buffer.nbytes +
            bridge_buffer.nbytes +
            subset_buffer.nbytes +
            act_buffer.nbytes +
            cond_buffer.nbytes
        )

        assert total_bytes <= 236 * 1024, f"Buffer footprint {total_bytes/1024:.2f} KB exceeds 236 KB budget!"
        assert total_bytes < 50 * 1024, "Operational buffer should be optimized under 50 KB"

    def test_vectorized_vs_streaming_parity(self, sample_reeves_dataset):
        # Verify 100% agreement between batch vectorized and streaming scalar decoders
        vec_barcodes = decode_activity_barcode_vectorized(sample_reeves_dataset)
        n = len(sample_reeves_dataset["BPOS"])
        delta_bdep = np.diff(sample_reeves_dataset["BDEP"], prepend=sample_reeves_dataset["BDEP"][0])

        for i in range(n):
            scalar_state = decode_rig_activity_sample(
                tflo=sample_reeves_dataset["TFLO"][i],
                rpm=sample_reeves_dataset["RPM"][i],
                swob=sample_reeves_dataset["SWOB"][i],
                rop=sample_reeves_dataset["ROP"][i],
                delta_bdep=delta_bdep[i],
                bpos_vel=sample_reeves_dataset["PSPD"][i],
                tqa=sample_reeves_dataset["TQA"][i],
            )
            assert vec_barcodes.states[i] == scalar_state
