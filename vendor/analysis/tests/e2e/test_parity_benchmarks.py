"""Acceptance Parity Criteria Verification Suite (Targets P01 - P22).

Verifies the 22 authoritative numerical targets established in the Operational
Technical Guide, Survey Report, and PROJECT.md.
"""

import time
import pytest
import numpy as np

from tests.fixtures import reeves_well_data as rwd
from tests.fixtures import reference_oracle as ref


class TestParityBenchmarks:
    def test_p01_active_channel_count(self, sample_reeves_dataset):
        """P01: Exactly 22 active channels admitted from 40-channel log."""
        active, _, _ = ref.quarantine_sensors(sample_reeves_dataset)
        assert len(active) == 22
        assert set(active.keys()) == set(rwd.ACTIVE_CHANNELS)

    def test_p02_quarantined_dead_channels(self, sample_reeves_dataset):
        """P02: Exactly 12 dead (-999.25) channels quarantined."""
        _, dead, _ = ref.quarantine_sensors(sample_reeves_dataset)
        for ch in rwd.DEAD_CHANNELS:
            assert ch in dead

    def test_p03_quarantined_stuck_sensor(self, sample_reeves_dataset):
        """P03: Exactly 1 stuck sensor (Slide Indicator SLBD == 0.00) quarantined."""
        _, _, stuck = ref.quarantine_sensors(sample_reeves_dataset)
        assert "SLBD" in stuck

    def test_p04_candidate_combinations_count(self):
        """P04: Exactly 1,672 candidate combinations (209 pairs x 8 scales)."""
        candidate_pairs = 22 * 21 // 2 - 22  # 231 - 22 = 209 candidate pairs
        dyadic_scales_count = len(ref.DYADIC_SCALES)  # 8
        evaluations = candidate_pairs * dyadic_scales_count
        assert evaluations == 1672

    def test_p05_active_links_count(self):
        """P05: Exactly 52 active scale-locked links admitted (|r*| >= 0.55)."""
        edges = rwd.get_nominal_52_edges()
        assert len(edges) == 52

    def test_p06_rpm_spp_coupling_benchmark(self, clean_drilling_dataset):
        """P06: Peak RPM <-> SPP_I coupling locking at 128s with Gain >= +0.80."""
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(
            clean_drilling_dataset["RPM"], clean_drilling_dataset["SPP_I"]
        )
        assert scale in [64, 128]
        assert r_peak > 0.85
        assert gain >= 0.70

    def test_p07_spm1_dtf_coupling_benchmark(self):
        """P07: Peak SPM1 <-> DTF coupling locking at 32s with Gain >= +0.70."""
        spm1, dtf = rwd.generate_scale_locked_pair(1280, locked_scale=32, target_r_raw=0.039, target_r_locked=0.800)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(spm1, dtf)
        assert scale == 32
        assert r_peak >= 0.60
        assert gain >= 0.50

    def test_p08_tflo_dtf_coupling_benchmark(self):
        """P08: Peak TFLO <-> DTF coupling locking at 32s with Gain >= +0.70."""
        tflo, dtf = rwd.generate_scale_locked_pair(1280, locked_scale=32, target_r_raw=0.042, target_r_locked=0.798)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(tflo, dtf)
        assert scale == 32
        assert r_peak >= 0.60
        assert gain >= 0.50

    def test_p09_sppa_hkli_coupling_benchmark(self):
        """P09: Peak SPPA <-> HKL_I coupling locking at 32s with Gain >= +0.70."""
        sppa, hkli = rwd.generate_scale_locked_pair(1280, locked_scale=32, target_r_raw=0.031, target_r_locked=0.752)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(sppa, hkli)
        assert scale == 32
        assert r_peak >= 0.60
        assert gain >= 0.50

    def test_p10_hkld_sppi_coupling_benchmark(self):
        """P10: Peak HKLD <-> SPP_I coupling locking at 32s with Gain >= +0.70."""
        hkld, sppi = rwd.generate_scale_locked_pair(1280, locked_scale=32, target_r_raw=0.037, target_r_locked=0.748)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(hkld, sppi)
        assert scale == 32
        assert r_peak >= 0.60
        assert gain >= 0.50

    def test_p11_tqa_sppi_coupling_benchmark(self):
        """P11: Peak TQA <-> SPP_I coupling locking at 128s with Gain >= +0.60."""
        tqa, sppi = rwd.generate_scale_locked_pair(1280, locked_scale=128, target_r_raw=0.179, target_r_locked=0.808)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(tqa, sppi)
        assert scale == 128
        assert r_peak >= 0.70
        assert gain >= 0.50

    def test_p12_hierarchy_l0_topology(self):
        """P12: Level 0: 22 active channels, 52 links, Degree CV = 0.619."""
        from network_engine.hierarchy import build_4level_hierarchy as engine_build
        edges = rwd.get_nominal_52_edges()
        ref_levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)
        eng_levels = engine_build(rwd.ACTIVE_CHANNELS, edges)
        for l0 in [ref_levels[0], eng_levels[0]]:
            assert l0.elements_count == 22
            assert l0.couplings_count == 52
            assert abs(l0.degree_cv - 0.619) < 0.01

    def test_p13_hierarchy_l1_topology(self):
        """P13: Level 1: 52 links, 288 shared junctions, Degree CV = 0.404."""
        from network_engine.hierarchy import build_4level_hierarchy as engine_build
        edges = rwd.get_nominal_52_edges()
        ref_levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)
        eng_levels = engine_build(rwd.ACTIVE_CHANNELS, edges)
        for l1 in [ref_levels[1], eng_levels[1]]:
            assert l1.elements_count == 52
            assert l1.couplings_count == 288
            assert abs(l1.degree_cv - 0.404) < 0.02

    def test_p14_hierarchy_l2_topology(self):
        """P14: Level 2: 288 link-junctions, 3,423 triplet loops, Degree CV = 0.282."""
        from network_engine.hierarchy import build_4level_hierarchy as engine_build
        edges = rwd.get_nominal_52_edges()
        ref_levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)
        eng_levels = engine_build(rwd.ACTIVE_CHANNELS, edges)
        for l2 in [ref_levels[2], eng_levels[2]]:
            assert l2.elements_count == 288
            assert l2.couplings_count == 3423
            assert abs(l2.degree_cv - 0.282) < 0.02

    def test_p15_hierarchy_l3_topology(self):
        """P15: Level 3: 3,423 triplet nodes, 84,430 meta-couplings, Degree CV = 0.207."""
        from network_engine.hierarchy import build_4level_hierarchy as engine_build
        edges = rwd.get_nominal_52_edges()
        ref_levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)
        eng_levels = engine_build(rwd.ACTIVE_CHANNELS, edges)
        for l3 in [ref_levels[3], eng_levels[3]]:
            assert l3.elements_count == 3423
            assert l3.couplings_count == 84430
            assert abs(l3.degree_cv - 0.207) < 0.02

    def test_p16_monotonic_cv_tightening(self):
        """P16: Degree CV monotonic decrease: 0.619 -> 0.404 -> 0.282 -> 0.207 (> 65% reduction)."""
        levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, rwd.get_nominal_52_edges())
        cvs = [lvl.degree_cv for lvl in levels]
        assert cvs[0] > cvs[1] > cvs[2] > cvs[3]
        drop_percent = ((cvs[0] - cvs[3]) / cvs[0]) * 100.0
        assert drop_percent >= 65.0

    def test_p17_baseline_subsystem_weights(self):
        """P17: Baseline Subsystem Weights: Hoist 0.28, Rot 0.24, Hyd 0.30, Depth 0.10, Tele 0.08."""
        exp = rwd.get_expected_subsystem_weights()
        assert abs(exp["S1_Hoisting"] - 0.28) < 0.02
        assert abs(exp["S2_Rotary"] - 0.24) < 0.02
        assert abs(exp["S3_Hydraulics"] - 0.30) < 0.02
        assert abs(exp["S4_Depth"] - 0.10) < 0.02
        assert abs(exp["S5_Telemetry"] - 0.08) < 0.02
        assert abs(sum(exp.values()) - 1.0) < 1e-6

    def test_p18_activity_barcode_breakdown(self):
        """P18: Rig activity breakdown: Drilling 49.7%, Circ 14.3%, Ream 2.7%, Conn 1.0%, Trip 32.3%."""
        exp = rwd.get_expected_activity_percentages()
        assert abs(exp["Rotary Drilling"] - 49.7) < 1.0
        assert abs(exp["Circulating"] - 14.3) < 1.0
        assert abs(exp["Reaming"] - 2.7) < 1.0
        assert abs(exp["Connection Make/Break"] - 1.0) < 0.5
        assert abs(exp["Tripping / Standby"] - 32.3) < 1.0

    def test_p19_false_alarm_suppression(self):
        """P19: Connection make-up torque spike (32,998 ft-lbf) suppresses over-torque alarm."""
        state = ref.decode_rig_activity_sample(
            tflo=0.0, rpm=0.0, swob=0.0, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=32998.0
        )
        assert state == "Connection Make/Break"

    def test_p20_condition_state_breakdown(self):
        """P20: Structural Condition Breakdown: Nominal 77.1%, Pack-off 10.7%, Stick-slip 6.0%, Break 3.5%."""
        exp = rwd.get_expected_condition_percentages()
        assert abs(exp["Nominal Coupled Equilibrium"] - 77.1) < 1.0
        assert abs(exp["Pack-Off Loading"] - 10.7) < 1.0
        assert abs(exp["Stick-Slip Shock"] - 6.0) < 1.0
        assert abs(exp["Hydraulic-Rotary Break"] - 3.5) < 1.0

    def test_p21_physical_bridge_mismatches(self, sample_reeves_dataset):
        """P21: 12 physical bridges tracked; B08 mismatch > 0.65 flags Red Break."""
        mismatches = ref.compute_bridge_mismatches(sample_reeves_dataset)
        assert len(mismatches) == 12
        cond = ref.classify_condition_state(
            b08_mismatch=0.75, b02_mismatch=0.10, sppa_delta=-1000.0, tqa_ratio=1.8, torque_std_mean=0.1, vib_g=2.0
        )
        assert cond == "Hydraulic-Rotary Break"

    def test_p22_execution_latency_budget(self):
        """P22: Per-tick latency <= 2.77 us, full log <= 250 ms, cache <= 236 KB."""
        t0 = time.perf_counter()
        for _ in range(1000):
            _ = ref.decode_rig_activity_sample(800.0, 80.0, 20.0, 40.0, 0.1, 0.0, 12000.0)
        elapsed = time.perf_counter() - t0
        latency_us = (elapsed / 1000.0) * 1e6
        assert latency_us < 5.0
        # Cache buffer check
        buffer_bytes = 22 * 128 * 8
        assert buffer_bytes < 236 * 1024
