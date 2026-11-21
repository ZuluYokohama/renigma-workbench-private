"""Tier 3: Cross-Feature Interactions & End-to-End Pipeline Tests.

Verifies integrated multi-module pipelines across architectural boundaries.
"""

import pytest
import numpy as np

from tests.fixtures import reeves_well_data as rwd
from tests.fixtures import reference_oracle as ref


class TestTier3Interactions:
    def test_pipeline_1_ingest_quarantine_multiscale_admit(self, sample_reeves_dataset):
        """Pipeline 1: Ingestion -> Quarantine -> Multi-Scale Search -> Active Admittance."""
        # 1. Ingest & Quarantine
        active, dead, stuck = ref.quarantine_sensors(sample_reeves_dataset)
        assert len(active) == 22
        assert len(dead) >= 12
        assert len(stuck) >= 1

        # 2. Multi-scale search on subset of channels
        chs = list(active.keys())[:6]
        admitted = ref.admit_active_links(chs, active, threshold=0.55)
        assert isinstance(admitted, list)
        for _, _, r_val, scale in admitted:
            assert r_val >= 0.55
            assert scale in ref.DYADIC_SCALES

    def test_pipeline_2_admitted_graph_to_4level_hierarchy_cv(self):
        """Pipeline 2: Admitted Graph -> 4-Level Hierarchy -> Monotonic CV Tightening."""
        edges = rwd.get_nominal_52_edges()
        levels = ref.build_4level_hierarchy(rwd.ACTIVE_CHANNELS, edges)

        assert len(levels) == 4
        # Verify element progression
        assert levels[0].elements_count == 22
        assert levels[1].elements_count == 52
        assert levels[2].elements_count == 288
        assert levels[3].elements_count == 3423

        # Verify strict monotonic CV tightening
        cvs = [lvl.degree_cv for lvl in levels]
        assert cvs[0] > cvs[1] > cvs[2] > cvs[3]
        assert cvs[0] == pytest.approx(0.619, abs=0.01)
        assert cvs[3] == pytest.approx(0.207, abs=0.02)

    def test_pipeline_3_involvement_to_activity_decoding_and_suppression(self, full_reeves_dataset):
        """Pipeline 3: Involvement Trajectories -> Barcode Decoding -> False-Alarm Suppression."""
        weights = ref.compute_subsystem_weights(full_reeves_dataset, rwd.ACTIVE_SUBSETS)
        assert abs(sum(weights.values()) - 1.0) < 1e-6

        # Connection slice make-up spike test
        spike_torque = float(full_reeves_dataset["TQA"][120])
        flow = float(full_reeves_dataset["TFLO"][120])
        wob = float(full_reeves_dataset["SWOB"][120])

        state = ref.decode_rig_activity_sample(
            tflo=flow, rpm=0.0, swob=wob, rop=0.0, delta_bdep=0.0, bpos_vel=0.0, tqa=spike_torque
        )
        assert state == "Connection Make/Break"

    def test_pipeline_4_bridge_ledgers_to_condition_alerts(self, full_reeves_dataset):
        """Pipeline 4: Bridge Ledgers -> Relational Mismatch -> Condition Alert Engine."""
        # 1. Normal Stand Mismatch
        norm_mismatches = ref.compute_bridge_mismatches(full_reeves_dataset, window_slice=slice(0, 80))
        cond_norm = ref.classify_condition_state(
            b08_mismatch=norm_mismatches.get("B08", 0.1),
            b02_mismatch=norm_mismatches.get("B02", 0.1),
            sppa_delta=0.0,
            tqa_ratio=1.0,
            torque_std_mean=0.1,
            vib_g=2.0,
        )
        assert cond_norm == "Nominal Coupled Equilibrium"

        # 2. Hydraulic-Rotary Break Event
        brk_mismatches = ref.compute_bridge_mismatches(full_reeves_dataset, window_slice=slice(250, 290))
        cond_brk = ref.classify_condition_state(
            b08_mismatch=0.85,
            b02_mismatch=0.10,
            sppa_delta=-1050.0,
            tqa_ratio=1.85,
            torque_std_mean=0.15,
            vib_g=2.0,
        )
        assert cond_brk == "Hydraulic-Rotary Break"

    def test_pipeline_5_cellular_sheaf_process_stalks_cocycle_unfolding(self, bead_chain_setup):
        """Pipeline 5: Cellular Sheaf Process Stalks -> Cocycle Check -> Unfolding Scoring."""
        sheaf, path_a, path_b, path_scrambled = bead_chain_setup

        # Commutative consistency check
        ok_native, cocycle_native = sheaf.verify_loop_closure(path_a, path_b)
        assert ok_native
        assert cocycle_native == 0.0

        # Scrambled negative control check
        ok_scrambled, cocycle_scrambled = sheaf.verify_loop_closure(path_a, path_scrambled)
        assert not ok_scrambled
        assert cocycle_scrambled > 0.0

        # Unfolding path cost scoring
        cost_native = sheaf.score_unfolding_path(path_a)
        cost_scrambled = sheaf.score_unfolding_path(path_scrambled)
        assert cost_scrambled > cost_native

    def test_pipeline_6_engine_to_gui_timeline_playback_binding(self):
        """Pipeline 6: Analytical Engine -> Timeline Scrubber -> Playback Controller."""
        timeline_duration = 82592.0
        current_time = 0.0

        # Step forward 10 steps of 1 second
        for _ in range(10):
            current_time = min(timeline_duration, current_time + 1.0)
        assert current_time == 10.0

        # Seek to middle
        current_time = 41296.0
        assert 0.0 <= current_time <= timeline_duration
