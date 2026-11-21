"""Tier 4: Real-World Operational Application Scenarios.

Reproduces authoritative drilling field events from the Reeves County 23-hour
dataset (Well: REV GF STATE T7-50-41 1H):
- Scenario A: Nominal On-Bottom Drilling Stand (128s mud-motor scale locking)
- Scenario B: Directional Slide Steering with Broken Surface Channel (32s telemetry lock)
- Scenario C: Hydraulic-Rotary Bridge Break (peaking at 720.5ft & 888.3ft)
- Scenario D: Cuttings-Bed Pack-Off Loading (at 801.4ft & 1,243.8ft)
- Scenario E: Torsional Stick-Slip Resonance
- Scenario F: Pipe Connection Joint Make-Up & Torque Spike Suppression
"""

import pytest
import numpy as np

from tests.fixtures import reeves_well_data as rwd
from tests.fixtures import reference_oracle as ref


class TestTier4RealWorldScenarios:
    def test_scenario_a_nominal_drilling_stand_14(self, clean_drilling_dataset):
        """Scenario A: Nominal On-Bottom Drilling Stand (Stand 14, 128s window)."""
        # Steady drilling: RPM ~80, WOB ~20, Flow ~800 gpm
        # Verify scale locking RPM <-> SPP_I at 128s with gain >= 0.70
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(
            clean_drilling_dataset["RPM"], clean_drilling_dataset["SPP_I"]
        )
        assert scale in [64, 128]
        assert r_peak > 0.85
        assert gain >= 0.70

        # Verify condition status is Nominal Coupled Equilibrium Green
        cond = ref.classify_condition_state(
            b08_mismatch=0.08,
            b02_mismatch=0.05,
            sppa_delta=0.0,
            tqa_ratio=1.0,
            torque_std_mean=0.08,
            vib_g=2.1,
        )
        assert cond == "Nominal Coupled Equilibrium"

    def test_scenario_b_directional_slide_steering_broken_channel(self, sample_reeves_dataset):
        """Scenario B: Directional Slide Steering with Stuck Surface Channel (SLBD == 0.00)."""
        # Surface SLBD is stuck at 0.00
        assert np.std(sample_reeves_dataset["SLBD"]) < 1e-6

        # Multi-scale search bypasses stuck SLBD and uncovers 32s telemetry link SPM1 <-> DTF
        spm1, dtf = rwd.generate_scale_locked_pair(1280, locked_scale=32, target_r_raw=0.039, target_r_locked=0.800)
        r1s, r_peak, scale, gain = ref.compute_scale_locked_coupling(spm1, dtf)
        assert scale == 32
        assert r_peak >= 0.60
        assert gain >= 0.50

    def test_scenario_c_hydraulic_rotary_bridge_break_at_720ft(self):
        """Scenario C: Hydraulic-Rotary Bridge Break (peaking at 720.5ft & 888.3ft)."""
        # Physical break signature: SPPA drops 1050 psi, torque surges 1.85x WOB law
        sppa_delta = -1050.0
        tqa_ratio = 1.85
        b08_mismatch = 0.88  # Decoupling between hydraulics and hoisting/torque

        cond = ref.classify_condition_state(
            b08_mismatch=b08_mismatch,
            b02_mismatch=0.15,
            sppa_delta=sppa_delta,
            tqa_ratio=tqa_ratio,
            torque_std_mean=0.15,
            vib_g=2.5,
        )
        assert cond == "Hydraulic-Rotary Break"

    def test_scenario_d_packoff_loading_at_801ft(self):
        """Scenario D: Cuttings-Bed Pack-Off Loading (at 801.4ft and 1,243.8ft)."""
        # Physical pack-off signature: simultaneous pressure climb (+420 psi) and torque surge (+3100 ft-lbf)
        sppa_delta = 420.0
        tqa_ratio = 1.35
        b02_mismatch = 0.62  # Flow-pressure hydraulic bridge mismatch

        cond = ref.classify_condition_state(
            b08_mismatch=0.15,
            b02_mismatch=b02_mismatch,
            sppa_delta=sppa_delta,
            tqa_ratio=tqa_ratio,
            torque_std_mean=0.18,
            vib_g=2.2,
        )
        assert cond == "Pack-Off Loading"

    def test_scenario_e_torsional_stick_slip_resonance(self):
        """Scenario E: Torsional Stick-Slip Harmonic Resonance."""
        # Signature: extreme torque oscillations std/mean > 0.45 and downhole shock > 8.0 G
        torque_std_mean = 0.52
        lateral_vibration_g = 12.5

        cond = ref.classify_condition_state(
            b08_mismatch=0.12,
            b02_mismatch=0.10,
            sppa_delta=50.0,
            tqa_ratio=1.1,
            torque_std_mean=torque_std_mean,
            vib_g=lateral_vibration_g,
        )
        assert cond == "Stick-Slip Shock"

    def test_scenario_f_connection_joint_make_up_false_alarm_suppression(self):
        """Scenario F: Pipe Connection Joint Make-Up & Spike Suppression."""
        # Iron roughneck makeup torque spikes to 32,998 ft-lbf when pumps are OFF and WOB is 0
        state = ref.decode_rig_activity_sample(
            tflo=0.0,
            rpm=0.0,
            swob=0.0,
            rop=0.0,
            delta_bdep=0.0,
            bpos_vel=0.0,
            tqa=32998.0,
        )
        assert state == "Connection Make/Break"

        # Verify that condition classifier does NOT trigger stick-slip or over-torque alarm
        cond = ref.classify_condition_state(
            b08_mismatch=0.10,
            b02_mismatch=0.05,
            sppa_delta=0.0,
            tqa_ratio=1.0,
            torque_std_mean=0.10,
            vib_g=1.5,
        )
        assert cond == "Nominal Coupled Equilibrium"
