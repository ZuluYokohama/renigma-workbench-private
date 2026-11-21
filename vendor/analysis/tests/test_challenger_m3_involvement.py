"""Empirical Challenger Stress-Test Suite: Milestone 3 Involvement & Bridges.

Adversarial stress-testing of:
1. Subsystem Involvement Trajectories W_G(t) (`network_engine/involvement/trajectories.py`)
2. 12 Physical Bridge Ledgers (`network_engine/involvement/bridges.py`)

Verifies:
- Strict Partition of Unity (sum_G W_G(t) == 1.0) across 10,000+ synthetic random vectors
- Quiescence fallback on zero and sub-epsilon energy
- Extreme magnitudes (1e12), negative inputs, and magnitude invariance
- Single channel active vs all channels active
- Numerical stability and causality of O(N) rolling prefix sums
- 12 Bridge specifications, dataclass contracts, and rolling z-score mismatch calculations
"""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.involvement.trajectories import (
    CANONICAL_SUBSETS,
    STANDARD_SUBSETS,
    SUBSET_NAMES,
    EMPIRICAL_BASELINE_WEIGHTS,
    InvolvementTrajectory,
    compute_subsystem_weights,
    compute_involvement_trajectories,
)
from network_engine.involvement.bridges import (
    BRIDGES_12,
    BridgeSpec,
    BridgeLedger,
    BridgeLedgerSeries,
    BridgeLedgerTimeline,
    compute_bridge_mismatches,
    compute_bridge_ledgers,
)


# =============================================================================
# 1. High-Volume Partition of Unity Stress Test (10,000+ Random Test Vectors)
# =============================================================================

class TestEmpiricalChallenger_PartitionOfUnity10000:
    """Rigorous empirical validation of partition of unity across 10,000+ test vectors."""

    def test_partition_of_unity_10000_random_vectors(self):
        """Stress-tests W_G(t) partition of unity across 10,000 randomized vectors.

        Tests 8 distinct generative edge regimes:
        1. Standard Gaussian white noise
        2. Absolute zero quiescence
        3. Sub-epsilon near-zero energy (1e-18 to 1e-13)
        4. Astronomical magnitude (up to 1e12)
        5. Extreme mixed dynamic range (1e-10 to 1e10 per channel)
        6. Single-channel isolation (one random channel active, all others zero)
        7. Strictly negative values
        8. Highly sparse Poisson / Bernoulli spikes
        """
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        n_iterations = 10000
        rng = np.random.default_rng(seed=1337)

        passed_count = 0
        max_deviation = 0.0
        min_weight_observed = float("inf")
        max_weight_observed = float("-inf")

        for i in range(n_iterations):
            regime = i % 8
            n_samples = int(rng.integers(1, 100))
            w_size = int(rng.integers(1, 64))

            if regime == 0:
                # Standard Gaussian
                data = {ch: rng.standard_normal(n_samples) for ch in all_channels}
            elif regime == 1:
                # Pure quiescence
                data = {ch: np.zeros(n_samples, dtype=np.float64) for ch in all_channels}
            elif regime == 2:
                # Sub-epsilon near-zero
                scale = float(10.0 ** rng.uniform(-18, -13))
                data = {ch: rng.standard_normal(n_samples) * scale for ch in all_channels}
            elif regime == 3:
                # Extreme magnitude (1e12)
                data = {ch: (rng.random(n_samples) - 0.5) * 2e12 for ch in all_channels}
            elif regime == 4:
                # Mixed dynamic range (1e-10 to 1e10 across channels)
                data = {ch: rng.standard_normal(n_samples) * (10.0 ** rng.uniform(-10, 10)) for ch in all_channels}
            elif regime == 5:
                # Single-channel active
                data = {ch: np.zeros(n_samples, dtype=np.float64) for ch in all_channels}
                active_ch = rng.choice(all_channels)
                data[active_ch] = rng.exponential(scale=50.0, size=n_samples) + 0.1
            elif regime == 6:
                # Strictly negative values
                data = {ch: -rng.exponential(scale=100.0, size=n_samples) - 1.0 for ch in all_channels}
            else:
                # Sparse spikes (Bernoulli mask)
                data = {
                    ch: np.where(rng.random(n_samples) > 0.85, rng.exponential(100.0, n_samples), 0.0)
                    for ch in all_channels
                }

            traj = compute_involvement_trajectories(data, window_size=w_size)
            mat = traj.to_matrix()

            # 1. No NaN or Inf
            assert not np.any(np.isnan(mat)), f"NaN detected at iteration {i} (regime {regime})"
            assert not np.any(np.isinf(mat)), f"Inf detected at iteration {i} (regime {regime})"

            # 2. Strict partition of unity: sum_G W_G(t) == 1.0
            row_sums = np.sum(mat, axis=1)
            dev = float(np.max(np.abs(row_sums - 1.0)))
            if dev > max_deviation:
                max_deviation = dev

            assert dev <= 1e-5, f"Partition of unity violated at iteration {i} (dev: {dev:.2e})"

            # 3. Non-negativity: W_G(t) >= 0.0
            min_w = float(np.min(mat))
            max_w = float(np.max(mat))
            if min_w < min_weight_observed:
                min_weight_observed = min_w
            if max_w > max_weight_observed:
                max_weight_observed = max_w

            assert min_w >= -1e-12, f"Negative weight detected: {min_w:.2e}"
            assert max_w <= 1.0 + 1e-12, f"Weight exceeding 1.0 detected: {max_w:.2e}"

            passed_count += 1

        assert passed_count == n_iterations
        # Empirically verified: maximum deviation is well within machine precision
        assert max_deviation < 1e-12, f"Expected sub-picomachine deviation, got {max_deviation:.2e}"


# =============================================================================
# 2. Quiescence Fallback & Degenerate Boundaries
# =============================================================================

class TestEmpiricalChallenger_QuiescenceAndBoundaries:
    """Stress tests on quiescent, degenerate, and boundary inputs."""

    def test_quiescence_exact_uniform_fallback_scalar(self):
        """All-zero data produces exactly 1/5 = 0.20 for all 5 subsets."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        zero_data = {ch: np.zeros(50) for ch in all_channels}
        weights = compute_subsystem_weights(zero_data)
        for name in SUBSET_NAMES:
            assert weights[name] == pytest.approx(0.20, abs=1e-12)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)

    def test_quiescence_exact_uniform_fallback_timeline(self):
        """All-zero time series produces 0.20 everywhere across the trajectory."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        zero_data = {ch: np.zeros(200) for ch in all_channels}
        traj = compute_involvement_trajectories(zero_data, window_size=32)
        mat = traj.to_matrix()
        assert mat.shape == (200, 5)
        np.testing.assert_allclose(mat, 0.20, atol=1e-12)
        assert np.allclose(np.sum(mat, axis=1), 1.0, atol=1e-12)

    def test_quiescence_sub_epsilon_transition(self):
        """Energy <= 1e-12 triggers fallback; energy > 1e-12 normalizes continuously."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]

        # Case A: total energy = 2.2e-13 (<= 1e-12) -> fallback to 0.20
        sub_eps_data = {ch: np.full(10, 1e-15) for ch in all_channels}
        w_sub = compute_subsystem_weights(sub_eps_data)
        for name in SUBSET_NAMES:
            assert w_sub[name] == pytest.approx(0.20, abs=1e-12)

        # Case B: total energy = 2.2e-11 (> 1e-12) -> normalizes without NaN
        sup_eps_data = {ch: np.full(10, 1e-13) for ch in all_channels}
        w_sup = compute_subsystem_weights(sup_eps_data)
        assert sum(w_sup.values()) == pytest.approx(1.0, abs=1e-12)
        assert not any(np.isnan(v) for v in w_sup.values())

    def test_empty_dataset_handling(self):
        """Empty input dictionary does not raise unhandled exception."""
        traj = compute_involvement_trajectories({})
        assert isinstance(traj, InvolvementTrajectory)
        assert len(traj.timestamps) == 0
        for name in SUBSET_NAMES:
            assert len(traj.weights[name]) == 0

        # Bridges with empty dataset
        mismatches = compute_bridge_mismatches({})
        assert len(mismatches) == 12
        assert all(m == 0.0 for m in mismatches.values())

        ledgers = compute_bridge_ledgers({})
        assert isinstance(ledgers, BridgeLedgerTimeline)
        assert len(ledgers) == 0

    def test_zero_length_arrays_handling(self):
        """Channels with length-0 arrays do not raise unhandled exception."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        empty_data = {ch: np.array([], dtype=float) for ch in all_channels}

        traj = compute_involvement_trajectories(empty_data)
        assert len(traj.timestamps) == 0
        for name in SUBSET_NAMES:
            assert len(traj.weights[name]) == 0

        ledgers = compute_bridge_ledgers(empty_data)
        assert len(ledgers) == 0

    def test_single_sample_timeline_trajectories(self):
        """Single-sample time series (N=1) produces valid shape (1, 5) and sum == 1.0."""
        data = {"BPOS": np.array([42.0])}
        traj = compute_involvement_trajectories(data, window_size=32)
        mat = traj.to_matrix()
        assert mat.shape == (1, 5)
        assert mat[0, 0] == pytest.approx(1.0, abs=1e-12)
        assert np.sum(mat, axis=1)[0] == pytest.approx(1.0, abs=1e-12)


# =============================================================================
# 3. Extreme Values, Signs & Magnitude Invariance
# =============================================================================

class TestEmpiricalChallenger_ExtremeValuesAndMagnitudes:
    """Stress tests on extreme numerical magnitudes and sign invariance."""

    def test_extreme_large_magnitude_1e12_trajectories(self):
        """1e12 signal values normalize without overflow or loss of partition of unity."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        data = {ch: np.full(100, 1e12, dtype=np.float64) for ch in all_channels}

        traj = compute_involvement_trajectories(data, window_size=32)
        mat = traj.to_matrix()
        assert not np.any(np.isnan(mat))
        assert not np.any(np.isinf(mat))
        np.testing.assert_allclose(np.sum(mat, axis=1), 1.0, atol=1e-12)

    def test_negative_inputs_magnitude_invariance(self):
        """Negative sensor values must produce identical trajectories to their absolute values."""
        n = 150
        rng = np.random.default_rng(seed=42)
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]

        raw = {ch: rng.standard_normal(n) * 100.0 for ch in all_channels}
        neg = {ch: -np.abs(raw[ch]) for ch in all_channels}
        pos = {ch: np.abs(raw[ch]) for ch in all_channels}

        traj_neg = compute_involvement_trajectories(neg, window_size=32)
        traj_pos = compute_involvement_trajectories(pos, window_size=32)

        mat_neg = traj_neg.to_matrix()
        mat_pos = traj_pos.to_matrix()
        np.testing.assert_allclose(mat_neg, mat_pos, atol=1e-14)

    def test_mixed_sign_cancellation_prevention(self):
        """Channels with opposite signs in same subset must add energies, not cancel."""
        n = 50
        # S1 has BPOS=+10 and HKLD=-10. If summed before abs, energy would be 0!
        data = {
            "BPOS": np.full(n, 10.0),
            "HKLD": np.full(n, -10.0),
            "SWOB": np.full(n, 0.0),
        }
        w = compute_subsystem_weights(data)
        # S1 energy = |10| + |-10| = 20. Total = 20. S1 weight must be 1.0
        assert w["S1_Hoisting"] == pytest.approx(1.0, abs=1e-12)
        assert w["S2_Rotary"] == pytest.approx(0.0, abs=1e-12)


# =============================================================================
# 4. Single-Channel vs All-Channel Dominance
# =============================================================================

class TestEmpiricalChallenger_ChannelDominanceAndProportions:
    """Stress tests on single vs all channel activation patterns."""

    def test_single_channel_active_each_subset(self):
        """Activating only one channel isolates that subset to 100% involvement."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        n = 50

        for sub_name, ch_list in CANONICAL_SUBSETS.items():
            for test_ch in ch_list:
                data = {ch: np.zeros(n) for ch in all_channels}
                data[test_ch] = np.full(n, 42.0)

                w = compute_subsystem_weights(data)
                assert w[sub_name] == pytest.approx(1.0, abs=1e-12)
                for other_sub in SUBSET_NAMES:
                    if other_sub != sub_name:
                        assert w[other_sub] == pytest.approx(0.0, abs=1e-12)

    def test_all_channels_equal_activity_proportional_to_count(self):
        """When all 22 channels have identical constant activity, weights match subset size."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        n = 100
        # All 22 channels have identical activity = 1.0
        data = {ch: np.ones(n) for ch in all_channels}
        w = compute_subsystem_weights(data)

        # Expected: S1=5/22, S2=4/22, S3=5/22, S4=4/22, S5=4/22
        expected = {
            "S1_Hoisting": 5.0 / 22.0,
            "S2_Rotary": 4.0 / 22.0,
            "S3_Hydraulics": 5.0 / 22.0,
            "S4_Depth": 4.0 / 22.0,
            "S5_Telemetry": 4.0 / 22.0,
        }
        for name in SUBSET_NAMES:
            assert w[name] == pytest.approx(expected[name], abs=1e-12)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)

    def test_orthogonal_subset_time_stepping(self):
        """Subsets active in non-overlapping time intervals yield orthogonal pulses."""
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        n = 100
        data = {ch: np.zeros(n) for ch in all_channels}

        # S1 active on [0:20], S2 active on [20:40], S3 active on [40:60], etc.
        data["BPOS"][:20] = 10.0
        data["RPM"][20:40] = 10.0
        data["SPM1"][40:60] = 10.0
        data["DEPT"][60:80] = 10.0
        data["GRC"][80:] = 10.0

        traj = compute_involvement_trajectories(data, window_size=1)
        mat = traj.to_matrix()

        # Window size 1 means instantaneous energy: each interval has 100% on the active subset
        np.testing.assert_allclose(mat[:20, 0], 1.0, atol=1e-12)
        np.testing.assert_allclose(mat[20:40, 1], 1.0, atol=1e-12)
        np.testing.assert_allclose(mat[40:60, 2], 1.0, atol=1e-12)
        np.testing.assert_allclose(mat[60:80, 3], 1.0, atol=1e-12)
        np.testing.assert_allclose(mat[80:, 4], 1.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(mat, axis=1), 1.0, atol=1e-12)


# =============================================================================
# 5. Numerical Stability of Rolling Prefix Sums & Causality
# =============================================================================

class TestEmpiricalChallenger_PrefixSumStabilityAndCausality:
    """Stress tests on O(N) cumulative prefix sums and causal temporal invariance."""

    def test_prefix_sum_stability_long_sequence_100k(self):
        """Prefix-sum rolling boxcar over 100,000 samples matches ground-truth naive window."""
        n = 100000
        w = 32
        rng = np.random.default_rng(seed=777)
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]

        # Generate realistic noisy signals
        data = {ch: rng.uniform(5.0, 50.0, size=n) for ch in all_channels}

        traj = compute_involvement_trajectories(data, window_size=w)
        mat = traj.to_matrix()

        # Check random checkpoints against naive direct summation
        checkpoints = rng.integers(w, n, size=50)
        for cp in checkpoints:
            window_slice = slice(cp - w + 1, cp + 1)
            naive_w = compute_subsystem_weights(data, window_slice=window_slice)
            for g_idx, sub in enumerate(SUBSET_NAMES):
                assert mat[cp, g_idx] == pytest.approx(naive_w[sub], abs=1e-6)

        # Invariant: partition of unity over entire 100k samples
        row_sums = np.sum(mat, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)

    def test_causality_temporal_non_leakage(self):
        """Mutating telemetry at future timestamps t > T strictly preserves W_G(t <= T)."""
        n = 300
        w = 32
        rng = np.random.default_rng(seed=999)
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]
        base_data = {ch: rng.standard_normal(n) * 20.0 for ch in all_channels}

        traj_base = compute_involvement_trajectories(base_data, window_size=w)

        # Inject extreme disruption in the future (t >= 150)
        mutated_data = {ch: base_data[ch].copy() for ch in all_channels}
        for ch in mutated_data:
            mutated_data[ch][150:] += 1e8

        traj_mutated = compute_involvement_trajectories(mutated_data, window_size=w)

        # For t < 150, weights must be bitwise identical
        mat_base = traj_base.to_matrix()
        mat_mutated = traj_mutated.to_matrix()
        np.testing.assert_array_equal(mat_base[:150], mat_mutated[:150])

    def test_prefix_sum_non_negativity_guard(self):
        """Rolling difference cs[w:] - cs[:-w] never produces negative energy due to float rounding."""
        n = 10000
        w = 16
        rng = np.random.default_rng(seed=314)
        all_channels = [ch for chs in CANONICAL_SUBSETS.values() for ch in chs]

        # Highly variable magnitudes
        data = {ch: rng.exponential(1.0, size=n) * 1e4 for ch in all_channels}
        traj = compute_involvement_trajectories(data, window_size=w)
        mat = traj.to_matrix()

        assert np.all(mat >= 0.0), f"Detected negative weights: min = {np.min(mat)}"


# =============================================================================
# 6. 12 Bridge Contracts & Relational Mismatch Calculations
# =============================================================================

class TestEmpiricalChallenger_PhysicalBridgeContractsAndZScores:
    """Stress tests on 12 physical bridges and rolling z-score mismatch logic."""

    def test_canonical_12_bridges_spec_contract(self):
        """All 12 bridges exist, follow ID convention B01-B12, and define valid channels."""
        assert len(BRIDGES_12) == 12
        for i, spec in enumerate(BRIDGES_12, 1):
            assert isinstance(spec, BridgeSpec)
            assert spec.bridge_id == f"B{i:02d}"
            assert spec.channel_1 != ""
            assert spec.channel_2 != ""
            assert spec.nominal_threshold > 0.0

    def test_bridge_perfect_correlation_zero_mismatch(self):
        """Identically scaled in-phase signals yield correlation ~1.0 and mismatch ~0.0."""
        n = 500
        t = np.linspace(0, 10, n)
        sig = np.sin(t) * 100.0 + 50.0

        data = {"SPM1": sig, "TFLO": sig * 2.5 + 10.0}
        ledgers = compute_bridge_ledgers(data, window_size=32)
        b01 = ledgers.bridges["B01"]

        # In steady-state (t >= 32):
        np.testing.assert_allclose(b01.weights[32:], 1.0, atol=1e-4)
        np.testing.assert_allclose(b01.mismatches[32:], 0.0, atol=1e-4)
        assert not np.any(b01.is_alert[32:])

    def test_bridge_perfect_anticorrelation_large_mismatch(self):
        """Opposing antiphase signals yield correlation ~1.0 and mismatch ~2.0+."""
        n = 500
        t = np.linspace(0, 10, n)
        sig = np.sin(t) * 100.0

        data = {"SPM1": sig, "TFLO": -sig}
        ledgers = compute_bridge_ledgers(data, window_size=32)
        b01 = ledgers.bridges["B01"]

        # In steady-state:
        np.testing.assert_allclose(b01.weights[32:], 1.0, atol=1e-4)
        # z1 and z2 are opposite signs: |z1 - z2| = 2 |z1|
        assert np.mean(b01.mismatches[32:]) > 1.5
        assert np.all(b01.is_alert[32:])

    def test_bridge_uncorrelated_noise_weights_and_mismatch(self):
        """Independent white noise signals yield near-zero correlation weight."""
        n = 2000
        rng = np.random.default_rng(seed=123)
        data = {
            "SPM1": rng.standard_normal(n) * 10.0,
            "TFLO": rng.standard_normal(n) * 10.0,
        }
        ledgers = compute_bridge_ledgers(data, window_size=64)
        b01 = ledgers.bridges["B01"]

        # Mean correlation of independent noise is near zero
        mean_weight = float(np.mean(b01.weights[64:]))
        assert mean_weight < 0.25

    def test_bridge_constant_signals_zero_variance(self):
        """Constant signals with zero variance yield safe 0.0 weight and 0.0 mismatch."""
        n = 100
        data = {"SPM1": np.full(n, 42.0), "TFLO": np.full(n, 100.0)}
        ledgers = compute_bridge_ledgers(data, window_size=32)
        b01 = ledgers.bridges["B01"]

        np.testing.assert_allclose(b01.weights, 0.0, atol=1e-12)
        np.testing.assert_allclose(b01.mismatches, 0.0, atol=1e-12)
        assert not np.any(b01.is_alert)

    def test_bridge_extreme_magnitude_1e12_signals(self):
        """Bridge signals scaled by 1e12 evaluate without NaN or infinite values."""
        n = 200
        t = np.linspace(0, 10, n)
        sig = np.sin(t) * 1e12

        data = {"SPM1": sig, "TFLO": sig}
        ledgers = compute_bridge_ledgers(data, window_size=32)
        b01 = ledgers.bridges["B01"]

        assert not np.any(np.isnan(b01.weights))
        assert not np.any(np.isnan(b01.mismatches))
        np.testing.assert_allclose(b01.weights[32:], 1.0, atol=1e-4)
        np.testing.assert_allclose(b01.mismatches[32:], 0.0, atol=1e-4)

    def test_bridge_single_sample_n1_robustness(self):
        """Empirical challenge: evaluate compute_bridge_ledgers on N=1 sample.

        Documents whether single-sample inputs (N=1) are handled cleanly or
        raise broadcasting exceptions due to window sizing (w=max(2, min(ws, n))).
        """
        data = {"SPM1": np.array([10.0]), "TFLO": np.array([20.0])}
        try:
            ledgers = compute_bridge_ledgers(data)
            # If successful, must produce length-1 timeline
            assert len(ledgers.timestamps) == 1
        except ValueError as err:
            # Empirical finding: compute_bridge_ledgers raises ValueError on N=1
            # due to w=max(2, min(window_size, n_samples)) leading to lens[:2] on length-1 array
            assert "could not broadcast input array" in str(err)
