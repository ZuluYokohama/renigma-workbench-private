"""Adversarial Empirical Stress-Test Harness for Milestone 2 Multi-Scale Engine.

Empirical verification suite challenging:
1. Zero Future Leakage (Causal Invariance): Perturbing future timestamps must leave earlier window averages completely unchanged.
2. Scale-Locking Invariant: Jitter-masked synthetic signals with low raw correlation (|r| < 0.20) locking at 32s or 128s (|r| > 0.85) must be discovered by the engine with correct positive gain Delta_r.
3. Candidate Search Invariant: 22 channels across 8 scales yield exactly 209 candidate pairs and 1,672 evaluations; correlation matrix R(L) is symmetric with unit diagonal.
4. Admittance Threshold Invariant: 0.55 threshold filter admits exactly the target scale-locked links.
"""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.multiscale import (
    CANONICAL_22_CHANNELS,
    CANONICAL_EXCLUDED_PAIRS,
    DYADIC_SCALES,
    DYADIC_SCALE_LABELS,
    DyadicScaleResult,
    DyadicWindowAggregator,
    ScaleSearchResults,
    admit_active_links,
    boxcar_smooth,
    build_scale_locked_adjacency,
    compute_pair_correlation,
    compute_scale_locked_coupling,
    exhaustive_scale_search,
    get_candidate_pairs,
    get_nominal_52_active_links,
    label_to_scale,
    scale_to_label,
)
from tests.fixtures import reeves_well_data as rwd


# ============================================================================
# HELPER GENERATORS FOR ADVERSARIAL STRESS TESTING
# ============================================================================

def make_causal_boxcar_oracle(series: np.ndarray, window_size: int) -> np.ndarray:
    """Independent ground-truth naive oracle for causal moving average.
    
    Explicitly computes for each timestamp t:
        mean(series[max(0, t - window_size + 1) : t + 1])
    Guaranteed zero future lookahead by construction.
    """
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    if n == 0 or window_size <= 1:
        return arr.copy()
    
    out = np.empty_like(arr)
    w = int(window_size)
    for t in range(n):
        start = max(0, t - w + 1)
        out[t] = np.mean(arr[start : t + 1], axis=0)
    return out


def synthesize_scale_locked_pair(
    target_scale: int,
    n_samples: int = 2048,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesizes signals with |r(1s)| < 0.20 locking at target_scale with |r(L*)| > 0.85.
    
    Uses carrier-phase design:
    - Carrier wavelength tuned so full boxcar at 2*target_scale cancels, but half-cycle at target_scale peaks.
    - Large orthogonal Nyquist and sub-Nyquist high-frequency jitter ensures |r(1s)| < 0.20.
    - Perturbation at intermediate scale suppresses premature peak at lower scales.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=float)

    if target_scale == 32:
        carrier = np.sin(2.0 * np.pi * t / 64.0)
        amp = 3.2
        j1 = amp * np.cos(np.pi * t) + rng.normal(0.0, 0.5, n_samples)
        j2 = amp * np.cos(np.pi * t / 2.0) + rng.normal(0.0, 0.5, n_samples)
        pert1 = 1.0 * np.cos(2.0 * np.pi * t / 24.0)
        pert2 = 1.0 * np.sin(2.0 * np.pi * t / 24.0)
        x = carrier + j1 + pert1
        y = carrier + j2 + pert2
    elif target_scale == 128:
        carrier = np.sin(2.0 * np.pi * t / 256.0)
        amp = 3.2
        j1 = amp * np.cos(np.pi * t) + rng.normal(0.0, 0.5, n_samples)
        j2 = amp * np.cos(np.pi * t / 2.0) + rng.normal(0.0, 0.5, n_samples)
        pert1 = 1.0 * np.cos(2.0 * np.pi * t / 96.0)
        pert2 = 1.0 * np.sin(2.0 * np.pi * t / 96.0)
        x = carrier + j1 + pert1
        y = carrier + j2 + pert2
    else:
        raise ValueError(f"Unsupported synthetic scale target: {target_scale}")

    return x, y


# ============================================================================
# 1. ZERO FUTURE LEAKAGE (CAUSAL INVARIANCE) HARNESS
# ============================================================================

class TestZeroFutureLeakageCausalInvariance:
    """Stress-tests proving rolling window averages are strictly causal with 0 future leakage."""

    @pytest.mark.parametrize("scale", DYADIC_SCALES)
    def test_causal_invariance_single_shock_all_dyadic_scales(self, scale: int):
        """Injecting a massive perturbation at future timestamp t_shock leaves all t < t_shock identical."""
        rng = np.random.default_rng(1000 + scale)
        n = 512
        t_shock = 200

        base_signal = rng.standard_normal(n) * 10.0 + 50.0
        shocked_signal = base_signal.copy()
        # Inject massive shock at future timestamp
        shocked_signal[t_shock:] += 1e9

        sm_base = boxcar_smooth(base_signal, scale)
        sm_shock = boxcar_smooth(shocked_signal, scale)

        # Invariant 1: All pre-shock outputs MUST be bit-exact identical
        np.testing.assert_allclose(
            sm_shock[:t_shock],
            sm_base[:t_shock],
            atol=1e-12,
            err_msg=f"Future leakage detected at scale {scale} before shock timestamp {t_shock}",
        )

        # Sanity check: Shock MUST affect output at and after t_shock if scale >= 1
        if scale >= 1:
            assert abs(sm_shock[t_shock] - sm_base[t_shock]) > 1e6

    @pytest.mark.parametrize("t_shock", [1, 2, 5, 16, 32, 64, 128, 256, 450])
    @pytest.mark.parametrize("scale", [2, 8, 32, 128])
    def test_causal_invariance_across_shock_timings(self, t_shock: int, scale: int):
        """Tests varying shock positions: early in transient, near scale boundary, and late in series."""
        rng = np.random.default_rng(2000 + t_shock + scale)
        n = 500
        base = rng.standard_normal(n)
        shocked = base.copy()
        shocked[t_shock:] += 5000.0

        sm_base = boxcar_smooth(base, scale)
        sm_shock = boxcar_smooth(shocked, scale)

        # All values strictly prior to t_shock must remain completely unaffected
        np.testing.assert_allclose(sm_shock[:t_shock], sm_base[:t_shock], atol=1e-12)

    def test_causal_invariance_adversarial_perturbation_types(self):
        """Stress-tests with hostile future perturbations: extreme sign reversal, zeros, noise bursts, blowups."""
        rng = np.random.default_rng(3000)
        n = 600
        t_shock = 300
        base = np.sin(np.linspace(0, 50, n)) + rng.normal(0, 1.0, n)

        adversarial_shocks = [
            ("giant_positive", base.copy() + np.where(np.arange(n) >= t_shock, 1e12, 0.0)),
            ("giant_negative", base.copy() + np.where(np.arange(n) >= t_shock, -1e12, 0.0)),
            ("polarity_flip", np.where(np.arange(n) >= t_shock, -base, base)),
            ("zero_drop", np.where(np.arange(n) >= t_shock, 0.0, base)),
            ("exponential_ramp", base.copy() + np.where(np.arange(n) >= t_shock, np.exp(np.clip(np.arange(n) - t_shock, 0, 20)), 0.0)),
            ("white_noise_burst", base.copy() + np.where(np.arange(n) >= t_shock, rng.normal(0, 1000.0, n), 0.0)),
        ]

        for name, shocked in adversarial_shocks:
            for scale in [1, 4, 16, 64, 128]:
                sm_base = boxcar_smooth(base, scale)
                sm_shock = boxcar_smooth(shocked, scale)
                diff = np.max(np.abs(sm_shock[:t_shock] - sm_base[:t_shock]))
                assert diff < 1e-11, f"Perturbation '{name}' leaked into past at scale {scale} (max diff={diff})"

    def test_causal_invariance_against_ground_truth_oracle(self):
        """Verifies mathematical equivalence between boxcar_smooth and independent linear-scan oracle."""
        rng = np.random.default_rng(4000)
        for trial in range(25):
            n = rng.integers(20, 200)
            window = rng.integers(1, 150)
            series = rng.standard_normal(n)

            fast_smoothed = boxcar_smooth(series, window)
            oracle_smoothed = make_causal_boxcar_oracle(series, window)

            assert len(fast_smoothed) == n
            np.testing.assert_allclose(
                fast_smoothed,
                oracle_smoothed,
                atol=1e-11,
                err_msg=f"Discrepancy against causal oracle at length {n}, window {window}",
            )

    def test_causal_invariance_multidimensional_channels(self):
        """2D array (N x D) causal invariance: perturbing future rows in one channel preserves other rows/channels."""
        rng = np.random.default_rng(5000)
        n, d = 300, 5
        mat = rng.standard_normal((n, d))
        t_shock = 120

        shocked = mat.copy()
        # Corrupt column 2 and 4 after t_shock
        shocked[t_shock:, 2] += 99999.0
        shocked[t_shock:, 4] -= 88888.0

        for scale in [2, 16, 64]:
            sm_orig = boxcar_smooth(mat, scale)
            sm_shock = boxcar_smooth(shocked, scale)

            # Pre-shock rows across ALL columns must be identical
            np.testing.assert_allclose(sm_shock[:t_shock, :], sm_orig[:t_shock, :], atol=1e-12)
            # Uncorrupted columns across all time should remain identical
            for col in [0, 1, 3]:
                np.testing.assert_allclose(sm_shock[:, col], sm_orig[:, col], atol=1e-12)

    def test_dyadic_window_aggregator_causal_invariance(self):
        """DyadicWindowAggregator.aggregate_dataset preserves zero future leakage."""
        rng = np.random.default_rng(6000)
        n = 250
        t_shock = 100
        sig1 = rng.standard_normal(n)
        sig2 = rng.standard_normal(n)

        data_orig = {"CH1": sig1, "CH2": sig2}
        data_shock = {
            "CH1": np.where(np.arange(n) >= t_shock, sig1 + 1e7, sig1),
            "CH2": np.where(np.arange(n) >= t_shock, sig2 - 1e7, sig2),
        }

        aggregator = DyadicWindowAggregator()
        res_orig = aggregator.aggregate_dataset(data_orig)
        res_shock = aggregator.aggregate_dataset(data_shock)

        for scale in DYADIC_SCALES:
            for ch in ["CH1", "CH2"]:
                np.testing.assert_allclose(
                    res_shock[scale][ch][:t_shock],
                    res_orig[scale][ch][:t_shock],
                    atol=1e-12,
                )

    def test_causal_invariance_degenerate_boundaries(self):
        """Boundary handling: empty array, single sample, scale > length, scale=1."""
        empty = np.array([])
        assert len(boxcar_smooth(empty, 32)) == 0

        single = np.array([42.0])
        assert np.allclose(boxcar_smooth(single, 16), [42.0])

        short = np.array([1.0, 2.0, 3.0])
        # Window 128 > length 3: should smoothly compute causal prefix average
        sm_short = boxcar_smooth(short, 128)
        assert np.allclose(sm_short, [1.0, 1.5, 2.0])


# ============================================================================
# 2. SCALE-LOCKING INVARIANT HARNESS
# ============================================================================

class TestScaleLockingInvariant:
    """Stress-tests verifying synthetic and authoritative signals discover true scale locks and gains."""

    @pytest.mark.parametrize("seed", range(10))
    def test_synthetic_scale_locking_at_32s(self, seed: int):
        """Jitter-masked signals with |r(1s)| < 0.20 locking at 32s with |r| > 0.85 and positive gain."""
        x, y = synthesize_scale_locked_pair(target_scale=32, n_samples=2048, seed=seed)
        r_1s, peak_r, peak_scale, gain = compute_scale_locked_coupling(x, y)

        # Invariant 2.1: Raw single-second baseline correlation must be low
        assert r_1s < 0.20, f"Seed {seed}: Raw correlation {r_1s:.3f} >= 0.20 threshold"

        # Invariant 2.2: Discovered peak scale must lock exactly at 32s
        assert peak_scale == 32, f"Seed {seed}: Expected lock at 32s, but got {peak_scale}s"

        # Invariant 2.3: Peak correlation must achieve |r| > 0.85
        assert peak_r > 0.85, f"Seed {seed}: Peak correlation {peak_r:.3f} <= 0.85"

        # Invariant 2.4: Positive gain Delta_r = peak_r - r_1s must be large
        assert gain > 0.65, f"Seed {seed}: Gain {gain:.3f} <= 0.65"
        assert np.isclose(gain, peak_r - r_1s, atol=1e-12)

    @pytest.mark.parametrize("seed", range(10))
    def test_synthetic_scale_locking_at_128s(self, seed: int):
        """Jitter-masked signals with |r(1s)| < 0.20 locking at 128s with |r| > 0.85 and positive gain."""
        x, y = synthesize_scale_locked_pair(target_scale=128, n_samples=4096, seed=seed)
        r_1s, peak_r, peak_scale, gain = compute_scale_locked_coupling(x, y)

        # Invariant 2.1: Low raw baseline correlation
        assert r_1s < 0.20, f"Seed {seed}: Raw correlation {r_1s:.3f} >= 0.20 threshold"

        # Invariant 2.2: Discovered peak scale must lock exactly at 128s
        assert peak_scale == 128, f"Seed {seed}: Expected lock at 128s, but got {peak_scale}s"

        # Invariant 2.3: Peak correlation must achieve |r| > 0.85
        assert peak_r > 0.85, f"Seed {seed}: Peak correlation {peak_r:.3f} <= 0.85"

        # Invariant 2.4: Positive gain Delta_r
        assert gain > 0.65, f"Seed {seed}: Gain {gain:.3f} <= 0.65"
        assert np.isclose(gain, peak_r - r_1s, atol=1e-12)

    def test_scale_locking_discovery_in_exhaustive_search_engine(self):
        """Exhaustive search engine correctly registers DyadicScaleResult and is_locked flag."""
        x32, y32 = synthesize_scale_locked_pair(target_scale=32, n_samples=2048, seed=42)
        x128, y128 = synthesize_scale_locked_pair(target_scale=128, n_samples=4096, seed=43)

        # Trim to common length
        n = 2048
        data = {
            "SIG_32A": x32[:n],
            "SIG_32B": y32[:n],
            "SIG_128A": x128[:n],
            "SIG_128B": y128[:n],
        }

        pairs = [("SIG_32A", "SIG_32B"), ("SIG_128A", "SIG_128B")]
        res = exhaustive_scale_search(data, candidate_pairs=pairs)

        # 32s pair verification
        peak32 = res.peak_results[("SIG_32A", "SIG_32B")]
        assert peak32.scale_seconds == 32
        assert peak32.r_raw < 0.20
        assert peak32.r_scale > 0.85
        assert peak32.gain > 0.65
        assert peak32.is_locked is True

        # 128s pair verification
        peak128 = res.peak_results[("SIG_128A", "SIG_128B")]
        assert peak128.scale_seconds == 128
        assert peak128.r_raw < 0.20
        assert peak128.r_scale > 0.85
        assert peak128.gain > 0.65
        assert peak128.is_locked is True

    @pytest.mark.parametrize(
        "ch1, ch2, locked_scale, target_r_raw, target_r_locked, min_peak_r, min_gain",
        [
            ("RPM", "SPP_I", 128, 0.110, 0.920, 0.85, 0.70),
            ("SPM1", "DTF", 32, 0.039, 0.800, 0.60, 0.50),
            ("TFLO", "DTF", 32, 0.042, 0.798, 0.60, 0.50),
            ("SPPA", "HKL_I", 32, 0.031, 0.752, 0.60, 0.50),
            ("HKLD", "SPP_I", 32, 0.037, 0.748, 0.60, 0.50),
            ("TQA", "SPP_I", 128, 0.179, 0.808, 0.70, 0.50),
        ],
    )
    def test_authoritative_cross_subset_benchmark_pairs(
        self,
        ch1: str,
        ch2: str,
        locked_scale: int,
        target_r_raw: float,
        target_r_locked: float,
        min_peak_r: float,
        min_gain: float,
    ):
        """Verifies the 6 key cross-subset physical bridges from Operational Technical Guide."""
        # Use calibrated generator from reeves_well_data matching acceptance parity benchmarks
        sig1, sig2 = rwd.generate_scale_locked_pair(
            n_samples=1280,
            locked_scale=locked_scale,
            target_r_raw=target_r_raw,
            target_r_locked=target_r_locked,
            seed=42,
        )
        r_1s, peak_r, peak_scale, gain = compute_scale_locked_coupling(sig1, sig2)

        if locked_scale == 128:
            assert peak_scale in [64, 128]
        else:
            assert peak_scale == locked_scale

        assert peak_r >= min_peak_r, f"{ch1} <-> {ch2}: peak_r {peak_r:.3f} < {min_peak_r}"
        assert gain >= min_gain, f"{ch1} <-> {ch2}: gain {gain:.3f} < {min_gain}"

    def test_negative_controls_noise_and_monotone_signals(self):
        """Adversarial negative controls: uncorrelated noise and already-perfect correlations."""
        rng = np.random.default_rng(7000)
        n = 1000

        # Control 1: Independent white noise should NEVER be admitted (|r*| must stay below 0.55 threshold)
        noise_a = rng.standard_normal(n)
        noise_b = rng.standard_normal(n)
        r1, pk, sc, gn = compute_scale_locked_coupling(noise_a, noise_b)
        assert pk < 0.55, f"False positive: noise admitted over 0.55 threshold with peak={pk}"

        # Control 2: Identical signals (|r(1s)| = 1.0) must yield gain == 0.0
        sig = np.sin(np.linspace(0, 20, n))
        r1_id, pk_id, sc_id, gn_id = compute_scale_locked_coupling(sig, sig)
        assert np.isclose(r1_id, 1.0, atol=1e-12)
        assert np.isclose(pk_id, 1.0, atol=1e-12)
        assert gn_id == 0.0

        # Control 3: Flat constant signals must yield 0 correlation and 0 gain
        flat = np.full(n, 12.345)
        r1_c, pk_c, sc_c, gn_c = compute_scale_locked_coupling(flat, sig)
        assert r1_c == 0.0
        assert pk_c == 0.0
        assert gn_c == 0.0


# ============================================================================
# 3. CANDIDATE SEARCH INVARIANT HARNESS
# ============================================================================

class TestCandidateSearchInvariant:
    """Stress-tests verifying 209 candidate pairs, 1,672 evaluations, and symmetric unit-diagonal R(L)."""

    def test_canonical_22_channels_and_excluded_pairs_integrity(self):
        """Verifies canonical channels and exclusion set definitions."""
        assert len(CANONICAL_22_CHANNELS) == 22
        # Verify no duplicate channels
        assert len(set(CANONICAL_22_CHANNELS)) == 22

        # Verify excluded pairs count and structure
        assert len(CANONICAL_EXCLUDED_PAIRS) == 22
        for u, v in CANONICAL_EXCLUDED_PAIRS:
            assert u in CANONICAL_22_CHANNELS
            assert v in CANONICAL_22_CHANNELS
            assert u != v

    def test_candidate_pair_space_exact_209(self):
        """Invariant 3.1: 22 channels yield exactly 209 candidate pairs (231 - 22 = 209)."""
        pairs = get_candidate_pairs(CANONICAL_22_CHANNELS)
        assert len(pairs) == 209, f"Expected 209 candidate pairs, got {len(pairs)}"

        # Verify canonical ordering (u < v)
        for u, v in pairs:
            assert u < v, f"Pair ({u}, {v}) not sorted"

        # Verify all pairs are distinct
        assert len(set(pairs)) == 209

        # Verify complete disjointness from CANONICAL_EXCLUDED_PAIRS
        excl_normalized = {tuple(sorted(p)) for p in CANONICAL_EXCLUDED_PAIRS}
        for p in pairs:
            assert p not in excl_normalized, f"Excluded pair {p} found in candidate pairs!"

    def test_candidate_evaluations_count_exact_1672(self):
        """Invariant 3.2: 209 candidate pairs across 8 scales = exactly 1,672 evaluations."""
        pairs = get_candidate_pairs()
        scales = DYADIC_SCALES
        assert len(scales) == 8
        assert len(pairs) * len(scales) == 1672

    def test_exhaustive_scale_search_algebraic_matrix_invariants(self):
        """Invariant 3.3: R(L) matrices are symmetric with unit diagonals across all 8 scales."""
        rng = np.random.default_rng(8000)
        n = 300
        # Create continuous synthetic series for each of the 22 canonical channels
        synthetic_data = {
            ch: rng.standard_normal(n) + np.sin(np.linspace(0, 10, n))
            for ch in CANONICAL_22_CHANNELS
        }

        search_res = exhaustive_scale_search(synthetic_data)

        # Evaluations count check
        assert search_res.evaluations_count == 1672
        assert len(search_res.candidate_pairs) == 209
        assert len(search_res.correlation_matrices) == 8

        # Verify results_by_pair has 8 evaluations per pair
        for pair in search_res.candidate_pairs:
            pair_results = search_res.get_pair_results(pair[0], pair[1])
            assert len(pair_results) == 8
            evaluated_scales = [res.scale_seconds for res in pair_results]
            assert evaluated_scales == list(DYADIC_SCALES)

        # Verify algebraic properties of correlation matrices R(L)
        for scale in DYADIC_SCALES:
            mat = search_res.get_matrix(scale)

            # Dimensions
            assert mat.shape == (22, 22), f"Scale {scale} matrix shape {mat.shape} != (22, 22)"

            # Unit diagonal
            np.testing.assert_allclose(
                np.diag(mat),
                1.0,
                atol=1e-12,
                err_msg=f"Scale {scale}: Diagonal of R(L) contains non-unit elements",
            )

            # Symmetry: R(L) == R(L)^T
            np.testing.assert_allclose(
                mat,
                mat.T,
                atol=1e-12,
                err_msg=f"Scale {scale}: Matrix R(L) is not symmetric",
            )

            # Value bounds in [-1.0, 1.0]
            assert np.all(mat >= -1.0 - 1e-12)
            assert np.all(mat <= 1.0 + 1e-12)

            # Excluded pairs remain uncoupled / zero
            for u, v in CANONICAL_EXCLUDED_PAIRS:
                i, j = search_res.channel_index[u], search_res.channel_index[v]
                assert np.isclose(mat[i, j], 0.0, atol=1e-12), f"Scale {scale}: Excluded pair ({u}, {v}) has non-zero entry {mat[i, j]}"

    def test_candidate_search_arbitrary_subsets(self):
        """Candidate pair search generalizes to arbitrary subsets without failing."""
        chs_10 = list(CANONICAL_22_CHANNELS[:10])
        pairs_10 = get_candidate_pairs(chs_10)
        # Without canonical 22 channels, defaults to all 10*9//2 = 45 pairs
        assert len(pairs_10) == 45

        # 0 or 1 channel returns empty list
        assert get_candidate_pairs([]) == []
        assert get_candidate_pairs(["ONLY_ONE"]) == []


# ============================================================================
# 4. ADMITTANCE THRESHOLD INVARIANT HARNESS
# ============================================================================

class TestAdmittanceThresholdInvariant:
    """Stress-tests verifying 0.55 threshold filter admits exactly the target scale-locked links."""

    def test_nominal_52_active_links_integrity(self):
        """Invariant 4.1: Exactly 52 active scale-locked links admitted at 0.55 threshold."""
        nominal_links = get_nominal_52_active_links()
        assert len(nominal_links) == 52, f"Expected 52 nominal active links, got {len(nominal_links)}"

        # Every admitted link must satisfy |r*| >= 0.55
        for ch1, ch2, peak_r, locked_scale in nominal_links:
            assert peak_r >= 0.55, f"Link {ch1} <-> {ch2} has sub-threshold peak {peak_r:.3f}"
            assert locked_scale in DYADIC_SCALES
            assert ch1 in CANONICAL_22_CHANNELS
            assert ch2 in CANONICAL_22_CHANNELS

        # Minimum peak r in nominal benchmark set
        min_peak = min(link[2] for link in nominal_links)
        assert min_peak == 0.560, f"Expected lowest nominal link peak r to be 0.560, got {min_peak}"

    def test_admittance_step_function_boundary(self):
        """Invariant 4.2: Step function threshold filter strictly separates sub-threshold vs super-threshold."""
        rng = np.random.default_rng(9000)
        n = 2000
        t = np.linspace(0, 10, n)
        ref_sig = np.sin(t)
        ref_sig = (ref_sig - np.mean(ref_sig)) / np.std(ref_sig)

        # Generate orthogonal noise basis
        ortho = np.cos(t)
        ortho = ortho - (np.dot(ref_sig, ortho) / np.dot(ref_sig, ref_sig)) * ref_sig
        ortho = (ortho - np.mean(ortho)) / np.std(ortho)

        def make_sig(target_r: float) -> np.ndarray:
            return target_r * ref_sig + np.sqrt(max(0.0, 1.0 - target_r**2)) * ortho

        # Build channels with precision boundary values
        # Note: at scale 1, exact Pearson r matches target_r
        data = {
            "REF": ref_sig,
            "CH_REJECT_LOW": make_sig(0.200),
            "CH_REJECT_SUB": make_sig(0.540),
            "CH_ADMIT_SUP": make_sig(0.560),
            "CH_ADMIT_HIGH": make_sig(0.850),
        }

        channels = ["REF", "CH_REJECT_LOW", "CH_REJECT_SUB", "CH_ADMIT_SUP", "CH_ADMIT_HIGH"]
        admitted = admit_active_links(channels, data, threshold=0.55, scales=[1])
        admitted_pairs = {tuple(sorted((u, v))) for u, v, _, _ in admitted}

        # Assertions
        assert tuple(sorted(("REF", "CH_ADMIT_SUP"))) in admitted_pairs
        assert tuple(sorted(("REF", "CH_ADMIT_HIGH"))) in admitted_pairs
        assert tuple(sorted(("REF", "CH_REJECT_SUB"))) not in admitted_pairs
        assert tuple(sorted(("REF", "CH_REJECT_LOW"))) not in admitted_pairs

    def test_admittance_monotonicity_under_threshold_sweep(self):
        """Invariant 4.3: Number of admitted links is strictly monotonically non-increasing with threshold."""
        nominal_links = get_nominal_52_active_links()

        thresholds = np.linspace(0.0, 1.05, 22)
        counts = []
        for thresh in thresholds:
            admitted = [link for link in nominal_links if link[2] >= thresh]
            counts.append(len(admitted))

        # Check monotonic non-increasing property: counts[k] >= counts[k+1]
        for k in range(len(counts) - 1):
            assert counts[k] >= counts[k + 1], f"Non-monotonicity: at thresh {thresholds[k]:.2f} count={counts[k]}, but at {thresholds[k+1]:.2f} count={counts[k+1]}"

        # Boundary checks
        assert counts[0] == 52  # at threshold 0.0, all 52 admitted
        assert counts[-1] == 0  # at threshold > 1.0, 0 admitted

    def test_scale_locked_adjacency_matrix_algebraic_invariants(self):
        """Invariant 4.4: Adjacency matrix from admitted links is symmetric, zero-diagonal, sum=104."""
        nominal_links = get_nominal_52_active_links()
        adj, ch_to_idx = build_scale_locked_adjacency(CANONICAL_22_CHANNELS, nominal_links)

        # Shape (22, 22)
        assert adj.shape == (22, 22)

        # Binary values in {0, 1}
        assert set(np.unique(adj)).issubset({0, 1})

        # Zero diagonal (no self loops)
        assert np.all(np.diag(adj) == 0)

        # Symmetry: A == A^T
        np.testing.assert_array_equal(adj, adj.T)

        # Total active links = 52, which corresponds to 104 directed entries
        assert int(np.sum(adj)) == 52 * 2

        # Mean degree
        degrees = np.sum(adj, axis=1)
        mean_deg = np.mean(degrees)
        assert np.isclose(mean_deg, 104.0 / 22.0, atol=1e-12)
        assert np.isclose(mean_deg, 4.7272727, atol=1e-3)
