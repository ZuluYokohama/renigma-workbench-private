"""Unit tests for Dyadic Multi-Scale Correlation Search & Scale-Locking Discovery.

Features 7 - 11 in PROJECT.md:
- F07: Oilfield Sensor Ingestion & Quarantine
- F08: Physical Subset Networks (S1 - S5)
- F09: Dyadic Multi-Scale Correlation Search (1s - 128s, 1,672 evaluations)
- F10: Scale-Locking Discovery & Gain Engine
- F11: Active Link Admittance Filtering (|r*| >= 0.55 yielding 52 active links)
"""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.inbound import ConfiguredNode, InboundNetwork, configure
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


class TestInboundPropertyAliases:
    """Verification of M2 inbound property aliases."""

    def test_configured_node_data_alias_for_state(self):
        """Ensure .data aliases .state on ConfiguredNode."""
        n = 50
        state = np.random.randn(n, 3)
        mode = np.random.randn(n)
        lm = np.random.randn(12, 3)
        node = ConfiguredNode(
            id="test_node",
            role="S1_Hoisting",
            lift="raw",
            state=state,
            mode=mode,
            landmarks=lm,
            native_dim=3,
            lifted_dim=3,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )
        assert hasattr(node, "data")
        np.testing.assert_array_equal(node.data, node.state)

    def test_configured_node_mode_1d_alias_for_mode(self):
        """Ensure .mode_1d aliases .mode on ConfiguredNode."""
        n = 50
        state = np.random.randn(n, 2)
        mode = np.random.randn(n)
        lm = np.random.randn(12, 2)
        node = ConfiguredNode(
            id="test_node",
            role="S2_Rotary",
            lift="raw",
            state=state,
            mode=mode,
            landmarks=lm,
            native_dim=2,
            lifted_dim=2,
            mean=(0.0, 0.0),
            std=(1.0, 1.0),
        )
        assert hasattr(node, "mode_1d")
        np.testing.assert_array_equal(node.mode_1d, node.mode)

    def test_inbound_network_holdout_mask_alias(self):
        """Ensure .holdout_mask aliases ~calibration on InboundNetwork."""
        n = 100
        t = np.arange(n, dtype=float)
        sources = {
            "s1": np.sin(0.1 * t),
            "s2": np.cos(0.1 * t),
            "s3": np.sin(0.05 * t),
        }
        net = configure(sources, calibration_frac=0.70)
        assert hasattr(net, "holdout_mask")
        np.testing.assert_array_equal(net.holdout_mask, ~net.calibration)
        assert int(np.sum(net.holdout_mask)) == net.n_rows - net.n_calibration


class TestDyadicWindows:
    """Verification of dyadic scale definitions and causal window aggregators."""

    def test_eight_dyadic_scales_sequence(self):
        assert DYADIC_SCALES == (1, 2, 4, 8, 16, 32, 64, 128)
        assert len(DYADIC_SCALES) == 8

    def test_dyadic_scale_labels(self):
        expected_labels = ("1s", "2s", "4s", "8s", "16s", "32s", "64s", "128s")
        assert DYADIC_SCALE_LABELS == expected_labels
        for scale, label in zip(DYADIC_SCALES, expected_labels):
            assert scale_to_label(scale) == label
            assert label_to_scale(label) == scale

    def test_boxcar_smooth_causal_invariance(self):
        """Future values must never leak into current smoothed sample."""
        n = 80
        t = np.arange(n, dtype=float)
        sig1 = np.sin(0.1 * t)
        sig2 = sig1.copy()
        sig2[40:] += 1000.0  # Shock injection at t=40

        for w in [2, 4, 8, 16, 32]:
            sm1 = boxcar_smooth(sig1, w)
            sm2 = boxcar_smooth(sig2, w)
            # Before the shock, all samples must be strictly identical
            np.testing.assert_allclose(sm1[:40], sm2[:40], atol=1e-12)

    def test_boxcar_smooth_exact_moving_average(self):
        sig = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
        sm = boxcar_smooth(sig, 3)
        assert len(sm) == len(sig)
        assert abs(sm[0] - 1.0) < 1e-9
        assert abs(sm[1] - (1.0 + 3.0) / 2.0) < 1e-9
        assert abs(sm[2] - (1.0 + 3.0 + 5.0) / 3.0) < 1e-9
        assert abs(sm[3] - (3.0 + 5.0 + 7.0) / 3.0) < 1e-9
        assert abs(sm[4] - (5.0 + 7.0 + 9.0) / 3.0) < 1e-9

    def test_boxcar_smooth_multidimensional(self):
        mat = np.column_stack([np.arange(10, dtype=float), np.arange(10, dtype=float) * 2])
        sm = boxcar_smooth(mat, 2)
        assert sm.shape == mat.shape
        assert abs(sm[1, 0] - 0.5) < 1e-9
        assert abs(sm[1, 1] - 1.0) < 1e-9

    def test_dyadic_window_aggregator_class(self):
        agg = DyadicWindowAggregator()
        sig = np.random.randn(200)
        res = agg.aggregate_series(sig)
        assert set(res.keys()) == set(DYADIC_SCALES)
        for s in DYADIC_SCALES:
            assert len(res[s]) == 200


class TestDyadicSearchSpace:
    """Verification of 209 candidate pairs and 1,672 candidate evaluations."""

    def test_canonical_22_channels_count(self):
        assert len(CANONICAL_22_CHANNELS) == 22

    def test_canonical_excluded_pairs_count(self):
        assert len(CANONICAL_EXCLUDED_PAIRS) == 22

    def test_candidate_pairs_exact_count_209(self):
        """22*21//2 - 22 = 231 - 22 = 209 candidate pairs."""
        pairs = get_candidate_pairs()
        assert len(pairs) == 209
        # Check uniqueness
        unique_pairs = set(pairs)
        assert len(unique_pairs) == 209
        # Ensure all channels in pairs are valid
        for u, v in pairs:
            assert u in CANONICAL_22_CHANNELS
            assert v in CANONICAL_22_CHANNELS
            assert u != v

    def test_candidate_evaluations_count_1672(self):
        """209 candidate pairs x 8 dyadic scales = 1,672 candidate combinations."""
        pairs = get_candidate_pairs()
        n_scales = len(DYADIC_SCALES)
        assert len(pairs) * n_scales == 1672

    def test_exhaustive_scale_search_execution(self):
        ds = rwd.generate_reeves_dataset(num_seconds=150, seed=42)
        active_data = {ch: ds[ch] for ch in CANONICAL_22_CHANNELS}
        search_res = exhaustive_scale_search(active_data)

        assert search_res.evaluations_count == 1672
        assert len(search_res.candidate_pairs) == 209
        assert len(search_res.correlation_matrices) == 8

        # Verify symmetric R(L) matrices with unit diagonal
        for scale in DYADIC_SCALES:
            mat = search_res.get_matrix(scale)
            assert mat.shape == (22, 22)
            np.testing.assert_allclose(mat, mat.T, atol=1e-12)
            np.testing.assert_allclose(np.diag(mat), 1.0, atol=1e-12)


class TestScaleLockingAndGain:
    """Verification of peak scale discovery and correlation gain Delta_r."""

    def test_correlation_gain_calculation_nominal(self):
        x = np.sin(np.linspace(0, 10, 200))
        y = x + np.random.normal(0, 0.1, 200)
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(x, y)
        assert r1s >= 0.0
        assert peak_r >= r1s
        assert abs(gain - (peak_r - r1s)) < 1e-9

    def test_scale_locking_rpm_sppi_benchmark(self):
        """Authoritative benchmark: RPM <-> SPP_I locks at 128s with Gain >= +0.70."""
        rpm, spp_i = rwd.generate_scale_locked_pair(
            1280, locked_scale=128, target_r_raw=0.110, target_r_locked=0.920, seed=42
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(rpm, spp_i)
        assert scale in [64, 128]
        assert peak_r > 0.85
        assert gain >= 0.70

    def test_scale_locking_spm1_dtf_benchmark(self):
        """Authoritative benchmark: SPM1 <-> DTF locks at 32s with Gain >= +0.50."""
        spm1, dtf = rwd.generate_scale_locked_pair(
            1280, locked_scale=32, target_r_raw=0.039, target_r_locked=0.800, seed=43
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(spm1, dtf)
        assert scale == 32
        assert peak_r >= 0.60
        assert gain >= 0.50

    def test_scale_locking_tflo_dtf_benchmark(self):
        """Authoritative benchmark: TFLO <-> DTF locks at 32s with Gain >= +0.50."""
        tflo, dtf = rwd.generate_scale_locked_pair(
            1280, locked_scale=32, target_r_raw=0.042, target_r_locked=0.798, seed=44
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(tflo, dtf)
        assert scale == 32
        assert peak_r >= 0.60
        assert gain >= 0.50

    def test_scale_locking_sppa_hkli_benchmark(self):
        """Authoritative benchmark: SPPA <-> HKL_I locks at 32s with Gain >= +0.50."""
        sppa, hkli = rwd.generate_scale_locked_pair(
            1280, locked_scale=32, target_r_raw=0.031, target_r_locked=0.752
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(sppa, hkli)
        assert scale == 32
        assert peak_r >= 0.60
        assert gain >= 0.50

    def test_scale_locking_hkld_sppi_benchmark(self):
        """Authoritative benchmark: HKLD <-> SPP_I locks at 32s with Gain >= +0.50."""
        hkld, sppi = rwd.generate_scale_locked_pair(
            1280, locked_scale=32, target_r_raw=0.037, target_r_locked=0.748
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(hkld, sppi)
        assert scale == 32
        assert peak_r >= 0.60
        assert gain >= 0.50

    def test_scale_locking_tqa_sppi_benchmark(self):
        """Authoritative benchmark: TQA <-> SPP_I locks at 128s with Gain >= +0.50."""
        tqa, sppi = rwd.generate_scale_locked_pair(
            1280, locked_scale=128, target_r_raw=0.179, target_r_locked=0.808, seed=47
        )
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(tqa, sppi)
        assert scale == 128
        assert peak_r >= 0.70
        assert gain >= 0.50


class TestActiveLinkAdmittance:
    """Verification of active link threshold admittance (|r*| >= 0.55)."""

    def test_nominal_52_active_links_count(self):
        """Authoritative specification: exactly 52 active scale-locked links admitted."""
        nominal_links = get_nominal_52_active_links()
        assert len(nominal_links) == 52
        for ch1, ch2, peak_r, locked_scale in nominal_links:
            assert peak_r >= 0.55
            assert locked_scale in DYADIC_SCALES
            assert ch1 in CANONICAL_22_CHANNELS
            assert ch2 in CANONICAL_22_CHANNELS

    def test_admit_active_links_threshold_filtering(self):
        ds = rwd.generate_reeves_dataset(num_seconds=400, seed=42)
        chs = CANONICAL_22_CHANNELS[:6]
        admitted_strict = admit_active_links(chs, ds, threshold=0.80)
        admitted_loose = admit_active_links(chs, ds, threshold=0.55)
        assert len(admitted_loose) >= len(admitted_strict)
        for _, _, r_val, _ in admitted_loose:
            assert r_val >= 0.55

    def test_build_scale_locked_adjacency(self):
        nominal_links = get_nominal_52_active_links()
        adj, ch_to_idx = build_scale_locked_adjacency(CANONICAL_22_CHANNELS, nominal_links)

        assert adj.shape == (22, 22)
        # Symmetry check
        np.testing.assert_array_equal(adj, adj.T)
        # Zero diagonal check
        assert np.all(np.diag(adj) == 0)
        # Exactly 52 active edges (104 non-zero elements)
        assert int(np.sum(adj)) == 52 * 2


class TestMultiscaleBoundaries:
    """Edge cases, degeneracies, and limit conditions."""

    def test_zero_variance_signal(self):
        constant = np.full(100, 5.0)
        sig = np.sin(np.linspace(0, 10, 100))
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(constant, sig)
        assert r1s == 0.0
        assert peak_r == 0.0
        assert gain == 0.0

    def test_empty_signals(self):
        empty = np.array([], dtype=float)
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(empty, empty)
        assert r1s == 0.0
        assert peak_r == 0.0
        assert gain == 0.0

    def test_single_sample_signal(self):
        single = np.array([42.0])
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(single, single)
        assert r1s == 0.0
        assert peak_r == 0.0
        assert gain == 0.0

    def test_perfect_correlation_gain_zero(self):
        sig = np.sin(np.linspace(0, 10, 100))
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(sig, sig)
        assert abs(r1s - 1.0) < 1e-9
        assert abs(peak_r - 1.0) < 1e-9
        assert gain == 0.0

    def test_scale_larger_than_dataset(self):
        short_sig = np.random.randn(20)
        r1s, peak_r, scale, gain = compute_scale_locked_coupling(short_sig, short_sig, scales=[64, 128])
        assert scale in [1, 2, 4, 8, 16] or scale <= 20
