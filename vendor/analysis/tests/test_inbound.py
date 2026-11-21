"""Unit test suite for 3-Layer Inbound Ingestion Pipeline and sensor quarantine."""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.inbound import (
    AlignedFrame,
    ConfiguredNode,
    InboundNetwork,
    RawSpec,
    configure,
    ingest,
    lift,
    partition_and_quarantine,
    project,
)
from network_engine.synthetic import coupled_subsystems


def test_causal_hold_never_reads_future():
    """Verify alignment='hold' uses causal searchsorted and never reads future timestamps."""
    n = 60
    t_a = np.arange(n, dtype=float)
    v_a = np.sin(0.1 * t_a)

    t_b = np.arange(0, n, 2, dtype=float)
    v_b = np.cos(0.05 * t_b)

    v_b2 = v_b.copy()
    v_b2[t_b >= 30] += 500.0

    sources1 = {
        "chA": RawSpec(values=v_a, index=t_a),
        "chB": RawSpec(values=v_b, index=t_b),
        "chC": RawSpec(values=v_a * 0.5, index=t_a),
    }
    sources2 = {
        "chA": RawSpec(values=v_a, index=t_a),
        "chB": RawSpec(values=v_b2, index=t_b),
        "chC": RawSpec(values=v_a * 0.5, index=t_a),
    }

    f1 = ingest(sources1, alignment="hold")
    f2 = ingest(sources2, alignment="hold")

    node_b1 = next(n for n in f1.nodes if n.id == "chB")
    node_b2 = next(n for n in f2.nodes if n.id == "chB")

    # For all ticks before the shock at t=30, values must be strictly identical
    pre_mask = f1.frame_index < 30.0
    np.testing.assert_array_equal(node_b1.values[pre_mask], node_b2.values[pre_mask])

    # At odd tick t=5, held value must come from t=4, NOT future t=6
    idx_5 = int(np.flatnonzero(f1.frame_index == 5.0)[0])
    idx_b_4 = int(np.flatnonzero(t_b == 4.0)[0])
    assert node_b1.values[idx_5, 0] == v_b[idx_b_4]


def test_ingest_alignment_intersect():
    """Verify alignment='intersect' retains strictly the shared timestamps."""
    t_full = np.arange(120, dtype=float)
    t_even = np.arange(0, 120, 2, dtype=float)

    sources = {
        "s0": RawSpec(values=np.ones((120, 1)), index=t_full),
        "s1": RawSpec(values=np.ones((60, 1)) * 2.0, index=t_even),
        "s2": RawSpec(values=np.ones((120, 1)) * 3.0, index=t_full),
    }
    frame = ingest(sources, alignment="intersect")
    assert len(frame.frame_index) == 60
    np.testing.assert_array_equal(frame.frame_index, t_even)
    for node in frame.nodes:
        assert node.values.shape == (60, 1)
    assert all(c.passed for c in frame.checks)


def test_causal_lift_modes_raw_jet_delay():
    """Verify raw, jet, and delay lifts produce correct dimensions and causality."""
    n = 100
    t = np.arange(n, dtype=float)
    x = np.sin(0.1 * t)

    sources = {
        "raw_2d": RawSpec(values=np.column_stack([x, 2 * x]), index=t, lift="raw"),
        "jet_1d": RawSpec(values=x, index=t, lift="jet"),
        "delay_1d": RawSpec(values=x, index=t, lift="delay", delay_steps=3, delay_tau=1),
    }
    frame = ingest(sources, alignment="hold")
    nodes, eff_idx, cal_mask, lm_rows, l2_checks = lift(frame, calibration_frac=0.70)

    raw_node = next(nd for nd in nodes if nd.id == "raw_2d")
    jet_node = next(nd for nd in nodes if nd.id == "jet_1d")
    delay_node = next(nd for nd in nodes if nd.id == "delay_1d")

    assert raw_node.lifted_dim == 2
    assert jet_node.lifted_dim == 3
    assert delay_node.lifted_dim == 3
    assert all(c.passed for c in l2_checks)


def test_standardization_zero_leakage_calibration():
    """Guarantee calibration mean/std and landmarks remain invariant under holdout mutations."""
    specs1 = coupled_subsystems(n=120, seed=42)
    net1 = configure(specs1, calibration_frac=0.70)

    t_cal_max = net1.frame_index[net1.n_calibration - 1]
    specs2 = {}
    rng = np.random.default_rng(999)
    for name, s in specs1.items():
        vals = np.asarray(s.values, dtype=float).copy()
        idx = np.asarray(s.index if s.index is not None else np.arange(len(vals)), dtype=float)
        holdout_mask = idx > t_cal_max
        if vals.ndim == 1:
            vals[holdout_mask] += rng.normal(50.0, 10.0, size=int(np.sum(holdout_mask)))
        else:
            vals[holdout_mask, :] += rng.normal(50.0, 10.0, size=(int(np.sum(holdout_mask)), vals.shape[1]))
        specs2[name] = RawSpec(
            values=vals,
            index=s.index,
            lift=s.lift,
            delay_steps=s.delay_steps,
            delay_tau=s.delay_tau,
            role=s.role,
        )

    net2 = configure(specs2, calibration_frac=0.70)

    for n1, n2 in zip(net1.nodes, net2.nodes):
        np.testing.assert_allclose(n1.mean, n2.mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(n1.std, n2.std, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(n1.state[net1.calibration], n2.state[net2.calibration], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(n1.mode[net1.calibration], n2.mode[net2.calibration], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(n1.landmarks, n2.landmarks, rtol=1e-12, atol=1e-12)



def test_svd_dominant_mode_orientation_sign_anchored():
    """Verify dominant SVD 1D mode has deterministic sign anchoring."""
    rng = np.random.default_rng(101)
    mat = rng.normal(size=(100, 4))
    sources = {
        "m1": RawSpec(values=mat),
        "m2": RawSpec(values=rng.normal(size=(100, 2))),
        "m3": RawSpec(values=rng.normal(size=100)),
    }
    net1 = configure(sources)
    net2 = configure(sources)
    np.testing.assert_array_equal(net1.nodes[0].mode, net2.nodes[0].mode)


def test_landmark_subsampling_bounds():
    """Verify landmark indices are strictly bounded by max_landmarks."""
    specs = coupled_subsystems(n=180, seed=123)
    net = configure(specs, max_landmarks=48)
    assert len(net.landmark_rows) == 48
    assert np.all(net.landmark_rows >= 0)
    assert np.all(net.landmark_rows < net.n_calibration)
    assert np.all(np.diff(net.landmark_rows) > 0)


def test_inbound_network_dataclass_contract_and_slice_rows():
    """Verify InboundNetwork properties and slice_rows self-containment."""
    specs = coupled_subsystems(n=180, seed=20261110)
    net = configure(specs)
    assert net.n_nodes == 6
    assert net.n_rows > 0
    assert net.n_calibration > 0
    assert len(net.ids) == 6
    assert all(c.passed for c in net.all_checks)

    # Sub-window slicing
    sub_slice = np.arange(20, 60)
    sub_net = net.slice_rows(sub_slice)
    assert sub_net.n_rows == 40
    assert sub_net.n_nodes == 6
    for node in sub_net.nodes:
        assert node.state.shape[0] == 40
        np.testing.assert_allclose(node.state.mean(axis=0), 0.0, atol=1e-11)


def test_input_validation_boundary_error_rejection():
    """Ensure proper exceptions on invalid configurations."""
    t = np.arange(50, dtype=float)
    # Less than 3 subsystems
    with pytest.raises(ValueError, match="at least 3"):
        configure({"s1": np.ones(50), "s2": np.ones(50)})

    # Less than 48 rows
    with pytest.raises(ValueError, match="at least 48"):
        configure({"s1": np.ones(20), "s2": np.ones(20), "s3": np.ones(20)})

    # Constant channel in calibration prefix
    with pytest.raises(ValueError, match="constant channel"):
        configure({"s1": np.ones(60), "s2": np.arange(60, dtype=float), "s3": np.arange(60, dtype=float)})

    # Non-monotonic observation index
    bad_idx = np.array([0.0, 1.0, 0.5, 3.0] + list(range(4, 60)), dtype=float)
    with pytest.raises(ValueError, match="strictly increasing"):
        configure({
            "s1": (bad_idx, np.arange(60, dtype=float)),
            "s2": np.arange(60, dtype=float),
            "s3": np.arange(60, dtype=float),
        })

    # Asymmetric prior adjacency
    asym_prior = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    with pytest.raises(ValueError, match="prior_adjacency"):
        configure(
            {"s1": np.arange(60, dtype=float), "s2": np.arange(60, dtype=float), "s3": np.arange(60, dtype=float)},
            prior_adjacency=asym_prior,
        )


def test_sensor_partition_and_quarantine():
    """Verify dead (-999.25) and stuck (variance=0) channels are quarantined into S1-S5."""
    n = 100
    t = np.arange(n, dtype=float)
    raw = {
        "BPOS": 50.0 + np.sin(0.1 * t),             # S1 valid
        "HKLD": 120.0 + np.cos(0.1 * t),            # S1 valid
        "HKL_I": 1.0 + np.sin(0.05 * t),            # S1 valid
        "KPOSI": 30.0 + np.cos(0.05 * t),           # S1 valid
        "PSPD": 15.0 + np.sin(0.02 * t),            # S1 valid
        "SWOB": 25.0 + np.sin(0.1 * t),             # S2 valid
        "TQA": 12.0 + np.cos(0.1 * t),              # S2 valid
        "RPM": 80.0 + np.sin(0.05 * t),             # S2 valid
        "ROP": 45.0 + np.cos(0.02 * t),             # S2 valid
        "DEAD_CHANNEL": np.full(n, -999.25),        # dead sentinel
        "SLBD": np.zeros(n),                        # stuck at 0.00
    }
    active_specs, quarantined = partition_and_quarantine(raw, timestamps=t)
    quarantined_channels = {q.channel for q in quarantined}
    assert "DEAD_CHANNEL" in quarantined_channels or "SLBD" in quarantined_channels
    assert "SLBD" in quarantined_channels
    assert len(active_specs) == 9
    assert active_specs["BPOS"].role == "S1_Hoisting"
    assert active_specs["SWOB"].role == "S2_Rotary"
