"""Empirical White-Box Adversarial Hardening Test Suite (Tier 5).

Milestone: M6 (Tier 5 Core Hardening)
Target Packages:
- network_engine/core/      (EquationGraph, Check invariants, typed ports, topology)
- network_engine/inbound/   (Ingest, causal hold, lift, project, sensor quarantine)
- network_engine/affinity/  (NMI, Tikhonov partial precision, RBF geometry, GF(2) homology)
- network_engine/spectral/  (Laplacian, random-walk transition, diffusion map, cuts, islands)
- network_engine/sheaf/     (Cellular sheaf, stalks, cocycle verification, Dijkstra unfolding)
- network_engine/meta/      (ScanBudget, rank_corr ties, consensus network, HMAC-SHA256 sealing)
"""
from __future__ import annotations

import hashlib
import hmac
import numpy as np
import pytest
from types import SimpleNamespace

# Core package
from network_engine.core import (
    ALL_PORTS,
    EquationGraph,
    InvariantViolationError,
    Node,
    assert_all_passed,
    betti_numbers,
    clique_complex,
    euler_characteristic,
    interlayer_persistence,
    scanner_graph,
)
from network_engine.core.checks import (
    Check,
    check_causal_frame,
    check_entropy_identity,
    check_laplacian,
    check_strictly_increasing,
    check_symmetric_matrix,
)

# Inbound package
from network_engine.inbound import (
    AlignedFrame,
    ConfiguredNode,
    InboundNetwork,
    RawSpec,
    configure,
    ingest,
    lift,
    project,
)
from network_engine.inbound.sensors import (
    CHANNEL_ALIASES,
    SUBSETS,
    partition_and_quarantine,
    sanitize_channel_name,
)

# Affinity package
from network_engine.affinity import (
    geometry_affinity,
    homological_affinity,
    local_clique_complex,
    mi_affinity,
    precision_partial,
)
from network_engine.affinity.geometry import pairwise_distance
from network_engine.affinity.mi import mutual_information, quantile_bins

# Spectral package
from network_engine.spectral import (
    backbone_betti,
    knn_support,
    ncut,
    spectral_map,
    subsystem_diffusion_map,
    subsystem_eigenmap,
    subsystem_laplacian,
    subsystem_spectral_cut,
    subsystem_transition,
    topological_map,
)
from network_engine.spectral.cuts import count_components
from network_engine.spectral.islands import connected_labels

# Sheaf package
from network_engine.sheaf import (
    CocycleResult,
    ProcessEdge,
    ProcessGraph,
    ProcessNode,
    StructureMorphism,
    StructureStalk,
    align_residue_numbering,
    build_toy_bead_chain_sheaf,
    find_minimum_cost_unfolding_path,
    rank_unfolding_paths,
    score_unfolding_path,
    validate_morphism_alignment,
    verify_loop_closure,
)

# Meta package
from network_engine.meta import (
    ConsensusEdge,
    ConsensusNetwork,
    EvidenceSeal,
    ScanBudget,
    SplitStabilityResult,
    build_consensus_network,
    canonical_json_seal,
    canonical_serialize,
    compute_correlation_matrix,
    compute_key_id,
    compute_network_stability,
    create_evidence_seal,
    matrix_upper_tri_vector,
    rank_corr,
    recursive_split_stability,
    split_half_stability,
    verify_evidence_seal,
    verify_json_seal,
)


# =============================================================================
# 1. Core Package Adversarial Hardening
# =============================================================================
class TestTier5_CoreGraphAndChecks:
    """Stress tests for EquationGraph, DAG traversal, dangling ports, and Check invariants."""

    def test_equation_graph_cycle_detection_and_termination(self):
        """Verify EquationGraph DFS terminates and avoids cycles on cyclic operator graphs."""
        nodes = {
            "b": Node("b", "b", "", "", "", "boundary", (), "ensemble"),
            "op1": Node("op1", "op1", "", "", "", "operator", ("ensemble",), "type_A"),
            "op2": Node("op2", "op2", "", "", "", "operator", ("type_A",), "type_B"),
            "op3_cycle": Node("op3_cycle", "op3_cycle", "", "", "", "operator", ("type_B",), "type_A"),
            "op4_sink": Node("op4_sink", "op4_sink", "", "", "", "operator", ("type_B",), "relation_map"),
        }
        graph = EquationGraph(nodes, boundary_types=("ensemble",), sink_type="relation_map")
        chains = graph.chains(max_len=8)

        # op3_cycle would cycle back to type_A; chains must terminate and exclude cyclic repeats
        assert len(chains) == 1
        assert chains[0] == ("op1", "op2", "op4_sink")
        for c in chains:
            assert len(c) == len(set(c)), f"Chain contains duplicate nodes: {c}"

    def test_equation_graph_dangling_port_exclusion(self):
        """Verify operator branches with unconsumed intermediate terms are rejected from chains."""
        nodes = {
            "b": Node("b", "b", "", "", "", "boundary", (), "ensemble"),
            "op_valid": Node("op_valid", "op_valid", "", "", "", "operator", ("ensemble",), "affinity"),
            "op_dangling": Node("op_dangling", "op_dangling", "", "", "", "operator", ("ensemble",), "unused_port"),
            "sink": Node("sink", "sink", "", "", "", "operator", ("affinity",), "relation_map"),
        }
        graph = EquationGraph(nodes, boundary_types=("ensemble",), sink_type="relation_map")
        chains = graph.chains(max_len=8)

        # op_dangling must never appear in any valid complete chain to relation_map
        assert len(chains) == 1
        assert chains[0] == ("op_valid", "sink")
        assert all("op_dangling" not in c for c in chains)

    def test_equation_graph_unsatisfiable_inputs_exclusion(self):
        """Operators requiring unproduced ports are never scheduled."""
        nodes = {
            "b": Node("b", "b", "", "", "", "boundary", (), "ensemble"),
            "op_unreachable": Node("op_unreachable", "op_unreachable", "", "", "", "operator", ("ghost_port",), "relation_map"),
        }
        graph = EquationGraph(nodes, boundary_types=("ensemble",), sink_type="relation_map")
        chains = graph.chains(max_len=6)
        assert chains == []

    def test_equation_graph_disconnected_components_and_adjacency(self):
        """EquationGraph handles disconnected subgraphs and isolated nodes in adjacency matrix."""
        nodes = {
            "b": Node("b", "b", "", "", "", "boundary", (), "ensemble"),
            "op1": Node("op1", "op1", "", "", "", "operator", ("ensemble",), "relation_map"),
            "iso_a": Node("iso_a", "iso_a", "", "", "", "operator", ("orphan_in",), "orphan_out"),
            "iso_b": Node("iso_b", "iso_b", "", "", "", "operator", ("orphan_out",), "orphan_end"),
            "isolated_island": Node("isolated_island", "isolated_island", "", "", "", "operator", ("alone_in",), "alone_out"),
        }
        graph = EquationGraph(nodes, boundary_types=("ensemble",), sink_type="relation_map")
        chains = graph.chains()
        assert chains == [("op1",)]

        ids, adj = graph.adjacency()
        assert ids == sorted(nodes.keys())
        assert adj.shape == (5, 5)
        np.testing.assert_array_equal(adj, adj.T)
        # Isolated island has zero connections
        iso_idx = ids.index("isolated_island")
        assert float(adj[iso_idx].sum()) == 0.0

    def test_node_execution_missing_function_or_inputs(self):
        """Verify Node.run raises expected runtime exceptions on missing callable or state keys."""
        node_no_fn = Node("n1", "n1", "", "", "", "operator", ("ensemble",), "affinity", fn=None)
        with pytest.raises(RuntimeError, match="has no executable function"):
            node_no_fn.run({"ensemble": 123})

        def dummy_fn(x):
            return x * 2, []

        node_missing_input = Node("n2", "n2", "", "", "", "operator", ("required_port",), "affinity", fn=dummy_fn)
        with pytest.raises(KeyError):
            node_missing_input.run({"other_port": 123})

    def test_check_violation_cascade_multi_failure(self):
        """Verify assert_all_passed aggregates all error-severity failures into InvariantViolationError."""
        c1 = Check("invar_alpha", False, "diverged by 1.25", severity="error")
        c2 = Check("invar_beta", False, "singular matrix", severity="error")
        c3 = Check("invar_gamma", True, "ok", severity="error")
        c_warn = Check("invar_warn", False, "minor deviation", severity="warning")
        c_info = Check("invar_info", False, "telemetry only", severity="info")

        # Warnings and info alone do not raise
        assert_all_passed([c3, c_warn, c_info])

        # Multiple error failures raise InvariantViolationError with full cascade
        with pytest.raises(InvariantViolationError) as exc_info:
            assert_all_passed([c1, c2, c3, c_warn, c_info], context="AdversarialTest")

        err = exc_info.value
        assert len(err.failed_checks) == 2
        assert err.failed_checks == [c1, c2]
        assert "invar_alpha" in str(err)
        assert "invar_beta" in str(err)
        assert "diverged by 1.25" in str(err)
        assert "[AdversarialTest]" in str(err)

    def test_check_strictly_increasing_edge_cases(self):
        """Edge cases of check_strictly_increasing."""
        # Empty array
        assert not check_strictly_increasing(np.array([])).passed
        # Single element array is valid (trivally strictly increasing)
        assert check_strictly_increasing(np.array([42.0])).passed
        # Constant / duplicate elements fail
        assert not check_strictly_increasing(np.array([1.0, 2.0, 2.0, 3.0])).passed
        # Reverse decreasing elements fail
        assert not check_strictly_increasing(np.array([5.0, 4.0, 3.0])).passed
        # Array with NaN or Inf fails
        assert not check_strictly_increasing(np.array([1.0, np.nan, 3.0])).passed
        assert not check_strictly_increasing(np.array([1.0, np.inf, 3.0])).passed

    def test_check_symmetric_matrix_edge_cases(self):
        """Edge cases of check_symmetric_matrix."""
        # Empty matrix
        empty_checks = check_symmetric_matrix(np.zeros((0, 0)))
        assert all(c.passed for c in empty_checks)

        # Asymmetric matrix
        asym = np.array([[0.0, 1.0], [0.0, 0.0]])
        asym_checks = check_symmetric_matrix(asym)
        assert not any(c.name == "symmetric_zero_diagonal" and c.passed for c in asym_checks)

        # Non-zero diagonal
        nonzero_diag = np.array([[0.5, 0.2], [0.2, 0.0]])
        nonzero_checks = check_symmetric_matrix(nonzero_diag)
        assert not any(c.name == "symmetric_zero_diagonal" and c.passed for c in nonzero_checks)

        # Negative weights
        neg = np.array([[0.0, -0.5], [-0.5, 0.0]])
        neg_checks = check_symmetric_matrix(neg)
        assert not any(c.name == "nonnegative_finite_weights" and c.passed for c in neg_checks)

        # Weight exceeding upper bound
        excess = np.array([[0.0, 1.5], [1.5, 0.0]])
        excess_checks = check_symmetric_matrix(excess, upper_bound=1.0)
        assert not any(c.name == "weights_bounded" and c.passed for c in excess_checks)

    def test_check_laplacian_edge_cases(self):
        """Edge cases of check_laplacian."""
        # Empty 0x0
        lap_0 = check_laplacian(np.zeros((0, 0)), np.zeros((0, 0)))
        assert all(c.passed for c in lap_0)

        # Single node 1x1 Laplacian
        lap_1 = check_laplacian(np.zeros((1, 1)), np.zeros((1, 1)))
        assert all(c.passed for c in lap_1)

        # Disconnected 2-node Laplacian
        w_disc = np.zeros((2, 2))
        lap_disc = np.zeros((2, 2))
        lap_disc_checks = check_laplacian(lap_disc, w_disc)
        assert all(c.passed for c in lap_disc_checks)


# =============================================================================
# 2. Inbound Package Adversarial Hardening
# =============================================================================
class TestTier5_InboundAdversarial:
    """Stress tests for irregular sampling, degenerate signals, and sensor quarantine."""

    def test_ingest_irregular_heterogeneous_timestamps(self):
        """Causal forward-hold alignment correctly handles non-uniform, irregularly sampled streams."""
        rng = np.random.default_rng(2026)
        # 3 channels sampled irregularly at different times
        t_a = np.sort(np.unique(rng.uniform(0.0, 100.0, 100)))
        t_b = np.sort(np.unique(rng.uniform(0.0, 100.0, 80)))
        t_c = np.sort(np.unique(rng.uniform(0.0, 100.0, 95)))

        v_a = np.sin(0.1 * t_a)
        v_b = np.cos(0.08 * t_b)
        v_c = np.sin(0.05 * t_c)

        sources = {
            "ch_A": RawSpec(values=v_a, index=t_a),
            "ch_B": RawSpec(values=v_b, index=t_b),
            "ch_C": RawSpec(values=v_c, index=t_c),
        }
        frame = ingest(sources, alignment="hold")
        assert len(frame.frame_index) >= 48
        assert all(c.passed for c in frame.checks)

        # Verify no lookahead: at any grid tick, aligned value equals observation at t <= grid
        for node, (raw_t, raw_v) in zip(frame.nodes, [(t_a, v_a), (t_b, v_b), (t_c, v_c)]):
            for tick_idx, tick_time in enumerate(frame.frame_index):
                valid_prior = raw_t[raw_t <= tick_time]
                assert len(valid_prior) > 0
                latest_prior_idx = len(valid_prior) - 1
                assert node.values[tick_idx, 0] == raw_v[latest_prior_idx]

    def test_ingest_disjoint_timestamp_intervals_rejected(self):
        """Subsystems with disjoint time windows (no shared coverage) raise ValueError."""
        sources = {
            "s1": RawSpec(values=np.ones(60), index=np.arange(0, 60, dtype=float)),
            "s2": RawSpec(values=np.ones(60), index=np.arange(100, 160, dtype=float)),
            "s3": RawSpec(values=np.ones(60), index=np.arange(200, 260, dtype=float)),
        }
        with pytest.raises(ValueError, match="need at least 48"):
            ingest(sources, alignment="hold")

    def test_ingest_truncated_signals_rejected(self):
        """Fewer than min_rows (48) observations is rejected with ValueError."""
        sources = {
            "s1": np.ones(30),
            "s2": np.ones(30),
            "s3": np.ones(30),
        }
        with pytest.raises(ValueError, match="need at least 48"):
            ingest(sources, min_rows=48)

    def test_ingest_degenerate_signals_rejected(self):
        """Reject non-increasing indices, NaNs in index, or fewer than 3 subsystems."""
        t = np.arange(50, dtype=float)
        # Less than 3 subsystems
        with pytest.raises(ValueError, match="need at least 3"):
            ingest({"s1": np.ones(50), "s2": np.ones(50)})

        # Non-string or empty name
        with pytest.raises(ValueError, match="non-empty strings"):
            ingest({"": np.ones(50), "s2": np.ones(50), "s3": np.ones(50)})

        # Non-increasing index
        bad_idx = np.array([0, 1, 1, 3] + list(range(4, 50)), dtype=float)
        with pytest.raises(ValueError, match="strictly increasing"):
            ingest({"s1": (bad_idx, np.ones(50)), "s2": np.ones(50), "s3": np.ones(50)})

    def test_lift_mixed_modes_on_irregular_frame(self):
        """Test combinations of jet, delay, and raw lifts on an irregular aligned frame."""
        rng = np.random.default_rng(99)
        t = np.sort(np.unique(rng.uniform(0.0, 150.0, 120)))
        x = np.sin(0.08 * t)

        sources = {
            "raw_sub": RawSpec(values=x, index=t, lift="raw"),
            "jet_sub": RawSpec(values=x, index=t, lift="jet"),
            "delay_sub": RawSpec(values=x, index=t, lift="delay", delay_steps=4, delay_tau=2),
        }
        frame = ingest(sources, alignment="hold")
        nodes, eff_idx, cal_mask, lm_rows, l2_checks = lift(frame, calibration_frac=0.70)

        assert all(c.passed for c in l2_checks)
        raw_node = next(n for n in nodes if n.id == "raw_sub")
        jet_node = next(n for n in nodes if n.id == "jet_sub")
        delay_node = next(n for n in nodes if n.id == "delay_sub")

        assert raw_node.lifted_dim == 1
        assert jet_node.lifted_dim == 3
        assert delay_node.lifted_dim == 4

        # Zero leakage: calibration prefix has mean zero
        for n in nodes:
            np.testing.assert_allclose(n.state[cal_mask].mean(axis=0), 0.0, atol=1e-10)

    def test_lift_constant_channel_in_calibration_prefix_rejected(self):
        """Zero variance in calibration prefix triggers ValueError."""
        t = np.arange(100, dtype=float)
        sources = {
            "s_const": RawSpec(values=np.full(100, 50.0), index=t),
            "s_var1": RawSpec(values=np.sin(t), index=t),
            "s_var2": RawSpec(values=np.cos(t), index=t),
        }
        frame = ingest(sources)
        with pytest.raises(ValueError, match="constant channel in calibration prefix"):
            lift(frame)

    def test_inbound_network_slice_rows_irregular_subwindows(self):
        """InboundNetwork.slice_rows re-standardizes sub-windows with full calibration."""
        rng = np.random.default_rng(101)
        t = np.arange(120, dtype=float)
        sources = {
            "s1": np.sin(0.1 * t) + rng.normal(0, 0.05, 120),
            "s2": np.cos(0.05 * t) + rng.normal(0, 0.05, 120),
            "s3": np.sin(0.02 * t) + rng.normal(0, 0.05, 120),
        }
        net = configure(sources)

        # Slice non-contiguous or short sub-window
        slice_idx = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85])
        sub_net = net.slice_rows(slice_idx)
        assert sub_net.n_rows == len(slice_idx)
        assert sub_net.n_nodes == 3
        assert sub_net.n_calibration == len(slice_idx)
        for n in sub_net.nodes:
            np.testing.assert_allclose(n.state.mean(axis=0), 0.0, atol=1e-10)

    def test_sensor_quarantine_exhaustive_edge_cases(self):
        """Verify partition_and_quarantine handles 100% NaN/Inf, sentinel -999.25, stuck, and aliased channels."""
        n = 100
        t = np.arange(n, dtype=float)
        raw = {
            "BLOCK_POS": 45.0 + np.sin(0.1 * t),          # S1 Hoisting alias -> BPOS
            "ROTARY_SPEED": 60.0 + np.cos(0.05 * t),      # S2 Rotary alias -> RPM
            "STANDPIPE_PRESSURE": 2500.0 + np.sin(0.02 * t), # S3 Hydraulics alias -> SPPA
            "TOOLFACE": 180.0 + np.cos(0.1 * t),         # S5 Telemetry alias -> DTF
            "DEPT": 5000.0 + 0.1 * t,                    # S4 Depth canonical
            "ALL_NAN": np.full(n, np.nan),               # 100% null
            "ALL_INF": np.full(n, np.inf),               # 100% inf
            "DEAD_SENTINEL": np.full(n, -999.25),        # 100% sentinel
            "MAJORITY_SENTINEL": np.where(np.arange(n) < 60, -999.25, 10.0), # 60% null >= 50%
            "SPARSE_NULL_BPOS": np.where(np.arange(n) % 10 == 0, -999.25, 50.0 + np.sin(0.1 * t)), # 10% null
            "STUCK_ZERO_VAR": np.full(n, 77.0),          # var = 0
            "NEAR_ZERO_VAR": np.full(n, 12.0) + np.random.normal(0, 1e-8, n), # var ~ 1e-16 <= 1e-12
            "SINGLE_VALID": np.array([42.0] + [np.nan] * (n - 1)), # 1 valid row
            "UNKNOWN_CATALOG": 100.0 + np.sin(t),        # valid data but not S1-S5
        }
        # Re-assign SPARSE_NULL_BPOS to valid S1 channel BDEP to test interpolation
        raw["BDEP"] = raw.pop("SPARSE_NULL_BPOS")

        active_specs, quarantined = partition_and_quarantine(raw, timestamps=t)

        quarantined_dict = {q.channel: q.reason for q in quarantined}
        assert "ALL_NAN" in quarantined_dict
        assert "ALL_INF" in quarantined_dict
        assert "DEAD_SENTINEL" in quarantined_dict
        assert "MAJORITY_SENTINEL" in quarantined_dict
        assert "STUCK_ZERO_VAR" in quarantined_dict
        assert "NEAR_ZERO_VAR" in quarantined_dict
        assert "SINGLE_VALID" in quarantined_dict

        # Canonical aliases sanitized
        assert "BPOS" in active_specs
        assert "RPM" in active_specs
        assert "SPPA" in active_specs
        assert "DTF" in active_specs
        assert "DEPT" in active_specs
        assert "BDEP" in active_specs

        # Unknown catalog sensor omitted from active without error
        assert "UNKNOWN_CATALOG" not in active_specs

        # Sparse nulls in BDEP were cleanly interpolated without remaining sentinels or NaNs
        bdep_vals = active_specs["BDEP"].values
        assert not np.any(np.isnan(bdep_vals))
        assert not np.any(np.isclose(bdep_vals, -999.25))


# =============================================================================
# 3. Affinity Package Adversarial Hardening
# =============================================================================
class TestTier5_AffinityAdversarial:
    """Stress tests for NMI, regularized precision partial correlation, RBF geometry, and GF(2) homology."""

    def test_mi_uniform_and_constant_signals(self):
        """Mutual information handles completely constant signals without division by zero or NaN."""
        n_samples = 60
        mask = np.ones(n_samples, dtype=bool)

        const_v = np.full(n_samples, 42.0)
        norm_v = np.linspace(0.0, 1.0, n_samples)

        qb_const = quantile_bins(const_v, mask, q=4)
        qb_norm = quantile_bins(norm_v, mask, q=4)

        mi, hx, hy, hxy = mutual_information(qb_const, qb_norm)
        assert mi == 0.0
        assert hx == 0.0
        assert hy > 0.0
        # Shannon entropy identity holds
        assert abs(mi - (hx + hy - hxy)) < 1e-9

        # Full mi_affinity with a constant node in ensemble
        n1 = SimpleNamespace(mode=const_v)
        n2 = SimpleNamespace(mode=norm_v)
        n3 = SimpleNamespace(mode=np.sin(norm_v * 10))
        ens = SimpleNamespace(n_nodes=3, n_rows=n_samples, nodes=[n1, n2, n3], calibration=mask)
        w, checks = mi_affinity(ens)

        assert all(c.passed for c in checks)
        assert np.allclose(w[0, :], 0.0)
        assert np.allclose(w[:, 0], 0.0)

    def test_mi_collinear_and_identical_signals(self):
        """Identical signals yield NMI == 1.0 and pass all checks."""
        n = 80
        mask = np.ones(n, dtype=bool)
        v = np.sin(np.linspace(0, 10, n))

        n1 = SimpleNamespace(mode=v)
        n2 = SimpleNamespace(mode=v.copy())
        n3 = SimpleNamespace(mode=np.random.normal(0, 1, n))
        ens = SimpleNamespace(n_nodes=3, n_rows=n, nodes=[n1, n2, n3], calibration=mask)
        w, checks = mi_affinity(ens)

        assert all(c.passed for c in checks)
        assert abs(w[0, 1] - 1.0) < 1e-6
        assert w[0, 0] == 0.0

    def test_precision_partial_rank_deficient_collinearity(self):
        """Tikhonov regularized precision matrix stably handles exact collinearity (rank deficiency)."""
        rng = np.random.default_rng(42)
        n = 100
        mask = np.ones(n, dtype=bool)

        base_x = rng.normal(0, 1, n)
        base_y = rng.normal(0, 1, n)

        # 4 subsystems where n1 == n2 (exact duplicate), n3 is linear combo of n1, n4
        n1 = SimpleNamespace(mode=base_x)
        n2 = SimpleNamespace(mode=base_x.copy())
        n3 = SimpleNamespace(mode=2.0 * base_x + 3.0 * base_y)
        n4 = SimpleNamespace(mode=base_y)

        ens = SimpleNamespace(n_nodes=4, n_rows=n, nodes=[n1, n2, n3, n4], calibration=mask)

        # Test across varying ridge parameters lambda
        for lam in [1e-4, 0.01, 0.1, 0.5]:
            pcorr, checks = precision_partial(ens, lam=lam)
            assert all(c.passed for c in checks)
            assert np.allclose(pcorr, pcorr.T, atol=1e-10)
            assert np.all(np.abs(np.diag(pcorr)) < 1e-12)
            assert np.all(pcorr >= 0.0) and np.all(pcorr <= 1.0)
            assert pcorr[0, 1] > 0.35  # Direct coupling between identical nodes (shrunk by ridge lam)

    def test_geometry_affinity_identical_subsystems(self):
        """All subsystems having identical state trajectories yields off-diagonal 1.0 and sigma 1.0."""
        n = 80
        mask = np.ones(n, dtype=bool)
        state_data = np.random.normal(0, 1, (n, 3))

        n1 = SimpleNamespace(state=state_data)
        n2 = SimpleNamespace(state=state_data.copy())
        n3 = SimpleNamespace(state=state_data.copy())

        ens = SimpleNamespace(n_nodes=3, n_rows=n, nodes=[n1, n2, n3], calibration=mask)
        w, checks = geometry_affinity(ens)

        assert all(c.passed for c in checks)
        np.testing.assert_allclose(w, [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], atol=1e-8)

    def test_geometry_affinity_zero_distance_matrices(self):
        """Constant-state channels (zero internal distance) do not divide by zero."""
        n = 80
        mask = np.ones(n, dtype=bool)

        n1 = SimpleNamespace(state=np.ones((n, 2)) * 10.0) # all distances 0
        n2 = SimpleNamespace(state=np.ones((n, 2)) * 5.0)  # all distances 0
        n3 = SimpleNamespace(state=np.random.normal(0, 1, (n, 2)))

        ens = SimpleNamespace(n_nodes=3, n_rows=n, nodes=[n1, n2, n3], calibration=mask)
        w, checks = geometry_affinity(ens)
        assert all(c.passed for c in checks)
        assert np.all(np.isfinite(w))

    def test_gf2_persistent_homology_empty_and_gated_pairs(self, synthetic_specs, simple_ctx):
        """Homological affinity correctly handles gating all pairs or empty sets."""
        net = configure(synthetic_specs)

        # Gate out all candidate pairs
        gated_ctx = dict(simple_ctx)
        gated_ctx["candidate_pairs"] = set()
        gated_ctx["trace"] = {}

        w, checks = homological_affinity(net, ctx=gated_ctx, local_k=4)
        assert all(c.passed for c in checks)
        assert np.allclose(w, 0.0)
        assert gated_ctx["trace"]["homology_pairs"]["evaluated"] == 0
        assert gated_ctx["trace"]["homology_pairs"]["gated_unlaunched"] == 15

    def test_gf2_persistent_homology_acyclic_and_disconnected(self):
        """Point clouds with no 1-cycles satisfy Euler-Poincaré invariant."""
        # Simple line of 5 points in 2D
        line_pts = np.column_stack([np.arange(10, dtype=float), np.zeros(10)])
        cx, checks = local_clique_complex(line_pts, local_k=2)

        assert all(c.passed for c in checks)
        assert cx.is_closed()
        b = betti_numbers(cx)
        assert b.get(1, 0) == 0  # No 1-cycles
        chi = euler_characteristic(cx)
        alt = sum((-1) ** p * v for p, v in b.items())
        assert chi == alt


# =============================================================================
# 4. Spectral Package Adversarial Hardening
# =============================================================================
class TestTier5_SpectralAdversarial:
    """Stress tests for zero Laplacians, diffusion operator stability, and spectral cut singletons."""

    def test_laplacian_all_zero_affinity(self):
        """All-zero affinity matrix produces zero Laplacian and passes all fundamental checks."""
        w_zero = np.zeros((5, 5))
        lap, checks = subsystem_laplacian(w_zero)

        assert np.allclose(lap, 0.0)
        assert all(c.passed for c in checks)

    def test_laplacian_disconnected_components_nullity(self):
        """Laplacian nullity matches BFS connected components count across disconnected graphs."""
        # 3 disconnected components: {0, 1}, {2, 3}, {4}
        w = np.zeros((5, 5))
        w[0, 1] = w[1, 0] = 0.8
        w[2, 3] = w[3, 2] = 0.9

        lap, cs_lap = subsystem_laplacian(w)
        assert all(c.passed for c in cs_lap)

        evals = np.linalg.eigvalsh(lap)
        nullity = int(np.sum(np.abs(evals) < 1e-7))
        assert nullity == 3
        assert count_components(w) == 3

        # Topological map assembly correctly falls back to island routing
        rel_map, cs_topo = topological_map(w, lap)
        assert any(c.name == "laplacian_nullity_matches_components" and c.passed for c in cs_topo)
        assert rel_map["betti"]["beta_0"] == 3
        assert len(set(rel_map["partition"])) == 3

    def test_diffusion_operator_nearly_disconnected_stability(self):
        """Nearly-disconnected graph (bridge weight 1e-8) maintains row stochasticity and diffusion identity."""
        w = np.zeros((6, 6))
        w[:3, :3] = 0.8
        w[3:, 3:] = 0.8
        w[2, 3] = w[3, 2] = 1e-8  # Ultra-weak bridge
        np.fill_diagonal(w, 0.0)

        trans, cs_t = subsystem_transition(w)
        assert all(c.passed for c in cs_t)
        np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-11)

        # Test diffusion map across multiple steps t = 1, 2, 4
        for t in [1, 2, 4]:
            diff_coords, cs_d = subsystem_diffusion_map(w, trans, t=t, p=2)
            assert all(c.passed for c in cs_d)
            assert diff_coords.shape == (6, 2)
            assert np.all(np.isfinite(diff_coords))

    def test_diffusion_operator_disconnected_rejection(self):
        """Diffusion and transition operators gracefully flag disconnected components."""
        w_disc = np.zeros((4, 4))
        w_disc[0, 1] = w_disc[1, 0] = 1.0
        w_disc[2, 3] = w_disc[3, 2] = 1.0

        _, cs_t = subsystem_transition(w_disc)
        assert not any(c.name == "connected" and c.passed for c in cs_t)

        _, cs_d = subsystem_diffusion_map(w_disc, np.eye(4))
        assert not any(c.name == "connected" and c.passed for c in cs_d)

    def test_spectral_cut_singleton_isolation(self):
        """Sweep cut isolating a single leaf node verifies Cheeger and quadratic bounds."""
        # 4-node clique + 1 dangling leaf node connected only to node 0
        w = np.zeros((5, 5))
        w[:4, :4] = 1.0
        w[0, 4] = w[4, 0] = 0.05
        np.fill_diagonal(w, 0.0)

        lap, _ = subsystem_laplacian(w)
        part, cs_cut = subsystem_spectral_cut(w, lap)

        assert all(c.passed for c in cs_cut)
        # Partition isolates the singleton node 4
        assert int(part.sum()) == 1 or int(part.sum()) == 4
        assert part[4] != part[1]

    def test_spectral_map_nontrivial_bipartition_check(self):
        """spectral_map asserts nontrivial bipartition and finite embedding."""
        w = np.eye(4)
        emb = np.zeros((4, 2))

        # Trivial all-False partition
        part_trivial = np.zeros(4, dtype=bool)
        rel, cs = spectral_map(w, emb, part_trivial)
        assert not any(c.name == "nontrivial_bipartition" and c.passed for c in cs)

        # Non-finite embedding
        emb_bad = np.array([[1.0, np.nan], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        part_ok = np.array([True, False, False, False])
        rel2, cs2 = spectral_map(w, emb_bad, part_ok)
        assert not any(c.name == "finite_subsystem_coordinates" and c.passed for c in cs2)


# =============================================================================
# 5. Sheaf Package Adversarial Hardening
# =============================================================================
class TestTier5_SheafAdversarial:
    """Stress tests for stalk morphism composition, non-commuting loop closure, and Dijkstra unfolding."""

    def test_stalk_morphism_long_chain_composition(self):
        """Compose morphisms across a 10-step directed walk with permutations and pass-throughs."""
        sheaf = ProcessGraph()
        n_states = 11
        for i in range(n_states):
            sheaf.add_state(f"S{i}", {"b1": ["b2"], "b2": ["b1"]})

        # 10 sequential edges with cyclic permutations
        # b1 -> b2 -> b3 -> b1
        for i in range(10):
            sheaf.add_operation(
                f"e_{i}_{i+1}",
                f"S{i}",
                f"S{i+1}",
                f"op_{i}",
                {"b1": "b2", "b2": "b3", "b3": "b1"},
                barrier_cost=1.0,
            )

        walk_10 = [f"e_{i}_{i+1}" for i in range(10)]
        composed = sheaf.compose_morphisms(walk_10)

        # 10 permutations mod 3 = 1 permutation: b1->b2, b2->b3, b3->b1
        assert composed == {"b1": "b2", "b2": "b3", "b3": "b1"}

        # 3 permutations = identity
        walk_3 = [f"e_{i}_{i+1}" for i in range(3)]
        composed_3 = sheaf.compose_morphisms(walk_3)
        assert composed_3 == {"b1": "b1", "b2": "b2", "b3": "b3"}

    def test_loop_closure_graduated_discrepancy_spectrum(self):
        """Verify cocycle norm scales proportionally to the fraction of mismatched stalk nodes."""
        sheaf = ProcessGraph()
        sheaf.add_state("S_start", {})
        sheaf.add_state("S_end", {})

        n_nodes = 8
        keys = [f"res_{i}" for i in range(n_nodes)]

        # Identity path A
        map_a = {k: k for k in keys}
        sheaf.add_operation("e_a", "S_start", "S_end", "identity", map_a)

        # Test varying number of scrambled keys k in [0..n_nodes]
        for k_mismatches in range(n_nodes + 1):
            map_b = dict(map_a)
            for j in range(k_mismatches):
                # Permute residue j to a different residue
                map_b[keys[j]] = f"permuted_{j}"

            e_b_id = f"e_b_{k_mismatches}"
            sheaf.add_operation(e_b_id, "S_start", "S_end", f"op_{k_mismatches}", map_b)

            res = sheaf.verify_loop_closure(["e_a"], [e_b_id])
            expected_norm = float(k_mismatches) / float(n_nodes)
            assert abs(res.cocycle_norm - expected_norm) < 1e-6
            assert res.is_consistent == (k_mismatches == 0)

            if k_mismatches > 0:
                assert res.discrepancy_subgraph is not None
                assert res.discrepancy_subgraph["discrepancy_count"] == k_mismatches
                assert len(res.discrepancy_subgraph["nodes"]) == k_mismatches

    def test_sheaf_directed_cycles_holonomy(self):
        """Directed cycles in process graph reveal non-trivial holonomy when traversed."""
        sheaf = ProcessGraph()
        sheaf.add_state("S0", {"b1": ["b2"]})
        sheaf.add_state("S1", {"b1": ["b2"]})
        sheaf.add_state("S2", {"b1": ["b2"]})

        # Cycle S0 -> S1 -> S2 -> S0 with non-trivial permutation
        sheaf.add_operation("e01", "S0", "S1", "op1", {"b1": "b2", "b2": "b1"})
        sheaf.add_operation("e12", "S1", "S2", "op2", {"b1": "b1", "b2": "b2"})
        sheaf.add_operation("e20", "S2", "S0", "op3", {"b1": "b1", "b2": "b2"})

        # Full loop around cycle vs empty identity walk at S0
        loop_walk = ["e01", "e12", "e20"]
        res = sheaf.verify_loop_closure(loop_walk, [])
        assert res.is_consistent is False
        assert res.cocycle_norm == 1.0  # b1 and b2 are swapped relative to identity

    def test_dijkstra_unfolding_disconnected_graph_rejected(self):
        """Dijkstra unfolding raises ValueError when target is unreachable in disconnected process graph."""
        sheaf = ProcessGraph()
        sheaf.add_state("S_start", {"b1": ["b2"]})
        sheaf.add_state("S_island", {"b1": ["b2"]})
        sheaf.add_state("S_unreachable", {"b1": ["b2"]})

        sheaf.add_operation("e1", "S_start", "S_island", "op1", {"b1": "b1"}, barrier_cost=1.0)
        # S_unreachable has no incoming edges

        with pytest.raises(ValueError, match="No directed unfolding path found"):
            find_minimum_cost_unfolding_path(sheaf, "S_start", "S_unreachable")

    def test_dijkstra_unfolding_multi_pathway_min_cost(self):
        """Dijkstra strictly selects the minimum barrier pathway in a multi-branch DAG."""
        sheaf = ProcessGraph()
        for i in range(5):
            sheaf.add_state(f"S{i}", {"b1": ["b2"]})

        # Pathway 1: S0 -> S1 -> S4 (cost 3.0 + 4.0 = 7.0)
        sheaf.add_operation("e01", "S0", "S1", "op", {"b1": "b1"}, barrier_cost=3.0)
        sheaf.add_operation("e14", "S1", "S4", "op", {"b1": "b1"}, barrier_cost=4.0)

        # Pathway 2: S0 -> S2 -> S4 (cost 1.5 + 2.0 = 3.5)  <-- Optimal
        sheaf.add_operation("e02", "S0", "S2", "op", {"b1": "b1"}, barrier_cost=1.5)
        sheaf.add_operation("e24", "S2", "S4", "op", {"b1": "b1"}, barrier_cost=2.0)

        # Pathway 3: S0 -> S3 -> S4 (cost 8.0 + 1.0 = 9.0)
        sheaf.add_operation("e03", "S0", "S3", "op", {"b1": "b1"}, barrier_cost=8.0)
        sheaf.add_operation("e34", "S3", "S4", "op", {"b1": "b1"}, barrier_cost=1.0)

        path, cost = find_minimum_cost_unfolding_path(sheaf, "S0", "S4")
        assert path == ["e02", "e24"]
        assert cost == 3.5

    def test_score_unfolding_path_1d_and_2d_cost_matrices(self):
        """Verify score_unfolding_path with 1D vector and 2D state cost matrix."""
        # 1D cost array
        c1d = np.array([1.2, 2.3, 3.5])
        assert score_unfolding_path(["0", "1", "2"], cost_matrix=c1d) == 7.0

        # 2D cost matrix
        c2d = np.array([
            [0.0, 2.5, 9.0],
            [1.0, 0.0, 3.0],
            [9.0, 4.0, 0.0],
        ])
        assert score_unfolding_path(["0", "1", "2"], cost_matrix=c2d) == 2.5 + 3.0


# =============================================================================
# 6. Meta Package Adversarial Hardening
# =============================================================================
class TestTier5_MetaAdversarial:
    """Stress tests for ScanBudget quotas, tie-breaking in rank_corr, consensus blending, and HMAC sealing."""

    def test_scan_budget_quota_exhaustion_boundaries(self):
        """Exact budget quota depletion, zero allocation, and negative count validation."""
        b = ScanBudget(total_evals_allocated=10)
        assert b.can_evaluate(10)
        b.record_eval(10)

        assert b.remaining_evals == 0
        assert b.can_evaluate(0) is True
        assert b.can_evaluate(1) is False

        # Zero allocation handling
        b_zero = ScanBudget(total_evals_allocated=0)
        assert b_zero.summary()["utilization_ratio"] == 0.0

        # Negative count rejected
        with pytest.raises(ValueError, match="cannot be negative"):
            b.can_evaluate(-1)
        with pytest.raises(ValueError, match="cannot be negative"):
            b.record_eval(-1)
        with pytest.raises(ValueError, match="cannot be negative"):
            b.record_saved(-1)

    def test_scan_budget_homology_replanning_zero_and_excess_limits(self):
        """Replan homology pairs when max_homology_pairs == 0 or candidate count <= max."""
        b = ScanBudget(max_homology_pairs=0)
        pairs = [("A", "B"), ("B", "C"), ("C", "D")]
        chosen, saved, triggered = b.replan_homology_pairs(pairs)

        assert len(chosen) == 0
        assert saved == 3
        assert triggered is True
        assert b.saved_evals == 3

        # Candidate count <= max_homology_pairs
        b2 = ScanBudget(max_homology_pairs=10)
        chosen2, saved2, triggered2 = b2.replan_homology_pairs(pairs)
        assert len(chosen2) == 3
        assert saved2 == 0
        assert triggered2 is False

    def test_rank_corr_tie_breaking_extensive_duplicates(self):
        """Spearman edge rank correlation computes exact average ranks for duplicate ties."""
        # Multiple tied values
        v1 = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0])
        v2 = np.array([10.0, 20.0, 20.0, 30.0, 30.0, 30.0, 40.0])
        assert abs(rank_corr(v1, v2) - 1.0) < 1e-6

        # Strongly anti-correlated with asymmetric tie structure
        v2_rev = v2[::-1]
        assert rank_corr(v1, v2_rev) < -0.90

        # Perfectly anti-correlated ties with symmetric structure
        v_sym = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0])
        assert abs(rank_corr(v_sym, -v_sym) - (-1.0)) < 1e-6

        # Constant vector (zero variance) yields 0.0 without crash
        v_const = np.full(10, 5.0)
        v_rand = np.arange(10, dtype=float)
        assert rank_corr(v_const, v_rand) == 0.0

        # Single element returns 1.0, empty returns 0.0
        assert rank_corr([5.0], [5.0]) == 1.0
        assert rank_corr([], []) == 0.0

        # Length mismatch raises ValueError
        with pytest.raises(ValueError, match="same length"):
            rank_corr([1.0, 2.0], [1.0])

    def test_consensus_network_zero_edge_overlap(self):
        """Consensus network blends matrices with zero edge overlap and tracks single-family attribution."""
        k = 4
        node_ids = ["S1", "S2", "S3", "S4"]

        m1 = np.zeros((k, k))
        m1[0, 1] = m1[1, 0] = 0.8  # only edge (0, 1)

        m2 = np.zeros((k, k))
        m2[2, 3] = m2[3, 2] = 0.9  # only edge (2, 3)

        m3 = np.zeros((k, k))
        m3[1, 2] = m3[2, 1] = 0.6  # only edge (1, 2)

        stabilities = [0.9, 0.8, 0.7]
        families = ["MI", "Precision", "Geometry"]

        cons = build_consensus_network(
            [m1, m2, m3],
            stabilities,
            node_ids,
            families=families,
            supporting_family_threshold=0.20,
        )

        assert cons.is_symmetric is True
        assert cons.is_bounded is True
        assert len(cons.ranked_edges) == 6

        # Verify edge (0, 1) is supported only by MI
        e_01 = next(e for e in cons.ranked_edges if e.source == "S1" and e.target == "S2")
        assert e_01.supporting_families == ["MI"]
        assert e_01.by_family["MI"] == 1.0
        assert e_01.by_family["Precision"] == 0.0

        # Verify edge (2, 3) is supported only by Precision
        e_23 = next(e for e in cons.ranked_edges if e.source == "S3" and e.target == "S4")
        assert e_23.supporting_families == ["Precision"]

    def test_consensus_network_all_zero_matrices(self):
        """Consensus network cleanly handles all-zero input matrices without division by zero."""
        k = 3
        m_zero = np.zeros((k, k))
        cons = build_consensus_network([m_zero, m_zero], [0.5, 0.5], ["A", "B", "C"])
        assert cons.is_symmetric is True
        assert cons.is_bounded is True
        np.testing.assert_array_equal(cons.matrix, 0.0)

    def test_hmac_malicious_key_tampering_rejection(self, hmac_secret_key):
        """HMAC-SHA256 evidence verification detects key bit flips, truncations, and expansions."""
        payload = {
            "well": "REV GF STATE T7-50-41 1H",
            "condition": "Nominal",
            "involvement": {"S1": 0.85, "S2": 0.42},
            "timestamp": "2026-11-10T19:00:00Z",
        }
        seal = create_evidence_seal(payload, hmac_secret_key)
        assert verify_evidence_seal(seal, hmac_secret_key) is True

        # 1. Single bit flip in secret key
        tampered_key = bytearray(hmac_secret_key)
        tampered_key[0] ^= 0x01
        assert verify_evidence_seal(seal, bytes(tampered_key)) is False

        # 2. Key truncation
        assert verify_evidence_seal(seal, hmac_secret_key[:-1]) is False

        # 3. Key expansion with altered byte
        assert verify_evidence_seal(seal, hmac_secret_key + b"X") is False

        # 4. Empty secret key returns False on verify
        assert verify_evidence_seal(seal, b"") is False

        # 5. Tampered whitespace in payload rejected
        tampered_payload_ws = seal.canonical_payload.replace('{"condition":', '{ "condition":')
        assert verify_json_seal(tampered_payload_ws, seal.signature, hmac_secret_key) is False

        # 6. Maliciously altered payload data rejected
        tampered_payload_val = seal.canonical_payload.replace("Nominal", "PackOffShock")
        assert verify_json_seal(tampered_payload_val, seal.signature, hmac_secret_key) is False

    def test_hmac_key_id_deterministic_collision_resistance(self, hmac_secret_key):
        """Key ID fingerprint is a deterministic 64-char hex string and resists collision."""
        kid1 = compute_key_id(hmac_secret_key)
        kid2 = compute_key_id(hmac_secret_key)
        assert kid1 == kid2
        assert len(kid1) == 64
        int(kid1, 16)  # valid hex

        # Different key produces different fingerprint
        different_key = hmac_secret_key + b"_modified"
        kid_diff = compute_key_id(different_key)
        assert kid1 != kid_diff
