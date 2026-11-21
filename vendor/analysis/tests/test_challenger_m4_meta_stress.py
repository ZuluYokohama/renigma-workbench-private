"""Empirical Challenger 2 Adversarial Stress Test Suite for Milestone 4.

Focus: ScanBudget Quota Guards, Split-Stability Stress & HMAC Evidence Tamper Resistance.
Tests all boundary conditions, mathematical edge cases, and 1,000 randomized payload mutations.
"""
from __future__ import annotations

import json
import random
import numpy as np
import pytest

from network_engine.meta.budget import ScanBudget
from network_engine.meta.stability import (
    rank_corr,
    matrix_upper_tri_vector,
    compute_correlation_matrix,
    compute_network_stability,
    split_half_stability,
    recursive_split_stability,
)
from network_engine.meta.consensus import (
    ConsensusEdge,
    ConsensusNetwork,
    build_consensus_network,
)
from network_engine.meta.seal import (
    EvidenceSeal,
    canonical_json_seal,
    canonical_serialize,
    compute_key_id,
    create_evidence_seal,
    verify_evidence_seal,
    verify_json_seal,
)


# =============================================================================
# 1. ScanBudget Edge Boundary, Quota & Replanning Stress Tests
# =============================================================================
class TestChallengerM4_ScanBudget:
    """Stress tests for ScanBudget edge allocations and quota controls."""

    def test_budget_zero_evals_allocated_edge_boundary(self):
        """0 evaluations allocated: boundary condition where quota is empty from inception."""
        budget = ScanBudget(total_evals_allocated=0)
        assert budget.total_evals_allocated == 0
        assert budget.evals_consumed == 0
        assert budget.remaining_evals == 0

        # Boundary evaluation checks
        assert budget.can_evaluate(0) is True
        assert budget.can_evaluate(1) is False
        assert budget.can_evaluate(10) is False

        # Ledger recording on zero-budget
        budget.record_eval(0)
        assert budget.evals_consumed == 0
        assert budget.remaining_evals == 0

        # Summary utilization with zero allocated
        summary = budget.summary()
        assert summary["total_evals_allocated"] == 0
        assert summary["utilization_ratio"] == 0.0
        assert summary["remaining_evals"] == 0

    def test_budget_exact_quota_exhaustion_boundary(self):
        """Budget depleted to exact quota: remaining must be 0, can_evaluate(0) True, can_evaluate(1) False."""
        budget = ScanBudget(total_evals_allocated=50)
        assert budget.can_evaluate(50) is True
        budget.record_eval(50)
        assert budget.evals_consumed == 50
        assert budget.remaining_evals == 0

        # Boundary checks when quota is exactly exhausted
        assert budget.can_evaluate(0) is True
        assert budget.can_evaluate(1) is False
        assert budget.can_evaluate(10) is False

        summary = budget.summary()
        assert summary["evals_consumed"] == 50
        assert summary["remaining_evals"] == 0
        assert abs(summary["utilization_ratio"] - 1.0) < 1e-9

    def test_budget_over_budget_request_rejection(self):
        """Over-budget requests must be strictly rejected by can_evaluate."""
        budget = ScanBudget(total_evals_allocated=25)
        budget.record_eval(20)
        assert budget.remaining_evals == 5

        assert budget.can_evaluate(5) is True
        assert budget.can_evaluate(6) is False
        assert budget.can_evaluate(100) is False

    def test_budget_replanning_savings_accumulation_multi_round(self):
        """Sequential coarse-to-fine replanning rounds accumulate saved_evals monotonically."""
        budget = ScanBudget(total_evals_allocated=200, max_homology_pairs=10)

        # Round 1: 45 candidate pairs -> admits 10, saves 35
        pairs_r1 = [(f"c_{i}", f"c_{j}") for i in range(10) for j in range(i + 1, 10)]
        scores_r1 = [float(45 - i) for i in range(45)]
        admitted1, saved1, trig1 = budget.replan_homology_pairs(pairs_r1, scores_r1)
        assert trig1 is True
        assert len(admitted1) == 10
        assert saved1 == 35
        assert budget.saved_evals == 35

        # Round 2: 25 candidate pairs -> admits 10, saves 15
        pairs_r2 = [(f"c2_{i}", f"c2_{i+1}") for i in range(25)]
        admitted2, saved2, trig2 = budget.replan_homology_pairs(pairs_r2)
        assert trig2 is True
        assert len(admitted2) == 10
        assert saved2 == 15
        assert budget.saved_evals == 50  # 35 + 15

        # Round 3: 10 candidate pairs -> admits 10, saves 0 (no savings added)
        pairs_r3 = [(f"c3_{i}", f"c3_{i+1}") for i in range(10)]
        admitted3, saved3, trig3 = budget.replan_homology_pairs(pairs_r3)
        assert trig3 is False
        assert len(admitted3) == 10
        assert saved3 == 0
        assert budget.saved_evals == 50  # Remains 50

    def test_budget_replanning_zero_max_homology_pairs(self):
        """When max_homology_pairs=0, replanning rejects all pairs and logs 100% savings."""
        budget = ScanBudget(total_evals_allocated=100, max_homology_pairs=0)
        pairs = [("A", "B"), ("B", "C"), ("C", "D")]
        admitted, saved, trig = budget.replan_homology_pairs(pairs)
        assert trig is True
        assert len(admitted) == 0
        assert saved == 3
        assert budget.saved_evals == 3

    def test_budget_replanning_empty_candidates(self):
        """Empty candidate pair list results in zero admissions and zero savings."""
        budget = ScanBudget(total_evals_allocated=100, max_homology_pairs=15)
        admitted, saved, trig = budget.replan_homology_pairs([])
        assert trig is False
        assert len(admitted) == 0
        assert saved == 0
        assert budget.saved_evals == 0

    def test_budget_parameter_boundary_enforcement(self):
        """Strict validation of parameter domains."""
        # Valid boundaries
        b_min = ScanBudget(max_configurations=1, max_landmarks=12, max_homology_pairs=0, min_stability=-1.0, split_depth=1)
        assert b_min.max_configurations == 1
        b_max = ScanBudget(max_configurations=2048, max_landmarks=160, max_homology_pairs=10000, min_stability=0.9999, split_depth=3)
        assert b_max.split_depth == 3

        # Invalid below min
        with pytest.raises(ValueError):
            ScanBudget(total_evals_allocated=-1)
        with pytest.raises(ValueError):
            ScanBudget(max_configurations=0)
        with pytest.raises(ValueError):
            ScanBudget(max_landmarks=11)
        with pytest.raises(ValueError):
            ScanBudget(max_homology_pairs=-1)
        with pytest.raises(ValueError):
            ScanBudget(min_stability=-1.01)
        with pytest.raises(ValueError):
            ScanBudget(split_depth=0)

        # Invalid above max
        with pytest.raises(ValueError):
            ScanBudget(max_configurations=2049)
        with pytest.raises(ValueError):
            ScanBudget(max_landmarks=161)
        with pytest.raises(ValueError):
            ScanBudget(max_homology_pairs=10001)
        with pytest.raises(ValueError):
            ScanBudget(min_stability=1.0)
        with pytest.raises(ValueError):
            ScanBudget(split_depth=4)

    def test_budget_negative_and_zero_increments(self):
        """Negative increments must raise ValueError; zero increments must succeed."""
        budget = ScanBudget(total_evals_allocated=10)
        budget.record_eval(0)
        budget.record_saved(0)
        assert budget.evals_consumed == 0
        assert budget.saved_evals == 0

        with pytest.raises(ValueError):
            budget.can_evaluate(-1)
        with pytest.raises(ValueError):
            budget.record_eval(-1)
        with pytest.raises(ValueError):
            budget.record_saved(-1)


# =============================================================================
# 2. Split-Half & Recursive Split Stability Stress Tests
# =============================================================================
class TestChallengerM4_SplitStabilityStress:
    """Stress tests for stability evaluation under extreme numerical inputs."""

    def test_constant_and_zero_variance_arrays(self):
        """Zero variance / constant channels must not produce NaN, Inf, or divide-by-zero errors."""
        # 1. All-zero 100x5 data
        zeros_data = np.zeros((100, 5))
        corr_zeros = compute_correlation_matrix(zeros_data)
        assert corr_zeros.shape == (5, 5)
        assert np.allclose(corr_zeros, np.eye(5))
        assert not np.isnan(corr_zeros).any()
        assert not np.isinf(corr_zeros).any()

        # Split half stability on all-zero data
        s_zeros = split_half_stability(zeros_data)
        assert s_zeros == 0.0
        assert not np.isnan(s_zeros)

        # 2. Constant non-zero 100x4 data
        const_data = np.full((100, 4), 99.5)
        corr_const = compute_correlation_matrix(const_data)
        assert np.allclose(corr_const, np.eye(4))
        s_const = split_half_stability(const_data)
        assert s_const == 0.0

    def test_mixed_constant_and_active_channels(self):
        """Channels with mixed zero-variance and dynamic variance must isolate dead channels."""
        np.random.seed(42)
        n = 200
        active1 = np.sin(np.linspace(0, 10, n))
        active2 = np.cos(np.linspace(0, 10, n))
        dead_zero = np.zeros(n)
        stuck_val = np.full(n, 123.45)
        mixed_data = np.column_stack([active1, dead_zero, active2, stuck_val])

        corr = compute_correlation_matrix(mixed_data)
        assert corr.shape == (4, 4)
        assert not np.isnan(corr).any()
        # Diagonal is 1.0
        assert np.allclose(np.diag(corr), 1.0)
        # Dead channels have zero correlation with active channels
        assert corr[0, 1] == 0.0
        assert corr[0, 3] == 0.0
        assert corr[2, 1] == 0.0

        # Stability runs cleanly without division by zero
        s_mixed = split_half_stability(mixed_data)
        assert -1.0 <= s_mixed <= 1.0
        assert not np.isnan(s_mixed)

    def test_identical_matrices_yield_exact_unit_correlation(self):
        """Identical matrices with non-zero upper-triangular variance must yield correlation = 1.0."""
        # 4x4 matrix with distinct off-diagonal elements
        mat = np.array([
            [1.0, 0.15, 0.82, 0.45],
            [0.15, 1.0, 0.33, 0.91],
            [0.82, 0.33, 1.0, 0.05],
            [0.45, 0.91, 0.05, 1.0],
        ])
        s_spearman = compute_network_stability(mat, mat, method="spearman")
        assert abs(s_spearman - 1.0) < 1e-9

        s_pearson = compute_network_stability(mat, mat, method="pearson")
        assert abs(s_pearson - 1.0) < 1e-9

    def test_opposing_matrices_yield_exact_negative_unit_correlation(self):
        """Opposing matrices with inverted off-diagonal rankings must yield correlation = -1.0."""
        n = 4
        iu, ju = np.triu_indices(n, 1)
        k = len(iu)  # 6 elements
        ranks = np.linspace(0.1, 0.9, k)
        ranks_rev = ranks[::-1]

        m1 = np.eye(n)
        m2 = np.eye(n)
        m1[iu, ju] = ranks
        m1[ju, iu] = ranks
        m2[iu, ju] = ranks_rev
        m2[ju, iu] = ranks_rev

        s_opp = compute_network_stability(m1, m2, method="spearman")
        assert abs(s_opp - (-1.0)) < 1e-9

    def test_deep_recursive_split_stability_depth_3(self):
        """Recursive splitting at depth D=3 produces exactly 2^3 = 8 leaves when N >= 128."""
        np.random.seed(42)
        n = 512
        # Coherent signal across 4 channels
        z = np.random.normal(0, 1, n)
        c0 = z + np.random.normal(0, 0.05, n)
        c1 = 1.8 * z + np.random.normal(0, 0.05, n)
        c2 = -0.7 * z + np.random.normal(0, 0.05, n)
        c3 = 0.5 * z + np.random.normal(0, 0.05, n)
        data = np.column_stack([c0, c1, c2, c3])

        res = recursive_split_stability(data, depth=3, min_samples=16, min_stability=0.20)
        assert res.depth == 3
        assert len(res.leaf_stabilities) == 8
        assert len(res.leaf_sizes) == 8
        assert sum(res.leaf_sizes) == n
        assert all(sz == 64 for sz in res.leaf_sizes)
        assert res.worst_stability > 0.80
        assert res.is_stable is True

        res_dict = res.to_dict()
        assert res_dict["depth"] == 3
        assert len(res_dict["leaf_stabilities"]) == 8

    def test_deep_recursive_split_stability_depth_4(self):
        """Recursive splitting at depth D=4 produces exactly 2^4 = 16 leaves."""
        np.random.seed(42)
        n = 512
        z = np.random.normal(0, 1, n)
        c0 = z + np.random.normal(0, 0.05, n)
        c1 = 1.5 * z + np.random.normal(0, 0.05, n)
        c2 = 0.8 * z + np.random.normal(0, 0.05, n)
        data = np.column_stack([c0, c1, c2])

        res = recursive_split_stability(data, depth=4, min_samples=16, min_stability=0.20)
        assert res.depth == 4
        assert len(res.leaf_stabilities) == 16
        assert len(res.leaf_sizes) == 16
        assert all(sz == 32 for sz in res.leaf_sizes)
        assert res.is_stable is True

    def test_recursive_split_stability_insufficient_samples_early_prune(self):
        """When row count is insufficient to reach requested depth, recursion stops at min_samples."""
        np.random.seed(42)
        # 60 rows with min_samples=16: depth 1 -> 30, 30; depth 2 -> 15, 15, 15, 15 (< 16, stops!)
        data = np.random.normal(0, 1, (60, 3))
        res = recursive_split_stability(data, depth=3, min_samples=16)
        assert res.depth == 3
        # Should stop after depth 2 halving, yielding 4 leaves of size 15
        assert len(res.leaf_stabilities) == 4
        assert len(res.leaf_sizes) == 4
        assert sum(res.leaf_sizes) == 60
        assert all(sz < 16 for sz in res.leaf_sizes)

    def test_rank_corr_tied_rank_permutations(self):
        """Vector with heavy ties must produce correct tied rank correlation."""
        v1 = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
        v2 = np.array([2.0, 2.0, 4.0, 4.0, 6.0, 6.0])
        assert abs(rank_corr(v1, v2) - 1.0) < 1e-6

        # Inverted ties
        v3 = np.array([6.0, 6.0, 4.0, 4.0, 2.0, 2.0])
        assert abs(rank_corr(v1, v3) - (-1.0)) < 1e-6


# =============================================================================
# 3. Consensus Network Stress Tests
# =============================================================================
class TestChallengerM4_ConsensusNetworkStress:
    """Stress tests for consensus blending across singular, dominant, and multi-family distributions."""

    def test_consensus_all_zero_matrices_singular_distribution(self):
        """All-zero matrices must construct a valid, symmetric, bounded empty network with singleton clusters."""
        nodes = ["A", "B", "C", "D"]
        m_zero1 = np.zeros((4, 4))
        m_zero2 = np.zeros((4, 4))
        cons = build_consensus_network([m_zero1, m_zero2], [0.5, 0.5], nodes)

        assert cons.is_symmetric is True
        assert cons.is_bounded is True
        assert np.all(cons.matrix == 0.0)
        # Each node forms its own singleton cluster
        assert len(cons.consensus_clusters) == 4
        for c in cons.consensus_clusters:
            assert len(c) == 1
        # All edges have 0 consensus weight
        for edge in cons.ranked_edges:
            assert edge.consensus_weight == 0.0
            assert edge.co_partition_rate == 0.0

    def test_consensus_all_zero_and_negative_stabilities(self):
        """Zero or negative stabilities must be clamped to 1e-6 without division by zero."""
        nodes = ["A", "B", "C"]
        m1 = np.array([[1.0, 0.8, 0.2], [0.8, 1.0, 0.4], [0.2, 0.4, 1.0]])
        m2 = np.array([[1.0, 0.3, 0.9], [0.3, 1.0, 0.1], [0.9, 0.1, 1.0]])

        # Both stabilities zero
        cons_zero = build_consensus_network([m1, m2], [0.0, 0.0], nodes)
        assert cons_zero.is_symmetric is True
        assert cons_zero.is_bounded is True
        # Weights should blend 50/50
        expected = 0.5 * (m1 / m1.max() + m2 / m2.max())
        assert np.allclose(cons_zero.matrix, expected)

        # Negative stabilities
        cons_neg = build_consensus_network([m1, m2], [-0.8, -0.2], nodes)
        assert cons_neg.is_symmetric is True
        assert cons_neg.is_bounded is True

    def test_consensus_single_family_total_dominance(self):
        """A single dominant family with stability 1.0 vs 0.0 must govern consensus weights."""
        nodes = ["S1", "S2", "S3"]
        m_dom = np.array([[1.0, 0.95, 0.05], [0.95, 1.0, 0.10], [0.05, 0.10, 1.0]])
        m_sub = np.array([[1.0, 0.10, 0.90], [0.10, 1.0, 0.85], [0.90, 0.85, 1.0]])

        cons = build_consensus_network(
            [m_dom, m_sub],
            [1.0, 0.0],
            nodes,
            families=["DominantFamily", "SubmissiveFamily"],
        )

        top_edge = cons.ranked_edges[0]
        assert top_edge.source == "S1"
        assert top_edge.target == "S2"
        # Consensus weight matches dominant family to high precision
        assert abs(top_edge.consensus_weight - 0.95) < 1e-4
        assert "DominantFamily" in top_edge.supporting_families
        assert "SubmissiveFamily" not in top_edge.supporting_families

    def test_consensus_multi_family_edge_attribution_and_thresholding(self):
        """Multi-family blending across 4 affinity families correctly tracks attribution and thresholds."""
        nodes = ["N1", "N2", "N3", "N4"]
        # 4 distinct affinity matrices
        np.random.seed(101)
        m_mi = np.array([
            [1.0, 0.85, 0.10, 0.20],
            [0.85, 1.0, 0.15, 0.25],
            [0.10, 0.15, 1.0, 0.70],
            [0.20, 0.25, 0.70, 1.0],
        ])
        m_ridge = np.array([
            [1.0, 0.80, 0.05, 0.10],
            [0.80, 1.0, 0.20, 0.15],
            [0.05, 0.20, 1.0, 0.65],
            [0.10, 0.15, 0.65, 1.0],
        ])
        m_rbf = np.array([
            [1.0, 0.30, 0.60, 0.10],
            [0.30, 1.0, 0.10, 0.50],
            [0.60, 0.10, 1.0, 0.40],
            [0.10, 0.50, 0.40, 1.0],
        ])
        m_gf2 = np.array([
            [1.0, 0.90, 0.00, 0.00],
            [0.90, 1.0, 0.00, 0.00],
            [0.00, 0.00, 1.0, 0.80],
            [0.00, 0.00, 0.80, 1.0],
        ])

        cons = build_consensus_network(
            matrices=[m_mi, m_ridge, m_rbf, m_gf2],
            stabilities=[0.8, 0.7, 0.5, 0.6],
            node_ids=nodes,
            families=["MI", "Ridge", "RBF", "GF2"],
            supporting_family_threshold=0.40,
        )

        assert cons.is_symmetric is True
        assert cons.is_bounded is True
        assert len(cons.ranked_edges) == 6  # 4 * 3 / 2

        # Top edge should be N1 <-> N2
        top = cons.ranked_edges[0]
        assert top.source == "N1" and top.target == "N2"
        assert set(top.by_family.keys()) == {"MI", "Ridge", "RBF", "GF2"}
        # MI, Ridge, and GF2 support N1 <-> N2 strongly; RBF has 0.30 (< 0.40 threshold)
        assert "MI" in top.supporting_families
        assert "Ridge" in top.supporting_families
        assert "GF2" in top.supporting_families
        assert "RBF" not in top.supporting_families

    def test_consensus_partition_co_clustering_fidelity(self):
        """Custom partitions dictate co-partition clustering cleanly."""
        nodes = ["A", "B", "C", "D", "E"]
        m = np.eye(5)
        # 2 partitions: {A, B} cluster 0, {C, D, E} cluster 1
        p1 = [0, 0, 1, 1, 1]
        p2 = [0, 0, 1, 1, 1]
        cons = build_consensus_network([m, m], [0.5, 0.5], nodes, partitions=[p1, p2])
        assert len(cons.consensus_clusters) == 2
        cluster_sets = [set(c) for c in cons.consensus_clusters]
        assert {"A", "B"} in cluster_sets
        assert {"C", "D", "E"} in cluster_sets


# =============================================================================
# 4. HMAC Evidence Sealing: 1,000 Randomized Mutated Payloads Tamper Resistance
# =============================================================================
class TestChallengerM4_HMACPayloadTamperResistance1000:
    """Adversarial stress testing of HMAC-SHA256 evidence sealing.

    Generates and tests 1,000 randomized mutated payloads across 10 mutation strategies.
    100% of mutated payloads must be rejected by verify_json_seal.
    """

    def test_hmac_tamper_resistance_1000_randomized_mutations(self):
        """Verifies 100% rejection across 1,000 adversarial mutations."""
        secret_key = b"Adversarial-Milestone-4-Test-Key-Sha256-Fixed-2026"
        base_payload = {
            "well_id": "REV_GF_STATE_T7_50_41_1H",
            "timestamp_utc": "2026-11-10T12:00:00Z",
            "stand_number": 14,
            "subsystem_weights": {
                "S1_Hoisting": 0.35,
                "S2_Rotary": 0.25,
                "S3_Hydraulics": 0.20,
                "S4_Depth": 0.10,
                "S5_Telemetry": 0.10,
            },
            "active_channel_count": 22,
            "condition": "Nominal",
            "is_drilling": True,
            "tags": ["baseline", "m4_verification", "tier1"],
            "depth_ft": 720.5,
            "rpm": 120.0,
            "torque_kftlb": 18.5,
        }

        canonical_str, digest, signature = canonical_json_seal(base_payload, secret_key)
        # Sanity check: untampered payload verifies cleanly
        assert verify_json_seal(canonical_str, signature, secret_key) is True

        random.seed(20261110)
        total_mutations = 1000
        rejected_count = 0
        mutation_types_tallied: dict[str, int] = {
            "char_flip": 0,
            "key_reorder": 0,
            "whitespace_injection": 0,
            "type_mutation": 0,
            "value_tampering": 0,
            "structural_mutation": 0,
            "signature_corruption": 0,
            "key_tampering": 0,
            "nested_mutation": 0,
            "unicode_boundary": 0,
        }

        for i in range(total_mutations):
            strategy = i % 10
            cand_str = canonical_str
            cand_sig = signature
            cand_key = secret_key

            if strategy == 0:
                # 1. Flip a character / bit in canonical payload string
                mutation_types_tallied["char_flip"] += 1
                idx = random.randrange(len(canonical_str))
                orig_c = canonical_str[idx]
                replacement = chr((ord(orig_c) + random.randint(1, 25)) % 127)
                if replacement == orig_c:
                    replacement = "Z"
                cand_str = canonical_str[:idx] + replacement + canonical_str[idx + 1 :]

            elif strategy == 1:
                # 2. Key reordering (semantically equivalent dict, but non-canonical JSON)
                mutation_types_tallied["key_reorder"] += 1
                data = json.loads(canonical_str)
                items = list(data.items())
                random.shuffle(items)
                cand_str = json.dumps(dict(items), separators=(",", ":"))
                if cand_str == canonical_str:
                    # Force reversed order if shuffle happened to match
                    cand_str = json.dumps(dict(reversed(list(data.items()))), separators=(",", ":"))

            elif strategy == 2:
                # 3. Whitespace injection
                mutation_types_tallied["whitespace_injection"] += 1
                ws_variants = [": ", " : ", " , ", ", ", "  ", "\n", "\t"]
                ws = random.choice(ws_variants)
                pos = random.choice([cand_str.find(":"), cand_str.find(","), 0, len(cand_str)])
                cand_str = cand_str[:pos] + ws + cand_str[pos:]

            elif strategy == 3:
                # 4. Type mutation
                mutation_types_tallied["type_mutation"] += 1
                data = json.loads(canonical_str)
                t_mode = random.randint(0, 3)
                if t_mode == 0:
                    data["active_channel_count"] = "22"  # int to string
                elif t_mode == 1:
                    data["is_drilling"] = 1  # bool to int
                elif t_mode == 2:
                    data["stand_number"] = 14.0  # int to float repr
                    cand_str = json.dumps(data, sort_keys=True, separators=(",", ":")).replace(":14,", ":14.0,")
                else:
                    data["tags"] = {"0": "baseline"}  # list to dict
                if t_mode != 2:
                    cand_str = json.dumps(data, sort_keys=True, separators=(",", ":"))

            elif strategy == 4:
                # 5. Value tampering
                mutation_types_tallied["value_tampering"] += 1
                data = json.loads(canonical_str)
                v_mode = random.randint(0, 2)
                if v_mode == 0:
                    data["depth_ft"] = float(data["depth_ft"]) + random.choice([0.01, 1.0, -5.0])
                elif v_mode == 1:
                    data["condition"] = "Pack-Off"
                else:
                    data["stand_number"] += random.randint(1, 10)
                cand_str = json.dumps(data, sort_keys=True, separators=(",", ":"))

            elif strategy == 5:
                # 6. Structural mutation (add or remove keys)
                mutation_types_tallied["structural_mutation"] += 1
                data = json.loads(canonical_str)
                if random.random() < 0.5:
                    data[f"injected_key_{i}"] = "adversarial_payload"
                else:
                    data.pop("rpm", None)
                cand_str = json.dumps(data, sort_keys=True, separators=(",", ":"))

            elif strategy == 6:
                # 7. Signature corruption
                mutation_types_tallied["signature_corruption"] += 1
                sig_mode = random.randint(0, 3)
                if sig_mode == 0:
                    idx = random.randrange(len(signature))
                    chars = "0123456789abcdef"
                    cand_sig = signature[:idx] + random.choice([c for c in chars if c != signature[idx]]) + signature[idx + 1 :]
                elif sig_mode == 1:
                    cand_sig = signature[:-1]  # Truncated
                elif sig_mode == 2:
                    cand_sig = signature + "f"  # Lengthened
                else:
                    cand_sig = "".join(random.choices("0123456789abcdef", k=64))

            elif strategy == 7:
                # 8. Secret key tampering
                mutation_types_tallied["key_tampering"] += 1
                key_mode = random.randint(0, 2)
                if key_mode == 0:
                    idx = random.randrange(len(secret_key))
                    cand_key = secret_key[:idx] + bytes([(secret_key[idx] ^ 0x01)]) + secret_key[idx + 1 :]
                elif key_mode == 1:
                    cand_key = secret_key + b"_tampered"
                else:
                    cand_key = b"Different-Secret-Key-For-Testing-Only"

            elif strategy == 8:
                # 9. Nested structure mutation
                mutation_types_tallied["nested_mutation"] += 1
                data = json.loads(canonical_str)
                data["subsystem_weights"]["S1_Hoisting"] = round(data["subsystem_weights"]["S1_Hoisting"] + 0.001, 5)
                cand_str = json.dumps(data, sort_keys=True, separators=(",", ":"))

            elif strategy == 9:
                # 10. Unicode and boundary injection
                mutation_types_tallied["unicode_boundary"] += 1
                data = json.loads(canonical_str)
                data["well_id"] = "REV_GF_STATE_T7_50_41_1H\x00\U0001F6E1"
                cand_str = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

            # Ensure candidate is actually mutated
            assert (cand_str != canonical_str) or (cand_sig != signature) or (cand_key != secret_key), f"Mutation {i} was identical to original!"

            # Verification test
            is_valid = verify_json_seal(cand_str, cand_sig, cand_key)
            if not is_valid:
                rejected_count += 1

        assert rejected_count == total_mutations, f"Expected 100% rejection, got {rejected_count}/{total_mutations}"
        # Verify all 10 mutation categories were tested 100 times each
        for category, count in mutation_types_tallied.items():
            assert count == 100, f"Category {category} was tested {count} times (expected 100)"

    def test_hmac_invalid_argument_handling(self, hmac_secret_key):
        """Invalid types (None, non-string, empty bytes) fail safely without raising unhandled exceptions."""
        valid_payload = {"test": "val"}
        canon, digest, sig = canonical_json_seal(valid_payload, hmac_secret_key)

        assert verify_json_seal(None, sig, hmac_secret_key) is False  # type: ignore
        assert verify_json_seal(canon, None, hmac_secret_key) is False  # type: ignore
        assert verify_json_seal(canon, sig, None) is False  # type: ignore
        assert verify_json_seal(canon, sig, b"") is False

        # Key ID rejects empty bytes or non-bytes
        with pytest.raises(ValueError):
            compute_key_id(b"")
        with pytest.raises(ValueError):
            compute_key_id("not-bytes")  # type: ignore
