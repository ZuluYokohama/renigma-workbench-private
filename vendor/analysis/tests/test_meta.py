"""Dedicated unit test suite for Meta-Controller, Budgeting, Split-Stability & Sealing (Features 23 & 24)."""
import pytest
import numpy as np

from network_engine.meta import (
    ScanBudget,
    rank_corr,
    matrix_upper_tri_vector,
    compute_correlation_matrix,
    compute_network_stability,
    split_half_stability,
    recursive_split_stability,
    build_consensus_network,
    canonical_serialize,
    canonical_json_seal,
    verify_json_seal,
    create_evidence_seal,
    verify_evidence_seal,
    compute_key_id,
)


# =============================================================================
# Feature 23: ScanBudget & Evaluation Quota
# =============================================================================
class TestFeature23_ScanBudget:
    def test_budget_initialization_defaults(self):
        b = ScanBudget()
        assert b.total_evals_allocated == 1000
        assert b.evals_consumed == 0
        assert b.saved_evals == 0
        assert b.remaining_evals == 1000

    def test_budget_can_evaluate_within_quota(self):
        b = ScanBudget(total_evals_allocated=100)
        assert b.can_evaluate(50)
        assert b.can_evaluate(100)
        assert not b.can_evaluate(101)

    def test_budget_record_eval_consumption(self):
        b = ScanBudget(total_evals_allocated=100)
        b.record_eval(30)
        assert b.evals_consumed == 30
        assert b.remaining_evals == 70

    def test_budget_quota_depletion_guard(self):
        b = ScanBudget(total_evals_allocated=20)
        b.record_eval(20)
        assert not b.can_evaluate(1)

    def test_budget_saved_evals_accounting(self):
        b = ScanBudget(total_evals_allocated=50)
        b.record_saved(15)
        assert b.saved_evals == 15

    def test_budget_summary_contract(self):
        b = ScanBudget(total_evals_allocated=100)
        b.record_eval(40)
        b.record_saved(60)
        summary = b.summary()
        assert summary["total_evals_allocated"] == 100
        assert summary["evals_consumed"] == 40
        assert summary["saved_evals"] == 60
        assert summary["remaining_evals"] == 60
        assert summary["utilization_ratio"] == 0.40

    def test_budget_negative_inputs_rejected(self):
        b = ScanBudget(total_evals_allocated=100)
        with pytest.raises(ValueError):
            b.can_evaluate(-1)
        with pytest.raises(ValueError):
            b.record_eval(-5)
        with pytest.raises(ValueError):
            b.record_saved(-10)

    def test_budget_bounds_validation(self):
        with pytest.raises(ValueError):
            ScanBudget(total_evals_allocated=-1)
        with pytest.raises(ValueError):
            ScanBudget(max_configurations=0)
        with pytest.raises(ValueError):
            ScanBudget(max_landmarks=5)
        with pytest.raises(ValueError):
            ScanBudget(split_depth=4)

    def test_budget_homology_replanning_savings(self):
        b = ScanBudget(total_evals_allocated=100, max_homology_pairs=5)
        pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]  # 45 pairs
        scores = [float(45 - i) for i in range(45)]
        admitted, saved, triggered = b.replan_homology_pairs(pairs, scores)
        assert triggered is True
        assert len(admitted) == 5
        assert saved == 40
        assert b.saved_evals == 40


# =============================================================================
# Feature 23: Split-Half & Recursive Split Stability
# =============================================================================
class TestFeature23_SplitStability:
    def test_rank_corr_identical_vectors(self):
        v = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
        assert abs(rank_corr(v, v) - 1.0) < 1e-6

    def test_rank_corr_reversed_vectors(self):
        v1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        v2 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        assert abs(rank_corr(v1, v2) - (-1.0)) < 1e-6

    def test_rank_corr_with_ties(self):
        v1 = np.array([1.0, 2.0, 2.0, 4.0])
        v2 = np.array([10.0, 20.0, 20.0, 40.0])
        assert abs(rank_corr(v1, v2) - 1.0) < 1e-6

    def test_rank_corr_constant_zero_variance(self):
        v1 = np.array([1.0, 1.0, 1.0, 1.0])
        v2 = np.array([2.0, 3.0, 4.0, 5.0])
        assert rank_corr(v1, v2) == 0.0

    def test_matrix_upper_tri_vector(self):
        mat = np.array([
            [1.0, 0.2, 0.3],
            [0.2, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        vec = matrix_upper_tri_vector(mat)
        assert np.allclose(vec, [0.2, 0.3, 0.4])

    def test_compute_correlation_matrix(self):
        np.random.seed(42)
        data = np.random.normal(0, 1, (100, 4))
        corr = compute_correlation_matrix(data)
        assert corr.shape == (4, 4)
        assert np.allclose(np.diag(corr), 1.0)
        assert np.all(corr >= -1.0) and np.all(corr <= 1.0)
        assert np.allclose(corr, corr.T)

    def test_split_half_stability_coherent_signal(self):
        np.random.seed(42)
        z1 = np.random.normal(0, 1, 500)
        z2 = np.random.normal(0, 1, 500)
        c0 = z1 + np.random.normal(0, 0.1, 500)
        c1 = 0.8 * z1 + 0.2 * z2 + np.random.normal(0, 0.1, 500)
        c2 = 0.4 * z1 + 0.6 * z2 + np.random.normal(0, 0.1, 500)
        c3 = 0.9 * z2 + np.random.normal(0, 0.1, 500)
        c4 = 0.1 * z1 + 0.9 * z2 + np.random.normal(0, 0.1, 500)
        data = np.column_stack([c0, c1, c2, c3, c4])
        stability = split_half_stability(data)
        assert stability > 0.85

    def test_split_half_stability_incoherent_signal(self):
        np.random.seed(42)
        # Random noise without coupling
        data = np.random.normal(0, 1, (100, 5))
        stability = split_half_stability(data)
        assert -1.0 <= stability <= 1.0

    def test_recursive_split_stability_depth_1(self):
        np.random.seed(42)
        t = np.linspace(0, 10, 200)
        x1 = np.sin(t) + np.random.normal(0, 0.05, 200)
        x2 = np.sin(t) * 0.9 + np.random.normal(0, 0.05, 200)
        x3 = np.cos(t) + np.random.normal(0, 0.05, 200)
        data = np.column_stack([x1, x2, x3])
        res = recursive_split_stability(data, depth=1, min_stability=0.15)
        assert res.is_stable is True
        assert len(res.leaf_stabilities) == 2
        assert len(res.leaf_sizes) == 2
        assert res.worst_stability > 0.15

    def test_recursive_split_stability_depth_2(self):
        np.random.seed(42)
        t = np.linspace(0, 10, 200)
        x1 = np.sin(t) + np.random.normal(0, 0.05, 200)
        x2 = np.sin(t) * 0.9 + np.random.normal(0, 0.05, 200)
        x3 = np.cos(t) + np.random.normal(0, 0.05, 200)
        data = np.column_stack([x1, x2, x3])
        res = recursive_split_stability(data, depth=2, min_stability=0.15)
        assert res.depth == 2
        assert len(res.leaf_stabilities) == 4
        assert res.to_dict()["depth"] == 2

    def test_recursive_split_stability_pruning_unstable(self):
        np.random.seed(123)
        # Incoherent uncorrelated data
        data = np.random.normal(0, 1, (64, 4))
        # High threshold triggers instability
        res = recursive_split_stability(data, depth=1, min_stability=0.99)
        assert res.is_stable is False


# =============================================================================
# Feature 23: Coarse-to-Fine Consensus Network
# =============================================================================
class TestFeature23_ConsensusNetwork:
    def test_consensus_single_survivor(self):
        mat = np.array([[1.0, 0.6], [0.6, 1.0]])
        cons = build_consensus_network([mat], [0.8], ["A", "B"])
        assert cons.is_symmetric is True
        assert cons.is_bounded is True
        assert len(cons.ranked_edges) == 1
        assert cons.ranked_edges[0].consensus_weight == 0.6

    def test_consensus_stability_weighting(self):
        m1 = np.array([[1.0, 0.8], [0.8, 1.0]])
        m2 = np.array([[1.0, 0.2], [0.2, 1.0]])
        # Survivor 1 has much higher stability than survivor 2
        cons = build_consensus_network([m1, m2], [0.9, 0.1], ["A", "B"])
        # Blended weight should be much closer to 0.8 than 0.2: 0.9*0.8 + 0.1*0.2 = 0.74
        assert cons.ranked_edges[0].consensus_weight > 0.70

    def test_consensus_clusters_from_partitions(self):
        m1 = np.eye(4)
        m2 = np.eye(4)
        # 2 clusters: {A, B} and {C, D}
        p1 = [0, 0, 1, 1]
        p2 = [0, 0, 1, 1]
        cons = build_consensus_network([m1, m2], [0.8, 0.8], ["A", "B", "C", "D"], partitions=[p1, p2])
        assert len(cons.consensus_clusters) == 2
        assert set(cons.consensus_clusters[0]) == {"A", "B"}
        assert set(cons.consensus_clusters[1]) == {"C", "D"}

    def test_consensus_serializability(self):
        mat = np.array([[1.0, 0.5], [0.5, 1.0]])
        cons = build_consensus_network([mat], [0.9], ["A", "B"])
        d = cons.to_dict()
        assert "matrix" in d
        assert "ranked_edges" in d
        assert "consensus_clusters" in d

    def test_consensus_edge_ranking_and_support(self):
        m = np.array([
            [1.0, 0.9, 0.3],
            [0.9, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        cons = build_consensus_network([m], [0.8], ["A", "B", "C"], families=["MI"])
        top = cons.get_top_edges(1)
        assert len(top) == 1
        assert top[0].source == "A"
        assert top[0].target == "B"
        assert "MI" in top[0].supporting_families


# =============================================================================
# Feature 24: HMAC-SHA256 Evidence Sealing & Verification
# =============================================================================
class TestFeature24_HMACEvidenceSealing:
    def test_canonical_json_ordering(self, hmac_secret_key):
        payload = {"b": 2, "a": 1}
        canon, _, _ = canonical_json_seal(payload, hmac_secret_key)
        assert canon == '{"a":1,"b":2}'

    def test_canonical_json_compact_separators(self, hmac_secret_key):
        payload = {"items": [1, 2, 3], "nested": {"k": "v"}}
        canon, _, _ = canonical_json_seal(payload, hmac_secret_key)
        assert ": " not in canon
        assert ", " not in canon

    def test_sha256_digest_hex_length(self, hmac_secret_key):
        payload = {"status": "ok"}
        _, digest, _ = canonical_json_seal(payload, hmac_secret_key)
        assert len(digest) == 64
        int(digest, 16)  # Must be valid hex

    def test_hmac_signature_hex_length(self, hmac_secret_key):
        payload = {"status": "ok"}
        _, _, sig = canonical_json_seal(payload, hmac_secret_key)
        assert len(sig) == 64
        int(sig, 16)

    def test_valid_signature_verification(self, hmac_secret_key):
        payload = {"stand": 14, "condition": "Nominal"}
        canon, _, sig = canonical_json_seal(payload, hmac_secret_key)
        assert verify_json_seal(canon, sig, hmac_secret_key) is True

    def test_tampered_payload_value_rejected(self, hmac_secret_key):
        payload = {"stand": 14, "condition": "Nominal"}
        canon, _, sig = canonical_json_seal(payload, hmac_secret_key)
        tampered = '{"condition":"Alert","stand":14}'
        assert verify_json_seal(tampered, sig, hmac_secret_key) is False

    def test_tampered_payload_whitespace_rejected(self, hmac_secret_key):
        payload = {"stand": 14}
        canon, _, sig = canonical_json_seal(payload, hmac_secret_key)
        tampered_whitespace = '{"stand": 14}'
        assert verify_json_seal(tampered_whitespace, sig, hmac_secret_key) is False

    def test_wrong_secret_key_rejected(self, hmac_secret_key):
        payload = {"stand": 14}
        canon, _, sig = canonical_json_seal(payload, hmac_secret_key)
        wrong_key = b"Different-Secret-Key-Bytes"
        assert verify_json_seal(canon, sig, wrong_key) is False

    def test_key_id_deterministic_fingerprint(self, hmac_secret_key):
        kid1 = compute_key_id(hmac_secret_key)
        kid2 = compute_key_id(hmac_secret_key)
        assert kid1 == kid2
        assert len(kid1) == 64

    def test_evidence_seal_container_lifecycle(self, hmac_secret_key):
        payload = {"subsystem": "S1_Hoisting", "active": True}
        seal = create_evidence_seal(payload, hmac_secret_key)
        assert verify_evidence_seal(seal, hmac_secret_key) is True
        assert verify_evidence_seal(seal, b"bad_key") is False
        d = seal.to_dict()
        assert d["algorithm"] == "hmac-sha256"

    def test_empty_or_invalid_secret_key_rejected(self):
        payload = {"test": 1}
        with pytest.raises(ValueError):
            canonical_json_seal(payload, b"")
        with pytest.raises(ValueError):
            canonical_json_seal(payload, None)  # type: ignore
        assert verify_json_seal('{"test":1}', "sig", b"") is False
