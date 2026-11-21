"""Dedicated unit test suite for Cellular Sheaf Process Stalks & Cocycle Engine (Features 19–22)."""
import pytest
import numpy as np
import networkx as nx

from network_engine.sheaf import (
    ProcessGraph,
    ProcessNode,
    ProcessEdge,
    StructureStalk,
    StructureMorphism,
    CocycleResult,
    align_residue_numbering,
    validate_morphism_alignment,
    is_scrambled_morphism,
    compute_contact_order,
    verify_loop_closure,
    score_unfolding_path,
    rank_unfolding_paths,
    find_minimum_cost_unfolding_path,
    build_toy_bead_chain_sheaf,
)


@pytest.fixture
def local_bead_chain():
    """Returns a freshly instantiated toy bead-chain sheaf and paths."""
    return build_toy_bead_chain_sheaf()


# =============================================================================
# Feature 19: Cellular Sheaf Process Stalks
# =============================================================================
class TestFeature19_CellularSheafProcessStalks:
    def test_sheaf_initialization_empty(self):
        sheaf = ProcessGraph()
        assert len(sheaf.nodes) == 0
        assert len(sheaf.edges) == 0
        assert sheaf.states == {}
        assert sheaf.operations == []

    def test_add_process_states_with_structure_stalks(self):
        sheaf = ProcessGraph()
        stalk_s0 = {"b1": ["b2"], "b2": ["b1"]}
        sheaf.add_state("S0_unfolded", stalk_s0)
        assert "S0_unfolded" in sheaf.nodes
        node = sheaf.nodes["S0_unfolded"]
        assert node.structure_stalk == stalk_s0
        assert node.id == "S0_unfolded"
        assert isinstance(node.structure_graph, StructureStalk)

    def test_add_operation_edges_with_morphisms(self):
        sheaf = ProcessGraph()
        sheaf.add_state("S0", {"b1": ["b2"]})
        sheaf.add_state("S1", {"b1": ["b2"]})
        morphism = {"b1": "b1", "b2": "b2"}
        edge = sheaf.add_operation("e01", "S0", "S1", "fold_A", morphism, barrier_cost=2.0)
        assert "e01" in sheaf.edges
        assert edge.source_state == "S0"
        assert edge.target_state == "S1"
        assert edge.operation == "fold_A"
        assert edge.morphism == morphism
        assert edge.barrier_cost == 2.0
        assert edge.map_node("b1") == "b1"
        assert edge.src == "S0"
        assert edge.dst == "S1"

    def test_compose_morphisms_single_edge(self):
        sheaf = ProcessGraph()
        sheaf.add_operation("e1", "S0", "S1", "op1", {"a": "x", "b": "y"})
        composed = sheaf.compose_morphisms(["e1"])
        assert composed == {"a": "x", "b": "y"}

    def test_compose_morphisms_multi_step_walk(self):
        sheaf = ProcessGraph()
        sheaf.add_operation("e1", "S0", "S1", "op1", {"a": "b", "c": "d"})
        sheaf.add_operation("e2", "S1", "S2", "op2", {"b": "e", "d": "f"})
        sheaf.add_operation("e3", "S2", "S3", "op3", {"e": "final_1", "f": "final_2"})
        composed = sheaf.compose_morphisms(["e1", "e2", "e3"])
        assert composed == {"a": "final_1", "c": "final_2"}

    def test_compose_morphisms_empty_path(self):
        sheaf = ProcessGraph()
        assert sheaf.compose_morphisms([]) == {}

    def test_compose_morphisms_unmapped_keys_pass_through(self):
        sheaf = ProcessGraph()
        sheaf.add_operation("e1", "S0", "S1", "op1", {"a": "b"})
        sheaf.add_operation("e2", "S1", "S2", "op2", {"other": "other_target"})
        # 'b' is not in e2 mapping, so it passes through as 'b'
        composed = sheaf.compose_morphisms(["e1", "e2"])
        assert composed["a"] == "b"

    def test_structure_graph_retrieval_by_state(self):
        sheaf = ProcessGraph()
        sheaf.add_state("S_folded", {"r1": ["r2", "r3"], "r2": ["r1"], "r3": ["r1"]})
        stalk = sheaf.nodes["S_folded"].structure_stalk
        assert len(stalk["r1"]) == 2
        assert "r2" in stalk["r1"]
        assert "r3" in stalk["r1"]
        sg = sheaf.get_structure_graph("S_folded")
        assert isinstance(sg, StructureStalk)
        assert sg.degree("r1") == 2

    def test_structure_stalk_networkx_conversion(self):
        stalk = StructureStalk.from_dict("S1", {"r1": ["r2"], "r2": ["r1"]})
        g = stalk.to_networkx()
        assert isinstance(g, nx.Graph)
        assert set(g.nodes()) == {"r1", "r2"}
        assert g.has_edge("r1", "r2")
        # Round trip
        stalk_roundtrip = StructureStalk.from_networkx("S1", g)
        assert stalk_roundtrip.adjacency == stalk.adjacency

    def test_structure_stalk_adjacency_matrix(self):
        stalk = StructureStalk.from_dict("S1", {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2"]})
        mat, node_order = stalk.to_adjacency_matrix()
        assert node_order == ["b1", "b2", "b3"]
        assert mat.shape == (3, 3)
        assert mat[0, 1] == 1.0
        assert mat[1, 0] == 1.0
        assert mat[1, 2] == 1.0
        assert mat[0, 2] == 0.0

    def test_structure_stalk_contact_order(self):
        stalk_linear = StructureStalk.from_dict("S0", {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2"]})
        # Only local contacts (|1-2| = 1, |2-3| = 1), so non-local contact order is 0.0
        assert stalk_linear.compute_contact_order() == 0.0

        stalk_folded = StructureStalk.from_dict("S3", {"b1": ["b2", "b3"], "b2": ["b1", "b3"], "b3": ["b1", "b2"]})
        # Non-local contact (b1-b3, delta=2), seq_len = 3 - 1 + 1 = 3 => CO = 2 / (3 * 1) = 0.6667
        co = stalk_folded.compute_contact_order()
        assert co > 0.0
        assert abs(co - (2.0 / 3.0)) < 1e-4

    def test_align_residue_numbering(self):
        stalk1 = StructureStalk.from_dict("S1", {"b1": ["b2"], "b2": ["b1"]})
        stalk2 = StructureStalk.from_dict("S2", {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2"]})
        mapping = align_residue_numbering(stalk1, stalk2)
        assert mapping == {"b1": "b1", "b2": "b2"}

    def test_validate_morphism_alignment(self):
        s1 = {"b1": ["b2"], "b2": ["b1"]}
        s2 = {"b1": ["b2"], "b2": ["b1"]}
        valid, issues = validate_morphism_alignment({"b1": "b1"}, s1, s2)
        assert valid is True
        assert len(issues) == 0

        invalid, issues = validate_morphism_alignment({"b99": "b1"}, s1, s2)
        assert invalid is False
        assert len(issues) > 0

    def test_process_graph_networkx_conversion(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        g = sheaf.to_networkx(multigraph=True)
        assert isinstance(g, nx.MultiDiGraph)
        assert len(g.nodes) == 4
        assert len(g.edges) == 5


# =============================================================================
# Feature 20: Loop-Closure & Cocycle Consistency Checks
# =============================================================================
class TestFeature20_LoopClosureCocycleChecks:
    def test_commuting_paths_zero_cocycle(self, local_bead_chain):
        sheaf, path_a, path_b, _ = local_bead_chain
        ok, cocycle = sheaf.verify_loop_closure(path_a, path_b)
        assert ok is True
        assert cocycle == 0.0

    def test_divergent_paths_nonzero_cocycle(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        ok, cocycle = sheaf.verify_loop_closure(path_a, path_scrambled)
        assert ok is False
        assert cocycle > 0.0

    def test_cocycle_norm_scaling_fraction(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        _, cocycle = sheaf.verify_loop_closure(path_a, path_scrambled)
        assert 0.0 < cocycle <= 1.0
        assert abs(cocycle - 2.0 / 3.0) < 1e-4

    def test_loop_closure_identical_path(self, local_bead_chain):
        sheaf, path_a, _, _ = local_bead_chain
        ok, cocycle = sheaf.verify_loop_closure(path_a, path_a)
        assert ok is True
        assert cocycle == 0.0

    def test_loop_closure_symmetric_discrepancy(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        ok1, norm1 = sheaf.verify_loop_closure(path_a, path_scrambled)
        ok2, norm2 = sheaf.verify_loop_closure(path_scrambled, path_a)
        assert ok1 == ok2 is False
        assert norm1 == norm2

    def test_cocycle_result_tuple_unpacking_and_attributes(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        res = sheaf.verify_loop_closure(path_a, path_scrambled)
        # Test 2-tuple unpacking
        ok, norm = res
        assert ok is False
        assert norm > 0.0
        # Test attribute access
        assert res.is_consistent is False
        assert res.cocycle_norm == norm
        assert res.discrepancy_subgraph is not None
        assert "nodes" in res.discrepancy_subgraph
        assert set(res.discrepancy_subgraph["nodes"]) == {"b1", "b3"}
        # Test helper methods
        t3 = res.as_tuple3()
        assert len(t3) == 3
        d = res.to_dict()
        assert d["is_consistent"] is False

    def test_verify_loop_closure_standalone_function(self, local_bead_chain):
        sheaf, path_a, path_b, _ = local_bead_chain
        res = verify_loop_closure(sheaf, path_a, path_b)
        assert res.is_consistent is True

    def test_empty_paths_cocycle(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        res = sheaf.verify_loop_closure([], [])
        assert res.is_consistent is True
        assert res.cocycle_norm == 0.0


# =============================================================================
# Feature 21: Unfolding Path Barrier/Cost Scoring
# =============================================================================
class TestFeature21_UnfoldingPathScorer:
    def test_single_edge_unfolding_cost(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        cost = sheaf.score_unfolding_path(["e01"])
        assert cost == 2.0

    def test_multi_edge_unfolding_cost_accumulation(self, local_bead_chain):
        sheaf, path_a, _, _ = local_bead_chain
        cost = sheaf.score_unfolding_path(path_a)
        assert cost == 2.0 + 3.0 == 5.0

    def test_alternate_pathways_min_cost(self, local_bead_chain):
        sheaf, path_a, path_b, _ = local_bead_chain
        cost_a = sheaf.score_unfolding_path(path_a)
        cost_b = sheaf.score_unfolding_path(path_b)
        assert cost_a == cost_b == 5.0

    def test_scrambled_path_excess_barrier_cost(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        cost_native = sheaf.score_unfolding_path(path_a)
        cost_scrambled = sheaf.score_unfolding_path(path_scrambled)
        assert cost_scrambled == 2.5 + 9.9 == 12.4
        assert cost_scrambled > cost_native

    def test_empty_unfolding_path_zero_cost(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        assert sheaf.score_unfolding_path([]) == 0.0

    def test_non_negative_costs_invariant(self, local_bead_chain):
        sheaf, path_a, path_b, path_scrambled = local_bead_chain
        for p in (path_a, path_b, path_scrambled):
            assert sheaf.score_unfolding_path(p) >= 0.0

    def test_cost_matrix_scoring(self, local_bead_chain):
        sheaf, path_a, _, _ = local_bead_chain
        # 1D cost matrix
        cost1 = score_unfolding_path(path_a, cost_matrix=np.array([1.5, 2.5]))
        assert cost1 == 4.0

    def test_rank_unfolding_paths(self, local_bead_chain):
        sheaf, path_a, path_b, path_scrambled = local_bead_chain
        ranked = rank_unfolding_paths([path_scrambled, path_a, path_b], sheaf=sheaf)
        assert len(ranked) == 3
        # Lowest cost paths first (cost 5.0 before cost 12.4)
        assert ranked[0][1] == 5.0
        assert ranked[1][1] == 5.0
        assert ranked[2][1] == 12.4

    def test_find_minimum_cost_unfolding_path_dijkstra(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        path, cost = find_minimum_cost_unfolding_path(sheaf, "S0_unfolded", "S3_native")
        assert cost == 5.0
        assert path in (["e01", "e13"], ["e02", "e23"])


# =============================================================================
# Feature 22: Toy Bead-Chain Test with Scrambled Control
# =============================================================================
class TestFeature22_ToyBeadChainModel:
    def test_bead_chain_initialization(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        assert "S0_unfolded" in sheaf.nodes
        assert "S1_foldA" in sheaf.nodes
        assert "S2_foldB" in sheaf.nodes
        assert "S3_native" in sheaf.nodes
        assert len(sheaf.nodes) == 4
        assert len(sheaf.edges) >= 5

    def test_native_path_a_morphism_identity(self, local_bead_chain):
        sheaf, path_a, _, _ = local_bead_chain
        morph_a = sheaf.compose_morphisms(path_a)
        assert morph_a == {"b1": "b1", "b2": "b2", "b3": "b3"}

    def test_native_path_b_morphism_identity(self, local_bead_chain):
        sheaf, _, path_b, _ = local_bead_chain
        morph_b = sheaf.compose_morphisms(path_b)
        assert morph_b == {"b1": "b1", "b2": "b2", "b3": "b3"}

    def test_native_paths_loop_closure_agreement(self, local_bead_chain):
        sheaf, path_a, path_b, _ = local_bead_chain
        ok, cocycle = sheaf.verify_loop_closure(path_a, path_b)
        assert ok is True
        assert cocycle == 0.0

    def test_scrambled_negative_control_fails_loop_closure(self, local_bead_chain):
        sheaf, path_a, _, path_scrambled = local_bead_chain
        ok, cocycle = sheaf.verify_loop_closure(path_a, path_scrambled)
        assert ok is False
        assert cocycle > 0.0
        assert cocycle >= 0.5

    def test_structure_stalk_contact_counts(self, local_bead_chain):
        sheaf, _, _, _ = local_bead_chain
        # S0 has 2 contacts: (b1-b2), (b2-b3)
        assert len(sheaf.nodes["S0_unfolded"].structure_stalk["b1"]) == 1
        # S3 native has all 3 contacts: (b1-b2), (b2-b3), (b1-b3)
        assert len(sheaf.nodes["S3_native"].structure_stalk["b1"]) == 2
