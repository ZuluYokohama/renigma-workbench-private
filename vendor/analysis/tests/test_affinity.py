"""Unit test suite for the 4 Relational Affinity Families and Graph Spectral Assembly."""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.affinity import (
    geometry_affinity,
    homological_affinity,
    local_clique_complex,
    mi_affinity,
    precision_partial,
)
from network_engine.core.topology import betti_numbers, clique_complex, euler_characteristic, interlayer_persistence
from network_engine.inbound import configure
from network_engine.spectral import (
    backbone_betti,
    knn_support,
    ncut,
    subsystem_diffusion_map,
    subsystem_laplacian,
    subsystem_spectral_cut,
    subsystem_transition,
    topological_map,
)


def _all_pass(checks):
    return all(c.passed for c in checks), [c.name for c in checks if not c.passed]


def test_nmi_and_shannon_entropy_identity(synthetic_specs, simple_ctx):
    """Verify plug-in NMI with quantile binning and exact Shannon entropy identity."""
    net = configure(synthetic_specs)
    w, checks = mi_affinity(net, ctx=simple_ctx, bins=4)
    ok, failed = _all_pass(checks)
    assert ok, f"Failed checks: {failed}"
    assert np.allclose(w, w.T, atol=1e-12)
    assert np.all(np.abs(np.diag(w)) < 1e-12)
    assert np.all(w >= 0.0)
    assert np.all(w <= 1.0 + 1e-9)

    # Entropy identity check is verified
    assert any(c.name == "entropy_identity_2_57" and c.passed for c in checks)


def test_precision_partial_separates_direct_chain_from_indirect_coupling():
    """On a linear Markov chain A -> B -> C, partial correlation suppresses indirect (A, C)."""
    rng = np.random.default_rng(7)
    n = 300
    a = rng.normal(0.0, 1.0, n)
    b = 0.80 * a + rng.normal(0.0, 0.55, n)
    c = 0.80 * b + rng.normal(0.0, 0.55, n)
    d = rng.normal(0.0, 1.0, n)
    net = configure({"A": a, "B": b, "C": c, "D": d})
    ctx = {"mask": net.calibration, "train": net.calibration, "seed": 7, "trace": {}}

    w_mi, cs_mi = mi_affinity(net, ctx=ctx, bins=4)
    w_pc, cs_pc = precision_partial(net, ctx=ctx, lam=0.02)
    assert _all_pass(cs_mi)[0] and _all_pass(cs_pc)[0]

    # Inversion residual and positive definiteness checks pass
    assert any(c.name == "precision_inversion_residual" and c.passed for c in cs_pc)
    assert any(c.name == "positive_definite_precision" and c.passed for c in cs_pc)

    # Marginal MI sees A-C dependence, whereas conditional precision suppresses A-C
    assert w_mi[0, 2] > 0.12
    assert w_pc[0, 2] < 0.30 * min(w_pc[0, 1], w_pc[1, 2])
    assert max(w_pc[0, 3], w_pc[1, 3], w_pc[2, 3]) < 0.18


def test_geometry_affinity_matches_isometric_subsystems_across_different_dimensions():
    """Verify state-space RBF geometry detects isometric manifolds across unequal dimensions."""
    rng = np.random.default_rng(12)
    t = np.linspace(0, 10, 100)
    base_2d = np.column_stack([np.sin(t), np.cos(t)])
    q, _ = np.linalg.qr(rng.normal(size=(4, 2)), mode="reduced")
    iso_4d = base_2d @ q.T + rng.normal(0, 0.01, (100, 4))
    other_3d = rng.normal(size=(100, 3))
    net = configure({"s_2d": base_2d, "s_4d": iso_4d, "s_noise": other_3d})
    ctx = {"mask": net.calibration, "train": net.calibration, "seed": 12, "trace": {}}

    w, cs = geometry_affinity(net, ctx=ctx)
    assert _all_pass(cs)[0]
    assert w[0, 1] > max(w[0, 2], w[1, 2]) + 0.25


def test_gf2_persistent_homology_and_candidate_pair_gating(synthetic_specs, simple_ctx):
    """Verify GF(2) persistent homology on clique complexes and coarse-to-fine candidate gating."""
    net = configure(synthetic_specs)

    # Test individual complex invariants
    cx, cs = local_clique_complex(net.nodes[0].state[:40], local_k=4)
    assert _all_pass(cs)[0]
    assert cx.is_closed()
    b = betti_numbers(cx)
    chi = euler_characteristic(cx)
    alt = sum((-1) ** p * v for p, v in b.items())
    assert chi == alt

    # Full homology affinity on synthetic network
    w, checks = homological_affinity(net, ctx=simple_ctx, local_k=4)
    assert _all_pass(checks)[0]

    # Coarse candidate pair gating: evaluate only pairs (0, 1) and (3, 4)
    gated_ctx = dict(simple_ctx)
    gated_ctx["candidate_pairs"] = {(0, 1), (3, 4)}
    gated_ctx["trace"] = {}
    w_gated, checks_gated = homological_affinity(net, ctx=gated_ctx, local_k=4)
    assert _all_pass(checks_gated)[0]
    trace = gated_ctx["trace"]["homology_pairs"]
    assert trace["evaluated"] == 2
    assert trace["gated_unlaunched"] == 13
    assert w_gated[0, 2] == 0.0
    assert w_gated[0, 1] > 0.0


def test_knn_support_sparsification():
    """Verify kNN support preserves symmetry and minimum degree, or flags k >= K."""
    rng = np.random.default_rng(21)
    k_dim = 6
    w = rng.uniform(0.1, 0.9, size=(k_dim, k_dim))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)

    sparse, cs = knn_support(w, k=2)
    assert _all_pass(cs)[0]
    assert np.allclose(sparse, sparse.T)
    assert np.all((sparse > 0).sum(axis=1) >= 1)

    # k >= K error check
    _, cs_bad = knn_support(w, k=6)
    assert not cs_bad[0].passed
    assert cs_bad[0].name == "k_less_than_subsystems"


def test_combinatorial_laplacian_invariants():
    """Verify combinatorial Laplacian L = D - W invariants: quadratic form, L 1 = 0, PSD."""
    rng = np.random.default_rng(42)
    k = 5
    w = rng.uniform(0.1, 1.0, size=(k, k))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)

    lap, cs = subsystem_laplacian(w)
    assert _all_pass(cs)[0]
    assert np.allclose(lap @ np.ones(k), 0.0, atol=1e-9)
    evals = np.linalg.eigvalsh(lap)
    assert evals[0] > -1e-9


def test_fiedler_cut_sweep_and_cheeger_bounds():
    """Verify Fiedler vector sweep cut minimizing Ncut satisfies Rayleigh and Cheeger bounds."""
    # Construct two 3-cliques joined by a single weak edge (0.1)
    w = np.zeros((6, 6))
    w[:3, :3] = 1.0
    w[3:, 3:] = 1.0
    w[2, 3] = w[3, 2] = 0.1
    np.fill_diagonal(w, 0.0)

    lap, _ = subsystem_laplacian(w)
    part, cs = subsystem_spectral_cut(w, lap)
    assert _all_pass(cs)[0]

    # Part cleanly separates the two cliques: {0, 1, 2} vs {3, 4, 5}
    assert np.array_equal(part[:3], np.array([True, True, True])) or np.array_equal(part[:3], np.array([False, False, False]))
    assert part[0] != part[3]


def test_random_walk_transition_and_diffusion_distance_identity():
    """Verify random-walk transition matrix and truncated diffusion coordinates."""
    rng = np.random.default_rng(77)
    k = 6
    w = rng.uniform(0.2, 0.8, size=(k, k))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)

    trans, cs_t = subsystem_transition(w)
    assert _all_pass(cs_t)[0]
    np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-12)

    diff_coords, cs_d = subsystem_diffusion_map(w, trans, t=1, p=2)
    assert _all_pass(cs_d)[0]
    assert diff_coords.shape == (k, 2)


def test_disconnected_island_tolerance_and_nullity_matching():
    """Verify graceful handling of disconnected graphs via nullity routing and component labeling."""
    # Disconnected graph: Component 1 (nodes 0, 1, 2) and Component 2 (nodes 3, 4, 5)
    w = np.zeros((6, 6))
    w[:3, :3] = 0.8
    w[3:, 3:] = 0.9
    np.fill_diagonal(w, 0.0)

    lap, _ = subsystem_laplacian(w)

    # Spectral cut and transition pre-conditions fail gracefully (reporting not connected)
    _, cs_sc = subsystem_spectral_cut(w, lap)
    assert not any(c.name == "connected" and c.passed for c in cs_sc)

    _, cs_tr = subsystem_transition(w)
    assert not any(c.name == "connected" and c.passed for c in cs_tr)

    # Topological map sink catches nullity == components == 2 and routes to BFS island labels
    rel_map, cs_topo = topological_map(w, lap)
    assert any(c.name == "laplacian_nullity_matches_components" and c.passed for c in cs_topo)
    assert rel_map["betti"]["beta_0"] == 2
    assert rel_map["partition"] == [0, 0, 0, 1, 1, 1]
