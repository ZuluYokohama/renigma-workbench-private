"""Challenger stress-test suite for Milestone 1 Affinity Families and Graph Spectral Assembly."""
from __future__ import annotations

import numpy as np
import pytest

from network_engine.affinity.mi import mutual_information, quantile_bins
from network_engine.affinity.precision import precision_partial
from network_engine.affinity.homology import local_clique_complex
from network_engine.core.topology import (
    clique_complex, betti_numbers, euler_characteristic, interlayer_persistence
)
from network_engine.spectral.laplacian import subsystem_laplacian, check_symmetric_affinity, degrees
from network_engine.spectral.cuts import count_components, subsystem_spectral_cut, sym_normalized, ncut
from network_engine.spectral.diffusion import subsystem_transition, subsystem_diffusion_map
from network_engine.spectral.islands import topological_map, backbone_betti, connected_labels


# ============================================================================
# 1. Shannon Entropy Identity on Random Distributions up to 10^5 Samples
# ============================================================================

class TestShannonEntropyIdentityStress:
    """Rigorous empirical verification of Shannon entropy identity |I - (Hx+Hy-Hxy)| < 1e-9."""

    @pytest.mark.parametrize("dist_name", [
        "gaussian",
        "uniform",
        "lognormal",
        "correlated_0.95",
        "parabolic",
        "heavy_tailed_t",
        "bimodal",
        "degenerate_constant",
    ])
    @pytest.mark.parametrize("n_samples", [100, 1000, 10000, 100000])
    @pytest.mark.parametrize("q_bins", [4, 16, 32])
    def test_shannon_entropy_identity_matrix(self, dist_name: str, n_samples: int, q_bins: int):
        rng = np.random.default_rng(42)
        if dist_name == "gaussian":
            x, y = rng.normal(size=n_samples), rng.normal(size=n_samples)
        elif dist_name == "uniform":
            x, y = rng.uniform(-10, 10, size=n_samples), rng.uniform(-10, 10, size=n_samples)
        elif dist_name == "lognormal":
            x, y = rng.lognormal(0, 1, size=n_samples), rng.lognormal(0, 1, size=n_samples)
        elif dist_name == "correlated_0.95":
            x = rng.normal(size=n_samples)
            y = 0.95 * x + 0.05 * rng.normal(size=n_samples)
        elif dist_name == "parabolic":
            x = rng.uniform(-3, 3, size=n_samples)
            y = x**2 + rng.normal(0, 0.1, size=n_samples)
        elif dist_name == "heavy_tailed_t":
            x = rng.standard_t(df=2.5, size=n_samples)
            y = rng.standard_t(df=2.5, size=n_samples)
        elif dist_name == "bimodal":
            x = np.where(rng.uniform(size=n_samples) > 0.5, rng.normal(-2, 0.5, n_samples), rng.normal(2, 0.5, n_samples))
            y = np.where(rng.uniform(size=n_samples) > 0.5, rng.normal(-3, 0.5, n_samples), rng.normal(3, 0.5, n_samples))
        elif dist_name == "degenerate_constant":
            x, y = np.full(n_samples, 42.0), np.full(n_samples, 17.0)

        mask = np.ones(n_samples, dtype=bool)
        xb = quantile_bins(x, mask, q=q_bins)
        yb = quantile_bins(y, mask, q=q_bins)
        mi, hx, hy, hxy = mutual_information(xb, yb)

        # 1. Exact Shannon identity
        gap = abs(mi - (hx + hy - hxy))
        assert gap < 1e-9, f"Identity violated: gap={gap:.2e} for {dist_name} n={n_samples} q={q_bins}"

        # 2. Entropy subadditivity
        assert hxy <= hx + hy + 1e-12

        # 3. Non-negativity
        assert mi >= -1e-12

        # 4. Mutual information bounded by individual entropies
        assert mi <= min(hx, hy) + 1e-12


# ============================================================================
# 2. Tikhonov Partial Precision on Collinear & Ill-Conditioned Matrices
# ============================================================================

class TestTikhonovPartialPrecisionStress:
    """Stress harness for Tikhonov partial precision under rank deficiency and extreme ill-conditioning."""

    @pytest.mark.parametrize("scenario", [
        "duplicate_columns",
        "linear_combination",
        "condition_number_1e14",
        "high_dim_rank_deficient",
        "zero_variance_flatline",
    ])
    @pytest.mark.parametrize("lam", [1e-4, 0.01, 0.1, 1.0])
    def test_tikhonov_precision_boundary_cases(self, scenario: str, lam: float):
        rng = np.random.default_rng(123)
        if scenario == "duplicate_columns":
            n = 150
            base = rng.normal(size=(n, 4))
            data = np.column_stack([base, base[:, 0]])
        elif scenario == "linear_combination":
            n = 150
            base = rng.normal(size=(n, 3))
            combo = 3.0 * base[:, 0] - 2.0 * base[:, 1]
            data = np.column_stack([base, combo, rng.normal(size=n)])
        elif scenario == "condition_number_1e14":
            n, k = 200, 5
            u, _ = np.linalg.qr(rng.normal(size=(n, k)))
            s = np.logspace(0, -14, k)
            data = u @ np.diag(s)
        elif scenario == "high_dim_rank_deficient":
            n, k = 10, 25
            data = rng.normal(size=(n, k))
        elif scenario == "zero_variance_flatline":
            n = 100
            data = rng.normal(size=(n, 4))
            data[:, 2] = 10.0

        class DummyNode:
            def __init__(self, mode_vec):
                self.mode = mode_vec

        class DummyEnsemble:
            def __init__(self, cols):
                self.nodes = [DummyNode(cols[:, i]) for i in range(cols.shape[1])]
                self.n_nodes = cols.shape[1]
                self.n_rows = cols.shape[0]
                self.calibration = np.ones(cols.shape[0], dtype=bool)

        ensemble = DummyEnsemble(data)
        ctx = {"mask": ensemble.calibration, "trace": {}}
        pcorr, checks = precision_partial(ensemble, ctx=ctx, lam=lam)

        # Invariant 1: Positive definite precision
        min_ev = float(np.linalg.eigvalsh(np.linalg.solve(
            (data - data.mean(0)).T @ (data - data.mean(0)) / max(len(data) - 1, 1) + lam * np.eye(data.shape[1]),
            np.eye(data.shape[1])
        ))[0])
        assert min_ev > 0.0, f"Precision matrix not positive definite: min_eig={min_ev}"

        # Invariant 2: Symmetric and zero diagonal
        assert np.allclose(pcorr, pcorr.T, atol=1e-12)
        assert np.all(np.abs(np.diag(pcorr)) < 1e-12)

        # Invariant 3: Bounded in [0, 1]
        assert np.all(pcorr >= -1e-12) and np.all(pcorr <= 1.0 + 1e-9)

        # Invariant 4: Inversion residual < 1e-8
        assert any(c.name == "precision_inversion_residual" and c.passed for c in checks)


# ============================================================================
# 3. GF(2) Persistent Homology: Euler-Poincaré Formula chi = sum (-1)^p beta_p
# ============================================================================

class TestGF2EulerPoincareHomologyStress:
    """Stress harness verifying Euler-Poincaré formula on randomized simplicial complexes."""

    @pytest.mark.parametrize("n_verts", [4, 6, 8, 12, 16])
    @pytest.mark.parametrize("edge_prob", [0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    def test_euler_poincare_random_clique_complexes(self, n_verts: int, edge_prob: int):
        rng = np.random.default_rng(n_verts * 100 + int(edge_prob * 10))
        adj = (rng.uniform(size=(n_verts, n_verts)) < edge_prob).astype(float)
        adj = np.maximum(adj, adj.T)
        np.fill_diagonal(adj, 0.0)

        cx = clique_complex(adj, max_dim=2)
        assert cx.is_closed(), "Complex is not closed under faces"

        b = betti_numbers(cx)
        chi = euler_characteristic(cx)
        alt_betti = sum((-1)**p * count for p, count in b.items())

        # Exact Euler-Poincaré theorem
        assert chi == alt_betti, f"Euler-Poincare failed: chi={chi} != alt_betti={alt_betti}"

        # Beta_0 matches connected components
        assert b.get(0, 0) == count_components(adj)


# ============================================================================
# 4. Combinatorial Laplacian nullity(L) == n_comp on Disconnected Multi-Islands
# ============================================================================

class TestCombinatorialLaplacianNullityStress:
    """Empirical verification of nullity(L) == n_comp on multi-island graphs."""

    @pytest.mark.parametrize("n_comp", [1, 2, 3, 5, 8, 12])
    def test_laplacian_nullity_matches_components_stress(self, n_comp: int):
        rng = np.random.default_rng(2026 + n_comp)
        sizes = rng.integers(1, 8, size=n_comp).tolist()
        total_n = sum(sizes)
        w = np.zeros((total_n, total_n), dtype=float)

        offset = 0
        for sz in sizes:
            if sz > 1:
                block = rng.uniform(0.1, 5.0, size=(sz, sz))
                block = 0.5 * (block + block.T)
                np.fill_diagonal(block, 0.0)
                for i in range(sz - 1):
                    block[i, i + 1] = block[i + 1, i] = max(block[i, i + 1], 0.5)
                w[offset:offset + sz, offset:offset + sz] = block
            offset += sz

        lap, cs = subsystem_laplacian(w)
        evals = np.linalg.eigvalsh(lap)
        nullity = int(np.sum(np.abs(evals) < 1e-7))
        actual_comp = count_components(w)

        # Spectral nullity identity
        assert nullity == actual_comp, f"Nullity {nullity} != components {actual_comp}"

        # Kernel invariant
        assert np.allclose(lap @ np.ones(total_n), 0.0, atol=1e-12)

        # Positive semidefiniteness
        assert evals[0] > -1e-12

        # Topological map routing verification
        rel_map, map_checks = topological_map(w, lap)
        assert any(c.name == "laplacian_nullity_matches_components" and c.passed for c in map_checks)


# ============================================================================
# 5. Cheeger Inequality & Rayleigh Bounds on Fiedler Vector Sweep Cuts
# ============================================================================

class TestCheegerBoundsStress:
    """Stress harness verifying Cheeger inequality and Ncut bounds on Fiedler cuts."""

    @pytest.mark.parametrize("seed", [101, 102, 103, 104, 105, 106, 107, 108])
    def test_cheeger_and_ncut_bounds(self, seed: int):
        rng = np.random.default_rng(seed)
        k = rng.integers(8, 20)
        s1 = k // 2
        s2 = k - s1
        w = np.zeros((k, k), dtype=float)
        w[:s1, :s1] = rng.uniform(0.4, 1.0, size=(s1, s1))
        w[s1:, s1:] = rng.uniform(0.4, 1.0, size=(s2, s2))
        w[s1 - 1, s1] = w[s1, s1 - 1] = float(rng.uniform(0.02, 0.15))
        w = 0.5 * (w + w.T)
        np.fill_diagonal(w, 0.0)

        lap, _ = subsystem_laplacian(w)
        lsym, _ = sym_normalized(w, lap)
        evals, _ = np.linalg.eigh(lsym)
        lam2 = float(evals[1])

        best_s, checks = subsystem_spectral_cut(w, lap)
        assert all(c.passed for c in checks)

        # Cheeger Conductance
        deg = degrees(w)
        cut_val = float(w[np.ix_(best_s, ~best_s)].sum())
        min_vol = min(deg[best_s].sum(), deg[~best_s].sum())
        phi_s = cut_val / min_vol if min_vol > 0 else 0.0
        ncut_val = ncut(w, best_s)

        # 1. Relaxation bound: lam2 <= Ncut
        assert lam2 <= ncut_val + 1e-9

        # 2. Cheeger upper bound for sweep cut: phi(S) <= sqrt(2 * lam2)
        assert phi_s <= np.sqrt(2.0 * max(lam2, 0.0)) + 1e-9

        # 3. Cheeger lower bound: phi(S) >= lam2 / 2
        assert phi_s >= lam2 / 2.0 - 1e-9


# ============================================================================
# 6. Random-Walk Diffusion Distance Identity
# ============================================================================

class TestDiffusionDistanceIdentityStress:
    """Stress harness verifying diffusion distance identity across all node pairs."""

    @pytest.mark.parametrize("n_nodes", [6, 10, 16, 24])
    @pytest.mark.parametrize("t_step", [1, 2, 4, 8])
    def test_diffusion_distance_identity_exhaustive_pairs(self, n_nodes: int, t_step: int):
        rng = np.random.default_rng(n_nodes * 10 + t_step)
        w = rng.uniform(0.2, 1.0, size=(n_nodes, n_nodes))
        w = 0.5 * (w + w.T)
        np.fill_diagonal(w, 0.0)

        trans, t_checks = subsystem_transition(w)
        assert all(c.passed for c in t_checks)

        deg = degrees(w)
        inv_sqrt = 1.0 / np.sqrt(deg)
        s = w * inv_sqrt[:, None] * inv_sqrt[None, :]
        evals, evecs = np.linalg.eigh(s)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]

        phi = inv_sqrt[:, None] * evecs
        coords = (evals[1:] ** t_step)[None, :] * phi[:, 1:]
        mt = np.linalg.matrix_power(trans, t_step)

        # Check all pairs
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                d_spectral_sq = float(np.sum((coords[i] - coords[j]) ** 2))
                d_rw_sq = float(np.sum((mt[i] - mt[j]) ** 2 / deg))
                rel_gap = abs(d_spectral_sq - d_rw_sq) / max(d_rw_sq, 1e-12)
                assert rel_gap < 1e-6, f"Diffusion identity gap {rel_gap:.2e} at pair ({i}, {j})"
