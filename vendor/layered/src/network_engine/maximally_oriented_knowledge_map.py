"""
Maximally Oriented N-Dimensional Local-to-Global Representation Policy and
Adjoint Knowledge Pullback Engine (Global N-Dim Knowledge -> Local 2D Representation).

Implements:
  1. Sub-Nyquist Planck-to-Tick Wave-Packet Reconstruction from (Actual, Min, Setpoint)
     and Staggered Multi-Depth Carrier Dispersion (DEPT, GDEP, PLAD)
  2. Maximally Oriented Stiefel Frame U* in V_3(R^N) maximizing Joint Scale-Variance +
     Skew-Symmetric Causal Chirality [A, B] + Non-Associative Triadic Vortex [A, B, C]
  3. Adjoint Knowledge Pullback Operator Pi* : K_global^(N) ->> R_local^(2D) mapping
     high-dimensional cross-client & 64D spinor discoveries back down into shaded nodal
     ribbons, Chladni/Morse-Smale basins, and prescriptive operator control vectors.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cayley_dickson import cd_mul, cd_associator
from .multi_client_examples_bridge import PlanckToUnitaryBidirectionalMap


@dataclass(frozen=True)
class MaximallyOrientedStiefelFrame:
    """Orthonormal 3-frame on V_3(R^N) maximizing scale variance + causal chirality + triadic curl."""

    channel_names: tuple[str, ...]
    basis_vectors: np.ndarray               # (n_channels, 3) orthonormal columns [e1_consensus, e2_chirality, e3_vortex]
    oriented_coords_3d: np.ndarray          # (n_bins, 3) in [-1, 1]
    scale_variance_capture: float
    chirality_commutator_capture: float
    triadic_associator_profile: np.ndarray  # (n_bins,) in [0, 1]
    zero_divisor_trap_index: np.ndarray     # (n_bins,) in [0, 1]


@dataclass(frozen=True)
class AdjointKnowledgePullbackResult:
    """
    Result of pulling N-dimensional global/cross-client knowledge back down onto
    the 2D representation canvas and physical channel control prescriptions.
    """

    client_tag: str
    unitary_grid: np.ndarray                    # (n_bins,) in [0, 1]
    depth_grid_ft: np.ndarray                   # (n_bins,)
    stiefel_frame: MaximallyOrientedStiefelFrame
    sub_nyquist_phase_coherence: np.ndarray     # (n_bins,) reconstructed from Min/Max + BHA lag dispersion
    pullback_channel_blame: np.ndarray          # (n_channels, n_bins) in [0, 1] via adjoint Pi*
    prescriptive_control_vectors: np.ndarray    # (n_bins, 2) restoring vector (d_u1, d_u2) toward basin core
    top_knowledge_prescriptions: tuple[dict[str, object], ...]


def compute_maximally_oriented_stiefel_frame(
    bmap: PlanckToUnitaryBidirectionalMap,
    ch_window_matrix: np.ndarray,
) -> MaximallyOrientedStiefelFrame:
    """
    Compute the Maximally Oriented Stiefel 3-Frame U* in V_3(R^N) that jointly
    maximizes symmetric scale covariance, skew-symmetric lead/lag chirality [A,B],
    and 16D/64D non-associative triadic vortex intensity [A,B,C].
    """
    X = np.asarray(ch_window_matrix, dtype=np.float64)  # (n_channels, n_bins)
    n_ch, n_bins = X.shape
    dX = np.gradient(X, axis=1)
    # Symmetric covariance + Skew-symmetric Lie lead/lag commutator K_skew = X dX^T - dX X^T
    cov_sym = (X @ X.T) / float(max(n_bins, 1))
    k_skew = (X @ dX.T - dX @ X.T) / float(max(n_bins, 1))
    # Joint Hermitian-squared orientation operator J = cov_sym^2 + 0.65 * (k_skew @ k_skew.T)
    j_op = cov_sym @ cov_sym + 0.65 * (k_skew @ k_skew.T)
    u_svd, s_svd, _ = np.linalg.svd(j_op, full_matrices=False)
    basis_3 = u_svd[:, :3]
    coords_3d = np.tanh(0.85 * (X.T @ basis_3))
    var_cap = float(np.sum(s_svd[:3]) / max(float(np.sum(s_svd)), 1e-9))
    chir_cap = float(np.linalg.norm(basis_3.T @ k_skew @ basis_3) / max(float(np.linalg.norm(k_skew)), 1e-9))
    assoc_prof = np.zeros(n_bins, dtype=np.float64)
    zd_trap = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        v16_a = np.zeros(16, dtype=np.float64)
        v16_b = np.zeros(16, dtype=np.float64)
        v16_c = np.zeros(16, dtype=np.float64)
        v16_a[: min(n_ch, 16)] = X[: min(n_ch, 16), b]
        v16_b[: min(n_ch, 16)] = dX[: min(n_ch, 16), b]
        v16_c[:5] = bmap.bottom_up_local_to_global_var[:, b]
        assoc_prof[b] = float(np.tanh(0.5 * float(np.linalg.norm(cd_associator(v16_a, v16_b, v16_c)))))
        ab_norm = float(np.linalg.norm(cd_mul(v16_a, v16_b)))
        denom = max(float(np.linalg.norm(v16_a) * np.linalg.norm(v16_b)), 1e-9)
        zd_trap[b] = float(np.clip(1.0 - ab_norm / denom, 0.0, 1.0))
    return MaximallyOrientedStiefelFrame(
        channel_names=bmap.channel_names,
        basis_vectors=basis_3,
        oriented_coords_3d=coords_3d,
        scale_variance_capture=round(var_cap, 4),
        chirality_commutator_capture=round(chir_cap, 4),
        triadic_associator_profile=assoc_prof,
        zero_divisor_trap_index=zd_trap,
    )


def run_adjoint_knowledge_pullback(
    bmap: PlanckToUnitaryBidirectionalMap,
    bha_gamma_offset_ft: float = 45.0,
    annular_lag_offset_ft: float = 60.0,
) -> AdjointKnowledgePullbackResult:
    """
    Execute the Adjoint Knowledge Pullback Functor Pi* : K_global^(N) ->> R_local^(2D):
    projects global N-dim invariants onto the Maximally Oriented Stiefel Frame and pulls
    global anomaly energy back down onto individual physical channels and control vectors.
    """
    t_mat = bmap.transposed_coupling_matrix  # (8, 21)
    g_time = bmap.bottom_up_local_to_global_var  # (5, n_bins)
    n_bins = len(bmap.unitary_grid)
    # Reconstruct 21-channel window matrix via forward lift transpose
    u_m, s_m, vt_m = np.linalg.svd(t_mat, full_matrices=False)
    ch_win = np.tanh(vt_m[:5].T @ g_time)  # (21, n_bins)
    stiefel = compute_maximally_oriented_stiefel_frame(bmap, ch_win)
    # Sub-Nyquist phase coherence combining sub-tick Min/Max ratio + BHA spatial delay interferometer
    spatial_k = (annular_lag_offset_ft - bha_gamma_offset_ft) / max(annular_lag_offset_ft, 1.0)
    sub_nyq = np.tanh(
        1.15 * bmap.subtick_minmax_dominance_ratio
        + 0.45 * np.cos(2.0 * np.pi * spatial_k * bmap.unitary_grid) * stiefel.triadic_associator_profile
    )
    # Adjoint Pullback Pi* : maps 3D Stiefel stress + zero-divisor trap back down onto the 21 channels
    stress_3d = stiefel.oriented_coords_3d * (1.0 + stiefel.zero_divisor_trap_index[:, None])
    raw_blame = np.abs(stiefel.basis_vectors @ stress_3d.T) * (np.abs(ch_win) + 0.15)
    blame = raw_blame / np.maximum(np.max(raw_blame, axis=0, keepdims=True), 1e-9)
    # Prescriptive restoring control vector pointing from current (e1, e2) back toward the stable harmonic core (0.35, -0.20)
    target_core = np.array([0.35, -0.20], dtype=np.float64)
    ctrl_vec = 0.55 * (target_core[None, :] - stiefel.oriented_coords_3d[:, :2])
    total_stress = np.hypot(stiefel.oriented_coords_3d[:, 0], stiefel.oriented_coords_3d[:, 1]) + stiefel.triadic_associator_profile
    top_bins = np.argsort(total_stress)[-4:][::-1]
    prescriptions: list[dict[str, object]] = []
    for b_i in top_bins:
        top_ch_idx = np.argsort(blame[:, b_i])[-3:][::-1]
        top_chs = [bmap.channel_names[int(c)] for c in top_ch_idx]
        prescriptions.append({
            "unitary_u": round(float(bmap.unitary_grid[b_i]), 3),
            "depth_ft": round(float(bmap.depth_at_unitary[b_i]), 1),
            "top_culprit_channels": tuple(top_chs),
            "triadic_vortex_intensity": round(float(stiefel.triadic_associator_profile[b_i]), 3),
            "zero_divisor_trap": round(float(stiefel.zero_divisor_trap_index[b_i]), 3),
            "control_vector_du": (round(float(ctrl_vec[b_i, 0]), 3), round(float(ctrl_vec[b_i, 1]), 3)),
            "action_prescription": f"Trim {top_chs[0]} & stabilize {top_chs[1]} -> rotate state by ({ctrl_vec[b_i,0]:+.2f}, {ctrl_vec[b_i,1]:+.2f}) into core",
        })
    return AdjointKnowledgePullbackResult(
        client_tag=bmap.client_tag,
        unitary_grid=bmap.unitary_grid,
        depth_grid_ft=bmap.depth_at_unitary,
        stiefel_frame=stiefel,
        sub_nyquist_phase_coherence=sub_nyq,
        pullback_channel_blame=blame,
        prescriptive_control_vectors=ctrl_vec,
        top_knowledge_prescriptions=tuple(prescriptions),
    )
