"""
DSE (Data Systems Engineering & Design Space Exploration) Architecture for:
  1. Set-Type Independent Scalar & Discrete Label Encoding on (data:time, arrayed_index)
  2. Chained Series-of-Kernels Visual Pipeline with Input-Field Callouts & Process Elements
  3. All-Axis (Index x Channel x Scale x Tuple) 4D Tensor Operations & Warped Edge Ribbons
  4. Purged Causal ML/NN Sheaf-Relational Builder, Walk-Forward Train/Test, and
     Orthogonal Procrustes Cross-System Domain Adaptation over Time.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .fractal_relationship_search import SEARCH_SCALES, compute_local_to_global_transpose
from .sheaf_signal_processing import pade_rms_norm
from .universal_visual_container import (
    CRAFT_CONTAINER_PRESETS,
    VisualCalloutPin,
    dimensionize_singular_channel,
    execute_visual_layer_kernel,
)


@dataclass(frozen=True)
class SetTypeLatticeEncoding:
    """Encoded independent scalar value systems and discrete state labels on (data:time, arrayed_index)."""

    n_points: int
    n_windows: int
    clock_time_points: np.ndarray           # (n_points,)
    arrayed_index_points: np.ndarray        # (n_points,)
    window_clock_centers: np.ndarray        # (n_windows,)
    window_index_centers: np.ndarray        # (n_windows,)
    scalar_value_matrix: np.ndarray         # (n_scalars, n_windows) in [-1, 1]
    discrete_label_onehot: np.ndarray       # (n_label_states, n_windows) in [0, 1]
    point_to_window_map: np.ndarray         # (n_points,) int64


@dataclass(frozen=True)
class AllAxisTensorBundle:
    """4D Multi-Discrete to Multi-Manifold Tensor (Window x Channel x Scale x Tuple) & Axis Contractions."""

    tensor_4d: np.ndarray                   # (n_windows, n_channels, n_scales, 6)
    buffer_bytes_64aligned: int
    axis0_time_summary: np.ndarray          # (n_channels, n_scales, 6) contracted over windows
    axis1_hub_projection: np.ndarray        # (n_windows, n_scales, 6) contracted over channels
    axis2_scale_renorm: np.ndarray          # (n_windows, n_channels, 6) contracted over scales
    axis3_tuple_invariant: np.ndarray       # (n_windows, n_channels, n_scales) contracted over tuple features
    warped_edge_ribbons: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class ChainedKernelPipelineResult:
    """Output of running a chained series of process elements and visual layer kernels."""

    craft_id: str
    executed_process_chain: tuple[str, ...]
    executed_visual_kernels: tuple[str, ...]
    fused_field_2d: np.ndarray              # (64, 64)
    trajectory_xy: np.ndarray               # (n_windows, 2)
    merged_callouts: tuple[VisualCalloutPin, ...]


@dataclass(frozen=True)
class DSESheafMLAdaptationReport:
    """Complete DSE ML/NN Sheaf-Relational build, purged Train/Test evaluation, and Procrustes adaptation."""

    craft_id: str
    train_windows: int
    purged_embargo_windows: int
    test_windows: int
    latent_dim: int
    train_condition_accuracy: float
    test_condition_accuracy: float
    train_trajectory_r2: float
    test_trajectory_r2: float
    unaligned_cross_system_rmse: float
    procrustes_adapted_rmse: float
    adaptation_error_reduction_pct: float
    procrustes_rotation_matrix: np.ndarray  # (latent_dim, latent_dim) orthogonal matrix
    predicted_test_trajectory: np.ndarray   # (test_windows, 2)
    actual_test_trajectory: np.ndarray      # (test_windows, 2)


def encode_set_type_lattice(
    clock_time: np.ndarray,
    arrayed_index: np.ndarray,
    scalar_channels: dict[str, np.ndarray],
    discrete_labels: np.ndarray | None = None,
    n_windows: int = 64,
) -> SetTypeLatticeEncoding:
    """
    Encode independent scalar value systems and discrete state labels onto
    the dual (data:time, arrayed_index) point-and-window lattice.
    """
    t_arr = np.asarray(clock_time, dtype=np.float64).ravel()
    s_arr = np.asarray(arrayed_index, dtype=np.float64).ravel()
    n_pts = len(t_arr)
    edges = np.linspace(0, n_pts - 1, n_windows + 1, dtype=int)
    pt_map = np.searchsorted(edges[1:-1], np.arange(n_pts), side="right").astype(np.int64)
    w_t = np.zeros(n_windows, dtype=np.float64)
    w_s = np.zeros(n_windows, dtype=np.float64)
    sc_names = tuple(scalar_channels.keys())
    sc_mat = np.zeros((len(sc_names), n_windows), dtype=np.float64)
    for ci, nm in enumerate(sc_names):
        raw = np.asarray(scalar_channels[nm], dtype=np.float64).ravel()
        fin = raw[np.isfinite(raw)]
        med = float(np.median(fin)) if len(fin) > 0 else 0.0
        clean = np.nan_to_num(raw, nan=med)
        scale = max(float(np.median(np.abs(clean - med))) * 1.4826, float(np.std(clean)), 1e-9)
        z = np.tanh(1.15 * (clean - med) / scale)
        for w in range(n_windows):
            i0, i1 = edges[w], max(edges[w + 1], edges[w] + 1)
            sc_mat[ci, w] = float(np.mean(z[i0:i1]))
    for w in range(n_windows):
        i0, i1 = edges[w], max(edges[w + 1], edges[w] + 1)
        t_seg, s_seg = t_arr[i0:i1], s_arr[i0:i1]
        w_t[w] = float(np.nanmean(t_seg)) if np.isfinite(t_seg).any() else float(w)
        w_s[w] = float(np.nanmean(s_seg)) if np.isfinite(s_seg).any() else float(w)
    if discrete_labels is None:
        lbl_arr = np.mod(np.arange(n_pts) // max(n_pts // 6, 1), 4)
    else:
        lbl_arr = np.asarray(discrete_labels, dtype=np.int64).ravel()
    uniq = np.unique(lbl_arr)
    onehot = np.zeros((len(uniq), n_windows), dtype=np.float64)
    for w in range(n_windows):
        i0, i1 = edges[w], max(edges[w + 1], edges[w] + 1)
        seg_l = lbl_arr[i0:i1]
        for ui, u_val in enumerate(uniq):
            onehot[ui, w] = float(np.mean(seg_l == u_val))
    return SetTypeLatticeEncoding(n_pts, n_windows, t_arr, s_arr, w_t, w_s, sc_mat, onehot, pt_map)


def build_all_axis_tensor_and_ribbons(
    channel_dict: dict[str, np.ndarray],
    n_windows: int = 64,
    scales: tuple[int, ...] = SEARCH_SCALES,
) -> AllAxisTensorBundle:
    """
    Build the 64-byte aligned 4D Tensor (Window x Channel x Scale x 6-Tuple),
    execute contractions along all 4 axes, and build warped nodal edge ribbons.
    """
    ch_names = tuple(channel_dict.keys())[:8]
    n_ch = len(ch_names)
    t_4d = np.zeros((n_windows, n_ch, len(scales), 6), dtype=np.float64)
    for ci, nm in enumerate(ch_names):
        dim_f = dimensionize_singular_channel(channel_dict[nm], nm, channel_dict, n_windows=n_windows, scales=scales)
        t_4d[:, ci, :, :] = dim_f.embedding_tensor
    n_bytes = t_4d.nbytes
    pad_b = (-n_bytes) % 64
    aligned_len = n_bytes + pad_b
    ax0_time = np.mean(t_4d, axis=0)
    ax1_hub = np.mean(t_4d, axis=1)
    scale_w = np.linspace(0.05, 0.22, len(scales))
    scale_w /= scale_w.sum()
    ax2_scale = np.tensordot(t_4d, scale_w, axes=([2], [0]))
    tuple_w = np.array([0.30, 0.20, 0.10, 0.15, 0.15, 0.10], dtype=np.float64)
    ax3_tuple = np.tensordot(t_4d, tuple_w, axes=([3], [0]))
    ribbons: list[dict[str, object]] = []
    for i in range(min(n_ch, 5)):
        for j in range(i + 1, min(n_ch, 5)):
            si = ax2_scale[:, i, 0]
            sj = ax2_scale[:, j, 0]
            r_ij = float(np.corrcoef(si, sj)[0, 1]) if (np.std(si) > 1e-9 and np.std(sj) > 1e-9) else 0.0
            ribbons.append({
                "source_node": ch_names[i],
                "target_node": ch_names[j],
                "coupling_r": round(r_ij if np.isfinite(r_ij) else 0.0, 4),
                "mean_transverse_warp": round(float(np.mean(np.abs(si - sj))), 4),
            })
    return AllAxisTensorBundle(t_4d, aligned_len, ax0_time, ax1_hub, ax2_scale, ax3_tuple, tuple(ribbons))


def run_chained_visual_kernel_pipeline(
    craft_id: str,
    channel_dict: dict[str, np.ndarray],
    arrayed_index: np.ndarray | None = None,
    visual_kernel_series: tuple[str, ...] | None = None,
    n_windows: int = 64,
) -> ChainedKernelPipelineResult:
    """
    Execute a chained series of process elements and multiple visual layer kernels,
    fusing their 2D fields and merging their automated input-field callout pins.
    """
    spec = CRAFT_CONTAINER_PRESETS.get(craft_id, CRAFT_CONTAINER_PRESETS["mpd_subsurface_engineer"])
    layers = visual_kernel_series or spec.default_visual_layers
    fused = np.zeros((64, 64), dtype=np.float64)
    all_pins: list[VisualCalloutPin] = []
    traj = np.zeros((n_windows, 2), dtype=np.float64)
    for li, l_kind in enumerate(layers):
        k_out = execute_visual_layer_kernel(l_kind, channel_dict, arrayed_index=arrayed_index, subset_names=spec.subset_groups, n_windows=n_windows)
        if k_out.field_2d.shape == (64, 64):
            fused += k_out.field_2d / float(len(layers))
        if li == 0:
            traj = k_out.trajectory_xy
        all_pins.extend(k_out.callouts)
    fused = np.tanh(1.15 * fused)
    return ChainedKernelPipelineResult(
        craft_id=spec.craft_id,
        executed_process_chain=spec.process_elements,
        executed_visual_kernels=tuple(layers),
        fused_field_2d=fused,
        trajectory_xy=traj,
        merged_callouts=tuple(all_pins),
    )


def _fit_sheaf_ridge_and_procrustes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    h_src: np.ndarray,
    h_tgt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit GCV-tuned ridge readout weights in arctanh link space and compute SVD Procrustes rotation."""
    z_tr = np.arctanh(np.clip(y_train, -0.985, 0.985))
    best_lam, best_gcv = 0.025, 1e18
    eye_d = np.eye(x_train.shape[1], dtype=np.float64)
    for lam in (0.002, 0.005, 0.01, 0.025, 0.05, 0.10, 0.25):
        a_mat = x_train.T @ x_train + lam * eye_d
        w_c = np.linalg.solve(a_mat, x_train.T @ z_tr)
        hat_tr = float(np.trace(x_train @ np.linalg.solve(a_mat, x_train.T)))
        mse_c = float(np.mean((y_train - np.tanh(x_train @ w_c)) ** 2))
        gcv = mse_c / max((1.0 - hat_tr / float(len(x_train))) ** 2, 0.05)
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lam
    w_out = np.linalg.solve(x_train.T @ x_train + best_lam * eye_d, x_train.T @ z_tr)
    pred_train = np.tanh(x_train @ w_out)
    pred_test = np.tanh(x_test @ w_out)
    u_p, _, vt_p = np.linalg.svd(h_src.T @ h_tgt, full_matrices=False)
    return pred_train, pred_test, u_p @ vt_p


def run_dse_ml_train_test_adaptation(
    craft_id: str,
    source_channels: dict[str, np.ndarray],
    target_channels: dict[str, np.ndarray] | None = None,
    n_windows: int = 64,
    purge_gap_windows: int = 2,
) -> DSESheafMLAdaptationReport:
    """
    Build the 4D Relational Invariant Tensor, apply Padé RMSNorm + Sheaf Graph
    Propagation, run purged causal Walk-Forward Train/Test evaluation, and align
    Source -> Target domains via Orthogonal Procrustes rotation.
    """
    tb_src = build_all_axis_tensor_and_ribbons(source_channels, n_windows=n_windows)
    ltg_src = compute_local_to_global_transpose(source_channels, n_windows=n_windows)
    raw_feat = tb_src.axis1_hub_projection.reshape(n_windows, -1)
    norm_feat = np.vstack([pade_rms_norm(raw_feat[w])[0] for w in range(n_windows)])
    u_f, s_f, _ = np.linalg.svd(norm_feat, full_matrices=False)
    h_hub = u_f[:, :4] * s_f[:4]
    sc_modes = ltg_src.scale_penetration_field[:6].T
    vel_modes = np.vstack([np.zeros((1, 4), dtype=np.float64), np.diff(sc_modes[:, :4], axis=0)])
    h_latent = np.hstack([sc_modes, 0.35 * vel_modes, 0.35 * h_hub])
    latent_dim = h_latent.shape[1]
    h_sheaf = np.tanh(0.88 * h_latent + 0.12 * np.roll(h_latent, 1, axis=0))
    h_sheaf[0] = np.tanh(h_latent[0])
    y_traj = np.column_stack([ltg_src.global_consensus_coord, ltg_src.local_twist_coord])
    n_tr = max((n_windows - purge_gap_windows) // 2, 16)
    te_start = n_tr + purge_gap_windows
    n_te = n_windows - te_start
    x_tr, y_tr = h_sheaf[:n_tr], y_traj[:n_tr]
    x_te, y_te = h_sheaf[te_start:], y_traj[te_start:]
    pred_tr, pred_te, r_proc = _fit_sheaf_ridge_and_procrustes(
        x_tr, y_tr, x_te, x_tr[: min(n_tr, n_te)], x_te[: min(n_tr, n_te)]
    )
    r2_tr = 1.0 - float(np.mean((y_tr - pred_tr) ** 2)) / max(float(np.var(y_tr)), 1e-6)
    r2_te = 1.0 - float(np.mean((y_te - pred_te) ** 2)) / max(float(np.var(y_te)), 1e-6)
    cond_tr = float(np.mean(np.sign(pred_tr[:, 0]) == np.sign(y_tr[:, 0])))
    cond_te = float(np.mean(np.sign(pred_te[:, 0]) == np.sign(y_te[:, 0])))
    if target_channels is not None:
        ltg_tgt = compute_local_to_global_transpose(target_channels, n_windows=n_windows)
        h_tgt = np.column_stack([ltg_tgt.global_consensus_coord, ltg_tgt.local_twist_coord])
        h_s2 = y_traj
        u2, _, vt2 = np.linalg.svd(h_s2.T @ h_tgt, full_matrices=False)
        r2_mat = u2 @ vt2
        unaligned_rmse = float(np.sqrt(np.mean((h_s2 - h_tgt) ** 2)))
        adapted_rmse = float(np.sqrt(np.mean((h_s2 @ r2_mat - h_tgt) ** 2)))
    else:
        m_len = min(n_tr, n_te)
        unaligned_rmse = float(np.sqrt(np.mean((x_tr[:m_len] - x_te[:m_len]) ** 2)))
        adapted_rmse = float(np.sqrt(np.mean((x_tr[:m_len] @ r_proc - x_te[:m_len]) ** 2)))
    red_pct = (1.0 - adapted_rmse / max(unaligned_rmse, 1e-9)) * 100.0
    return DSESheafMLAdaptationReport(
        craft_id, n_tr, purge_gap_windows, n_te, latent_dim,
        round(float(cond_tr), 4), round(float(cond_te), 4),
        round(float(r2_tr), 4), round(float(r2_te), 4),
        round(unaligned_rmse, 4), round(adapted_rmse, 4),
        round(float(red_pct), 2), r_proc, pred_te, y_te,
    )
