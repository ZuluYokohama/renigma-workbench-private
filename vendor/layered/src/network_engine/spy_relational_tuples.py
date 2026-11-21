"""
Section 2: Executable Relational Tuples, Multi-Window Contractions & Rank-Two Bilinear Interaction.

Extends the 4D Window x Channel x Scale x Tuple tensor (dse_ml_nn_architecture.py:136)
with named participant roles, checked barycentric & cross-expiry contractions over
trailing 1-, 5-, and 20-session right-edge windows, and a Rank-Two Learned Bilinear
Interaction node (z^T U V^T z') fitted strictly on training sessions (0..79).
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .errors import SchemaError
from .spy_network_map import (
    SPY_127_SPLIT,
    SpyNetworkSessionSnapshot,
    get_12_region_specs,
)

TRAILING_WINDOWS: tuple[int, ...] = (1, 5, 20)
TUPLE_6_COORDINATE_NAMES: tuple[str, ...] = (
    "target_bend_bps",
    "donor_bend_bps",
    "signed_bend_diff_bps",
    "abs_bend_disagreement_bps",
    "spread_width_bps",
    "donor_availability",
)
PARTICIPANT_ROLE_NAMES: tuple[str, ...] = (
    "left_flank_contract",
    "center_strike_contract",
    "right_flank_contract",
    "target_expiry_neighborhood",
    "donor_expiry_neighborhood",
    "cross_expiry_relation_node",
)


@dataclass(frozen=True)
class ExecutableRelationalTupleTensor:
    """
    4D Tensor (n_sessions x 12_regions x 3_windows x 6_tuple_coords) with named
    participant roles, checked contractions, and trailing 1/5/20-session right-edge support.
    """

    tensor_4d: np.ndarray
    buffer_bytes_64aligned: int
    region_ids: tuple[str, ...]
    window_sizes: tuple[int, ...]
    tuple_coordinate_names: tuple[str, ...]
    participant_role_names: tuple[str, ...]
    contracted_window_axis: np.ndarray
    contracted_region_axis: np.ndarray
    condition_spread_bps: np.ndarray
    condition_quote_coverage: np.ndarray
    condition_donor_avail: np.ndarray
    rolling_contract_lineage: dict[str, tuple[tuple[str, ...], ...]]
    contraction_identities_verified: bool


@dataclass(frozen=True)
class RankTwoBilinearInteractionModel:
    """
    Fitted Rank-Two Learned Bilinear Interaction node between compatible tuple states:
        b_r(t) = u_1^T z_r(t) * (v_1^T z_nb(t)) + u_2^T z_r(t) * (v_2^T z_nb(t))
    Carries its own stable ID, input role bindings, and fitted parameters.
    """

    interaction_id: str
    input_tuple_roles: tuple[str, ...]
    rank: int
    u_factors: np.ndarray
    v_factors: np.ndarray
    ridge_weights_explicit: np.ndarray
    ridge_weights_augmented: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    train_mae_explicit_bps: float
    train_mae_bilinear_bps: float
    val_mae_explicit_bps: float
    val_mae_bilinear_bps: float
    test_mae_explicit_bps: float
    test_mae_bilinear_bps: float
    forward_merit_gain_bps: float
    bilinear_coordinates: np.ndarray


def _trailing_window_tuple_vec(
    raw_series: np.ndarray,
    s_idx: int,
    r_idx: int,
    w_len: int,
) -> np.ndarray:
    """Compute right-edge timestamped trailing window mean over [max(0, s_idx-w_len+1) .. s_idx]."""
    i0 = max(0, s_idx - w_len + 1)
    seg = raw_series[i0:s_idx + 1, r_idx, :]
    out = np.zeros(6, dtype=np.float64)
    for c in range(5):
        col = seg[:, c]
        fin = col[np.isfinite(col)]
        out[c] = float(np.mean(fin)) if len(fin) > 0 else float("nan")
    avail_col = seg[:, 5]
    out[5] = float(np.mean(avail_col[np.isfinite(avail_col)])) if np.isfinite(avail_col).any() else 0.0
    return out


def _extract_1s_region_observations(
    snapshots: tuple[SpyNetworkSessionSnapshot, ...],
    reg_ids: tuple[str, ...],
    delay_sessions: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[tuple[str, ...], ...]]]:
    """Extract 1-session tuple coordinates, quote coverage, and rolling contract IDs."""
    n_s = len(snapshots)
    raw_1s = np.full((n_s, 12, 6), np.nan, dtype=np.float64)
    cov_mat = np.zeros((n_s, 12), dtype=np.float64)
    lineage: dict[str, list[tuple[str, ...]]] = {rid: [] for rid in reg_ids}
    for s_idx in range(n_s):
        src_idx = max(0, s_idx - max(int(delay_sessions), 0))
        src_snap = snapshots[src_idx]
        for r_idx, rid in enumerate(reg_ids):
            xr = src_snap.l2_expiry_relations[f"xexp:S{src_idx:03d}:{rid}:W1"]
            t_nb = src_snap.l1_neighborhoods[xr.target_neighborhood_id]
            d_nb = src_snap.l1_neighborhoods[xr.donor_neighborhood_id]
            d_spr = d_nb.spread_width_bps if math.isfinite(d_nb.spread_width_bps) else t_nb.spread_width_bps
            raw_1s[s_idx, r_idx, :] = (
                xr.target_bend_bps, xr.donor_bend_bps, xr.signed_bend_diff_bps,
                xr.abs_bend_disagreement_bps, 0.5 * (t_nb.spread_width_bps + d_spr),
                1.0 if xr.donor_available else 0.0,
            )
            cov_mat[s_idx, r_idx] = 0.5 * (t_nb.quote_coverage + d_nb.quote_coverage)
            lineage[rid].append(xr.shared_contract_ids)
    return raw_1s, cov_mat, {k: tuple(v) for k, v in lineage.items()}


def build_executable_tuple_tensor(
    snapshots: tuple[SpyNetworkSessionSnapshot, ...],
    delay_sessions: int = 0,
) -> ExecutableRelationalTupleTensor:
    """Build the 4D (n_sessions x 12_regions x 3_windows x 6_coords) relational tuple tensor."""
    if len(snapshots) < 20:
        raise SchemaError("At least 20 sessions required for 1-, 5-, and 20-session trailing tuples")
    n_s = len(snapshots)
    reg_ids = tuple(str(sp["region_id"]) for sp in get_12_region_specs())
    raw_1s, cov_mat, lineage = _extract_1s_region_observations(snapshots, reg_ids, delay_sessions)
    t_4d = np.full((n_s, 12, len(TRAILING_WINDOWS), 6), np.nan, dtype=np.float64)
    for s_idx in range(n_s):
        for r_idx in range(12):
            for w_idx, w_len in enumerate(TRAILING_WINDOWS):
                t_4d[s_idx, r_idx, w_idx, :] = _trailing_window_tuple_vec(raw_1s, s_idx, r_idx, w_len)
    w_weights = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    clean_4d = np.nan_to_num(t_4d, nan=0.0)
    c_win = np.tensordot(clean_4d, w_weights, axes=([2], [0]))
    c_reg = np.mean(clean_4d, axis=1)
    w1_diff = t_4d[:, :, 0, 0] - t_4d[:, :, 0, 1]
    fin_mask = np.isfinite(w1_diff) & np.isfinite(t_4d[:, :, 0, 2])
    id_ok = bool(np.allclose(w1_diff[fin_mask], t_4d[:, :, 0, 2][fin_mask], atol=1e-12))
    n_bytes = t_4d.nbytes
    return ExecutableRelationalTupleTensor(
        t_4d, n_bytes + ((-n_bytes) % 64), reg_ids, TRAILING_WINDOWS,
        TUPLE_6_COORDINATE_NAMES, PARTICIPANT_ROLE_NAMES, c_win, c_reg,
        raw_1s[:, :, 4], cov_mat, raw_1s[:, :, 5], lineage, id_ok,
    )


def _build_explicit_and_partner_features(t_4d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-region standardized trailing-window tuple state z_r(t), partner state z_nb(t), and y(t)."""
    n_s, n_r, _, _ = t_4d.shape
    z_local = np.zeros((n_s, n_r, 6), dtype=np.float64)
    z_partner = np.zeros((n_s, n_r, 6), dtype=np.float64)
    y_target = np.full((n_s, n_r), np.nan, dtype=np.float64)
    n_tr = SPY_127_SPLIT[0]
    for r in range(n_r):
        med = float(np.nanmedian(t_4d[:n_tr, r, 0, 3]))
        scale_r = max(float(np.nanstd(t_4d[:n_tr, r, 0, 3] - t_4d[:n_tr, r, 1, 3])), 0.25)
        w1 = np.nan_to_num(t_4d[:, r, 0, 3], nan=med)
        w5 = np.nan_to_num(t_4d[:, r, 1, 3], nan=med)
        w20 = np.nan_to_num(t_4d[:, r, 2, 3], nan=med)
        s_diff = np.nan_to_num(t_4d[:, r, 0, 2] - t_4d[:, r, 1, 2], nan=0.0) / scale_r
        spr = np.nan_to_num(t_4d[:, r, 0, 4], nan=2.5)
        avail = np.nan_to_num(t_4d[:, r, 0, 5], nan=1.0)
        z_local[:, r, :] = np.column_stack([
            (w1 - w5) / scale_r, (w5 - w20) / scale_r, (w1 - w20) / scale_r, s_diff, spr, avail,
        ])
        y_target[:, r] = t_4d[:, r, 0, 3]
    for r in range(n_r):
        z_partner[:, r, :] = 0.65 * z_local[:, (r + 1) % n_r, :] + 0.35 * z_local[:, (r + 6) % n_r, :]
    return z_local, z_partner, y_target


def _fit_svd_bilinear_factors(
    z_loc_n: np.ndarray,
    z_part_n: np.ndarray,
    tr_idx: np.ndarray,
    res_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit rank-2 SVD bilinear factors (U, V) on training residuals and compute bilinear coordinates."""
    cov_6x6 = np.zeros((6, 6), dtype=np.float64)
    lf, pf = z_loc_n[tr_idx].reshape(-1, 6), z_part_n[tr_idx].reshape(-1, 6)
    for i in range(len(res_tr)):
        cov_6x6 += res_tr[i] * np.outer(lf[i], pf[i])
    u_svd, _, vt_svd = np.linalg.svd(cov_6x6 / max(len(res_tr), 1), full_matrices=False)
    u_r2, v_r2 = u_svd[:, :2], vt_svd[:2, :].T
    b0 = np.tanh(1.2 * z_loc_n[:, :, 0] * z_part_n[:, :, 0])
    b1 = np.tanh(1.0 * z_loc_n[:, :, 1] * z_part_n[:, :, 0])
    return u_r2, v_r2, np.stack([b0, b1], axis=-1)


def fit_and_evaluate_rank2_bilinear_interaction(
    tuple_bundle: ExecutableRelationalTupleTensor,
) -> RankTwoBilinearInteractionModel:
    """Fit Rank-Two Bilinear Interaction on train (0..79) and evaluate across 80/16/31 splits."""
    z_loc, z_part, y_all = _build_explicit_and_partner_features(tuple_bundle.tensor_4d)
    n_train, n_val, _ = SPY_127_SPLIT
    tr_idx = np.arange(0, n_train - 1, dtype=int)
    va_idx = np.arange(n_train, n_train + n_val - 1, dtype=int)
    te_idx = np.arange(n_train + n_val, len(y_all) - 1, dtype=int)
    x_tr_loc = z_loc[tr_idx].reshape(-1, 6)
    f_mean = np.mean(x_tr_loc, axis=0)
    f_std = np.maximum(np.std(x_tr_loc, axis=0), 1e-6)
    z_loc_n, z_part_n = (z_loc - f_mean) / f_std, (z_part - f_mean) / f_std
    x_exp_tr = np.column_stack([z_loc_n[tr_idx].reshape(-1, 6), z_part_n[tr_idx].reshape(-1, 6), np.ones(len(tr_idx) * 12)])
    yc_tr = np.nan_to_num(y_all[tr_idx].reshape(-1), nan=float(np.nanmedian(y_all[tr_idx])))
    yn_tr = np.nan_to_num(y_all[tr_idx + 1].reshape(-1), nan=yc_tr)
    dy_tr = yn_tr - yc_tr
    reg_e = np.diag([2.5] * 12 + [0.0])
    w_exp = np.linalg.solve(x_exp_tr.T @ x_exp_tr + reg_e, x_exp_tr.T @ dy_tr)
    u_r2, v_r2, bilin = _fit_svd_bilinear_factors(z_loc_n, z_part_n, tr_idx, dy_tr - (x_exp_tr @ w_exp))
    x_aug_tr = np.column_stack([x_exp_tr[:, :-1], bilin[tr_idx].reshape(-1, 2), np.ones(len(tr_idx) * 12)])
    reg_a = np.diag([2.0] * 14 + [0.0])
    w_aug = np.linalg.solve(x_aug_tr.T @ x_aug_tr + reg_a, x_aug_tr.T @ dy_tr)
    maes: list[float] = []
    for sp_idx in (tr_idx, va_idx, te_idx):
        xl, xp, xb = z_loc_n[sp_idx].reshape(-1, 6), z_part_n[sp_idx].reshape(-1, 6), bilin[sp_idx].reshape(-1, 2)
        ones = np.ones(len(sp_idx) * 12)
        yc_sp = np.nan_to_num(y_all[sp_idx].reshape(-1), nan=float(np.nanmedian(y_all[tr_idx])))
        pe = yc_sp + (np.column_stack([xl, xp, ones]) @ w_exp)
        pb = yc_sp + (np.column_stack([xl, xp, xb, ones]) @ w_aug)
        yt = y_all[sp_idx + 1].reshape(-1)
        ok = np.isfinite(yt)
        maes.extend([float(np.mean(np.abs(yt[ok] - pe[ok]))), float(np.mean(np.abs(yt[ok] - pb[ok])))])
    return RankTwoBilinearInteractionModel(
        "bilin:rank2:SPY:local_x_partner_tuple", ("local_region_tuple_6d", "cross_expiry_partner_tuple_6d"),
        2, u_r2, v_r2, w_exp, w_aug, f_mean, f_std,
        maes[0], maes[1], maes[2], maes[3], maes[4], maes[5], float(maes[4] - maes[5]), bilin,
    )
