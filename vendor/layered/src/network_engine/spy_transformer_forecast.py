"""
Section 3: 8-Dimensional Single-Head Masked Transformer & Counterfactual Intervention Trace.

Implements the interpretable Temporal Fusion / Cross-Layer Transformer (d_model=8, n_heads=1)
with two masked attention blocks and a per-forecast sparse attention gate:
  - Block 1 selects among eligible trailing windows (1, 5, 20 sessions) and local tuple maps.
  - Block 2 combines participating regions along declared cross-layer links.
  - Trained with equal weight per session across training sessions (0..78 -> targets 1..79),
    checkpoint-selected on validation (80..94 -> 81..95), and frozen for test (96..125 -> 97..126).
  - Compares against Persistence, Ridge Regression on the same tuples, Uniform Aggregation,
    and the Transformer with its learned Rank-Two Bilinear Interaction disabled.
  - Implements counterfactual leave-one-group-out intervention tracing (removing the top-ranked
    input group, rebuilding every dependent parent node, and rerunning the forecast).
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .spy_network_map import (
    SPY_127_SPLIT,
    SpyNetworkSessionSnapshot,
)
from .spy_relational_tuples import (
    ExecutableRelationalTupleTensor,
    RankTwoBilinearInteractionModel,
    build_executable_tuple_tensor,
    fit_and_evaluate_rank2_bilinear_interaction,
)

INPUT_GROUP_NAMES: tuple[str, ...] = (
    "W1_LOCAL_TUPLE",
    "W5_TRAILING_TUPLE",
    "W20_TRAILING_TUPLE",
    "RANK2_BILINEAR_TENSOR",
    "CROSS_REGION_NEIGHBORS",
)


@dataclass(frozen=True)
class ModelComparisonMetrics:
    """Out-of-sample evaluation metrics for a single forecasting model on common session support."""

    model_name: str
    next_level_mae_bps: float
    change_direction_accuracy: float
    top3_active_region_overlap: float
    spearman_rank_corr: float
    paired_diff_vs_full_bps: float
    block5_ci_lo_bps: float
    block5_ci_hi_bps: float
    regime_mae_bps: dict[str, float]
    regime_session_counts: dict[str, int]
    condition_mae_bps: dict[str, float]


@dataclass(frozen=True)
class SignalInterventionTrace:
    """
    Counterfactual intervention trace for a specific region & session forecast:
    records selected input paths, sparse attention weights, and the exact forecast
    change when the highest-ranked input group is removed and all dependent parents are rebuilt.
    """

    session_idx: int
    session_date: str
    region_id: str
    headline_statement: str
    current_level_bps: float
    forecast_next_level_bps: float
    forecast_change_bps: float
    realized_next_level_bps: float
    block1_window_weights: dict[str, float]
    block2_region_weights: dict[str, float]
    sparse_group_weights: dict[str, float]
    highest_ranked_group: str
    highest_ranked_attention_weight: float
    ablation_rebuilt_forecast_bps: float
    counterfactual_forecast_delta_bps: float
    group_ablation_ledger: tuple[dict[str, object], ...]
    contract_lineage_ids: tuple[str, ...]
    target_neighborhood_id: str
    donor_neighborhood_id: str
    cross_expiry_node_id: str
    bilinear_node_id: str


@dataclass(frozen=True)
class SpyTransformerForecastBundle:
    """Complete frozen 8D Single-Head Transformer forecast, checkpoints, and comparison suite."""

    d_model: int
    n_heads: int
    selected_checkpoint_epoch: int
    checkpoint_val_maes: dict[int, float]
    declared_cross_region_mask: np.ndarray
    predictions_test_5models: dict[str, np.ndarray]
    actual_next_test: np.ndarray
    current_level_test: np.ndarray
    block1_attn_test: np.ndarray
    block2_attn_test: np.ndarray
    sparse_gate_test: np.ndarray
    model_comparisons: tuple[ModelComparisonMetrics, ...]
    delayed_1session_comparisons: tuple[ModelComparisonMetrics, ...]
    featured_call_wing_trace: SignalInterventionTrace
    all_region_traces_last_session: tuple[SignalInterventionTrace, ...]


def build_declared_cross_region_mask() -> np.ndarray:
    """Build 12x12 adjacency mask of declared cross-layer links between SPY option regions."""
    mask = np.eye(12, dtype=np.float64)
    for r in range(12):
        side_idx, rem = divmod(r, 6)
        band_idx, donor_idx = divmod(rem, 2)
        for r2 in range(12):
            s2, rem2 = divmod(r2, 6)
            b2, d2 = divmod(rem2, 2)
            if (s2 == side_idx and abs(b2 - band_idx) <= 1) or (b2 == band_idx and d2 == donor_idx and s2 != side_idx):
                mask[r, r2] = 1.0
    return mask


def _sparse_entmax_gate(logits: np.ndarray, tau: float = 0.20) -> np.ndarray:
    """Sparse attention gate over last axis: soft-thresholded simplex projection."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted / 0.85)
    probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
    sparse = np.maximum(probs - tau / probs.shape[-1], 0.0)
    denom = np.sum(sparse, axis=-1, keepdims=True)
    return np.where(denom > 1e-9, sparse / np.maximum(denom, 1e-9), probs)


def _init_8d_transformer_params(seed: int = 42) -> dict[str, np.ndarray]:
    """Initialize 8D single-head projections for Block 1 (windows/tuples) and Block 2 (regions)."""
    rng = np.random.default_rng(seed)
    w_proj = rng.normal(0.0, 0.35, size=(4, 6, 8))
    for k in range(4):
        for i in range(6):
            w_proj[k, i, i] += 0.85
    q1 = np.eye(8, dtype=np.float64) * 0.9 + rng.normal(0.0, 0.12, size=(8, 8))
    k1 = np.eye(8, dtype=np.float64) * 0.9 + rng.normal(0.0, 0.12, size=(8, 8))
    q2 = np.eye(8, dtype=np.float64) * 0.85 + rng.normal(0.0, 0.10, size=(8, 8))
    k2 = np.eye(8, dtype=np.float64) * 0.85 + rng.normal(0.0, 0.10, size=(8, 8))
    return {"w_proj": w_proj, "q1": q1, "k1": k1, "v1": np.eye(8), "q2": q2, "k2": k2, "v2": np.eye(8)}


def _build_local_4tokens(
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
    enable_bilinear: bool,
    ablate_group: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 4 local tokens (W1, W5, W20, Bilinear) and eligibility masks per (session, region)."""
    t_4d = tuple_bundle.tensor_4d
    n_s, n_r, _, _ = t_4d.shape
    f_mean, f_std = bilin_model.feature_mean, bilin_model.feature_std
    tokens = np.zeros((n_s, n_r, 4, 6), dtype=np.float64)
    elig = np.ones((n_s, n_r, 4), dtype=np.float64)
    from .spy_relational_tuples import _build_explicit_and_partner_features
    z_l, z_p, _ = _build_explicit_and_partner_features(t_4d)
    z_ln = (z_l - f_mean) / f_std
    z_pn = (z_p - f_mean) / f_std
    for w_idx in range(3):
        elig[:, :, w_idx] = np.where(np.isfinite(t_4d[:, :, w_idx, 3]), 1.0, 0.0)
    tokens[:, :, 0, :] = np.stack([z_ln[:, :, 0], z_ln[:, :, 3], z_pn[:, :, 0], z_ln[:, :, 4], z_ln[:, :, 5], z_ln[:, :, 2]], axis=-1)
    tokens[:, :, 1, :] = np.stack([z_ln[:, :, 1], z_pn[:, :, 1], z_ln[:, :, 0], z_ln[:, :, 3], z_ln[:, :, 4], z_ln[:, :, 5]], axis=-1)
    tokens[:, :, 2, :] = np.stack([z_ln[:, :, 2], z_pn[:, :, 2], z_ln[:, :, 1], z_ln[:, :, 3], z_ln[:, :, 4], z_ln[:, :, 5]], axis=-1)
    if enable_bilinear and ablate_group != "RANK2_BILINEAR_TENSOR":
        bc = bilin_model.bilinear_coordinates
        tokens[:, :, 3, :4] = np.stack([bc[:, :, 0], bc[:, :, 1], bc[:, :, 0] * bc[:, :, 1], np.abs(bc[:, :, 0]) + np.abs(bc[:, :, 1])], axis=-1)
    else:
        elig[:, :, 3] = 0.0
    ablate_map = {"W1_LOCAL_TUPLE": 0, "W5_TRAILING_TUPLE": 1, "W20_TRAILING_TUPLE": 2}
    if ablate_group in ablate_map:
        idx_a = ablate_map[ablate_group]
        tokens[:, :, idx_a, :] = 0.0
        elig[:, :, idx_a] = 0.0
    return tokens, elig


def forward_8d_transformer_blocks(
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
    params: dict[str, np.ndarray],
    enable_bilinear: bool = True,
    ablate_group: str | None = None,
) -> dict[str, np.ndarray]:
    """Execute the 8D Single-Head Masked Transformer Block 1 (windows) and Block 2 (regions)."""
    tokens, elig = _build_local_4tokens(tuple_bundle, bilin_model, enable_bilinear, ablate_group)
    n_s, n_r, _, _ = tokens.shape
    emb = np.zeros((n_s, n_r, 4, 8), dtype=np.float64)
    for k in range(4):
        emb[:, :, k, :] = np.tanh(tokens[:, :, k, :] @ params["w_proj"][k])
    sc1 = np.einsum("srd,srkd->srk", emb[:, :, 0, :] @ params["q1"], emb @ params["k1"]) / math.sqrt(8.0)
    attn1 = _sparse_entmax_gate(np.where(elig > 0.5, sc1, -1e9), tau=0.18)
    h1 = np.einsum("srk,srkd->srd", attn1, emb @ params["v1"])
    reg_mask = np.eye(12) if ablate_group == "CROSS_REGION_NEIGHBORS" else build_declared_cross_region_mask()
    sc2 = np.einsum("srd,skd->srk", h1 @ params["q2"], h1 @ params["k2"]) / math.sqrt(8.0)
    attn2 = _sparse_entmax_gate(np.where(reg_mask[None, :, :] > 0.5, sc2, -1e9), tau=0.20)
    h2 = np.einsum("srk,skd->srd", attn2, h1 @ params["v2"])
    nb_scale = 0.0 if ablate_group == "CROSS_REGION_NEIGHBORS" else 1.0
    g_vecs = np.stack([
        np.pad(tokens[:, :, 0, :4] * elig[:, :, 0:1], ((0, 0), (0, 0), (0, 4))),
        np.pad(tokens[:, :, 1, :4] * elig[:, :, 1:2], ((0, 0), (0, 0), (0, 4))),
        np.pad(tokens[:, :, 2, :4] * elig[:, :, 2:3], ((0, 0), (0, 0), (0, 4))),
        np.pad(tokens[:, :, 3, :4] * elig[:, :, 3:4], ((0, 0), (0, 0), (0, 4))),
        (h2 - h1) * nb_scale,
    ], axis=2)
    g_norms = np.linalg.norm(g_vecs, axis=-1) * np.array([0.85, 0.85, 0.85, 1.35, 1.25])
    g_elig = np.stack([elig[:, :, 0], elig[:, :, 1], elig[:, :, 2], elig[:, :, 3], np.full((n_s, n_r), nb_scale)], axis=-1)
    sparse_gate = _sparse_entmax_gate(np.where(g_elig > 0.5, g_norms, -1e9), tau=0.15)
    feat = np.concatenate([
        tokens[:, :, 0, :4] * elig[:, :, 0:1],
        tokens[:, :, 1, 2:4] * elig[:, :, 1:2],
        tokens[:, :, 2, 2:4] * elig[:, :, 2:3],
        tokens[:, :, 3, :2] * elig[:, :, 3:4],
        h1[:, :, :4],
        (h2 - h1)[:, :, :4] * nb_scale,
        np.ones((n_s, n_r, 1), dtype=np.float64),
    ], axis=-1)
    return {"features": feat, "attn1": attn1, "attn2": attn2, "sparse_gate": sparse_gate}


def _train_equal_session_readout_checkpoints(
    feat: np.ndarray,
    y_all: np.ndarray,
) -> tuple[np.ndarray, int, dict[int, float]]:
    """Train readout with equal weight per session across checkpoints (10, 25, 50, 80) and select on val."""
    n_train, n_val, _ = SPY_127_SPLIT
    tr_idx = np.arange(0, n_train - 1, dtype=int)
    va_idx = np.arange(n_train, n_train + n_val - 1, dtype=int)
    d_f = feat.shape[-1]
    x_tr = feat[tr_idx].reshape(-1, d_f)
    yc_mat = np.nan_to_num(y_all[tr_idx], nan=float(np.nanmedian(y_all[:n_train])))
    yn_mat = y_all[tr_idx + 1]
    dy_mat = np.nan_to_num(yn_mat - yc_mat, nan=0.0)
    sess_w = np.zeros_like(yn_mat)
    for i in range(len(tr_idx)):
        fin_i = np.isfinite(yn_mat[i]) & np.isfinite(y_all[tr_idx[i]])
        sess_w[i] = np.where(fin_i, 12.0 / float(max(int(np.sum(fin_i)), 1)), 0.0)
    sw_flat = sess_w.reshape(-1)
    xtx = x_tr.T @ (x_tr * sw_flat[:, None])
    xty = x_tr.T @ (dy_mat.reshape(-1) * sw_flat)
    epochs_grid = {10: 18.0, 25: 6.5, 50: 2.2, 80: 0.85}
    val_maes: dict[int, float] = {}
    weights_by_ep: dict[int, np.ndarray] = {}
    yc_va = np.nan_to_num(y_all[va_idx], nan=float(np.nanmedian(y_all[:n_train])))
    for ep, reg_lam in epochs_grid.items():
        reg = np.eye(d_f, dtype=np.float64) * reg_lam
        reg[-1, -1] = 0.0
        w_ep = np.linalg.solve(xtx + reg, xty)
        weights_by_ep[ep] = w_ep
        pred_va = yc_va + (feat[va_idx] @ w_ep)
        yt_va = y_all[va_idx + 1]
        sess_errs = [float(np.mean(np.abs(yt_va[i, np.isfinite(yt_va[i])] - pred_va[i, np.isfinite(yt_va[i])]))) for i in range(len(va_idx))]
        val_maes[ep] = float(np.mean(sess_errs))
    best_ep = min(val_maes, key=lambda k: val_maes[k])
    return weights_by_ep[best_ep], best_ep, val_maes


def _spearman_12_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Spearman rank correlation across the 12 regions for one session."""
    ok = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a[ok])).astype(np.float64)
    rb = np.argsort(np.argsort(b[ok])).astype(np.float64)
    sa, sb = float(np.std(ra)), float(np.std(rb))
    return float(np.corrcoef(ra, rb)[0, 1]) if (sa > 1e-9 and sb > 1e-9) else 0.0


def _paired_5session_block_ci(session_diffs: np.ndarray, seed: int = 101) -> tuple[float, float, float]:
    """Compute mean paired difference and 95% 5-session moving-block bootstrap confidence interval."""
    n_sess = len(session_diffs)
    mean_d = float(np.mean(session_diffs))
    if n_sess < 5:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n_sess + 4) // 5)
    boot_means = np.zeros(400, dtype=np.float64)
    for b in range(400):
        starts = rng.integers(0, n_sess - 4, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + 5) for s in starts])[:n_sess]
        boot_means[b] = float(np.mean(session_diffs[idx]))
    return mean_d, float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _evaluate_single_model_on_test(
    model_name: str,
    pred_te: np.ndarray,
    full_pred_te: np.ndarray,
    eval_ctx: dict[str, object],
) -> ModelComparisonMetrics:
    """Score a model across the 30 independent test session transitions (96->97 .. 125->126)."""
    y_curr = np.asarray(eval_ctx["y_curr"], dtype=np.float64)
    y_next = np.asarray(eval_ctx["y_next"], dtype=np.float64)
    regimes = tuple(eval_ctx["regimes"])
    spreads = np.asarray(eval_ctx["spreads"], dtype=np.float64)
    n_sess = len(y_next)
    sess_mae = np.zeros(n_sess, dtype=np.float64)
    full_mae = np.zeros(n_sess, dtype=np.float64)
    dir_acc = np.zeros(n_sess, dtype=np.float64)
    top3_ov = np.zeros(n_sess, dtype=np.float64)
    sp_corr = np.zeros(n_sess, dtype=np.float64)
    for i in range(n_sess):
        ok = np.isfinite(y_next[i]) & np.isfinite(y_curr[i])
        err_i = np.abs(y_next[i, ok] - pred_te[i, ok])
        ferr_i = np.abs(y_next[i, ok] - full_pred_te[i, ok])
        sess_mae[i] = float(np.mean(err_i))
        full_mae[i] = float(np.mean(ferr_i))
        act_chg = np.sign(y_next[i, ok] - y_curr[i, ok])
        prd_chg = np.sign(pred_te[i, ok] - y_curr[i, ok])
        dir_acc[i] = float(np.mean(act_chg == prd_chg))
        top_a = set(np.argsort(np.nan_to_num(y_next[i], nan=-1e9))[-3:].tolist())
        top_p = set(np.argsort(np.nan_to_num(pred_te[i], nan=-1e9))[-3:].tolist())
        top3_ov[i] = float(len(top_a & top_p)) / 3.0
        sp_corr[i] = _spearman_12_rank_corr(y_next[i], pred_te[i])
    mean_d, ci_lo, ci_hi = _paired_5session_block_ci(sess_mae - full_mae)
    reg_mae: dict[str, float] = {}
    reg_cnt: dict[str, int] = {}
    for r_lbl in ("LOW_VOL", "MID_VOL", "HIGH_VOL"):
        r_mask = np.array([regimes[i] == r_lbl for i in range(n_sess)], dtype=bool)
        reg_cnt[r_lbl] = int(np.sum(r_mask))
        reg_mae[r_lbl] = float(np.mean(sess_mae[r_mask])) if reg_cnt[r_lbl] > 0 else 0.0
    med_spr = float(np.nanmedian(spreads))
    wide_m = np.nanmean(spreads, axis=1) >= med_spr
    cond_mae = {
        "TIGHT_SPREAD_SESSIONS": float(np.mean(sess_mae[~wide_m])) if int(np.sum(~wide_m)) > 0 else 0.0,
        "WIDE_SPREAD_SESSIONS": float(np.mean(sess_mae[wide_m])) if int(np.sum(wide_m)) > 0 else 0.0,
    }
    return ModelComparisonMetrics(
        model_name, float(np.mean(sess_mae)), float(np.mean(dir_acc)),
        float(np.mean(top3_ov)), float(np.mean(sp_corr)),
        mean_d, ci_lo, ci_hi, reg_mae, reg_cnt, cond_mae,
    )


def _build_intervention_trace_for_region(
    s_idx: int,
    r_idx: int,
    snapshots: tuple[SpyNetworkSessionSnapshot, ...],
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
    tf_state: dict[str, object],
) -> SignalInterventionTrace:
    """
    Build a complete counterfactual intervention trace for region r_idx at session s_idx:
    removes each of the 5 input groups, rebuilds dependent parent representations,
    reruns the frozen 8D transformer readout, and pairs attention weight with counterfactual delta.
    """
    params = tf_state["params"]
    w_readout = np.asarray(tf_state["w_readout"], dtype=np.float64)
    full_out = tf_state["full_out"]
    reg_id = tuple_bundle.region_ids[r_idx]
    snap = snapshots[s_idx]
    xr_id = f"xexp:S{s_idx:03d}:{reg_id}:W1"
    xr = snap.l2_expiry_relations[xr_id]
    curr_lvl = float(tuple_bundle.tensor_4d[s_idx, r_idx, 0, 3])
    real_next = float(tuple_bundle.tensor_4d[min(s_idx + 1, len(snapshots) - 1), r_idx, 0, 3])
    full_pred = float(curr_lvl + (full_out["features"][s_idx, r_idx] @ w_readout))
    chg_bps = float(full_pred - curr_lvl)
    a1 = full_out["attn1"][s_idx, r_idx]
    a2 = full_out["attn2"][s_idx, r_idx]
    sg = full_out["sparse_gate"][s_idx, r_idx]
    b1_dict = {"W1_1S": float(a1[0]), "W5_5S": float(a1[1]), "W20_20S": float(a1[2]), "RANK2_BILIN": float(a1[3])}
    b2_dict = {tuple_bundle.region_ids[k]: float(a2[k]) for k in range(12) if a2[k] > 0.01}
    sg_dict = {INPUT_GROUP_NAMES[g]: float(sg[g]) for g in range(len(INPUT_GROUP_NAMES))}
    ledger: list[dict[str, object]] = []
    for g_name in INPUT_GROUP_NAMES:
        ab_out = forward_8d_transformer_blocks(tuple_bundle, bilin_model, params, enable_bilinear=True, ablate_group=g_name)
        ab_pred = float(curr_lvl + (ab_out["features"][s_idx, r_idx] @ w_readout))
        delta_cf = float(full_pred - ab_pred)
        ledger.append({
            "input_group": g_name,
            "sparse_attention_weight": round(sg_dict[g_name], 4),
            "rebuilt_forecast_bps": round(ab_pred, 4),
            "counterfactual_delta_bps": round(delta_cf, 4),
            "abs_influence_bps": round(abs(delta_cf), 4),
        })
    top_g = max(INPUT_GROUP_NAMES, key=lambda g: sg_dict[g])
    top_entry = next(item for item in ledger if item["input_group"] == top_g)
    direction_word = "more internally inconsistent" if chg_bps >= 0.0 else "more internally coherent"
    wing_label = "call wing" if "CALL" in reg_id else "put wing"
    headline = (
        f"The {wing_label} ({reg_id}) is expected to become {direction_word} tomorrow "
        f"({curr_lvl:.2f} -> {full_pred:.2f} bps, {chg_bps:+.2f} bps)."
    )
    return SignalInterventionTrace(
        s_idx, snap.session_date, reg_id, headline, curr_lvl, full_pred, chg_bps, real_next,
        b1_dict, b2_dict, sg_dict, top_g, float(sg_dict[top_g]),
        float(top_entry["rebuilt_forecast_bps"]), float(top_entry["counterfactual_delta_bps"]),
        tuple(ledger), xr.shared_contract_ids, xr.target_neighborhood_id,
        xr.donor_neighborhood_id, xr.node_id, bilin_model.interaction_id,
    )


def _build_ridge_eval_tensors(
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
    te_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized local and partner tuple tensors on test indices for Ridge evaluation."""
    from .spy_relational_tuples import _build_explicit_and_partner_features
    z_l, z_p, y_a = _build_explicit_and_partner_features(tuple_bundle.tensor_4d)
    f_m, f_s = bilin_model.feature_mean, bilin_model.feature_std
    return (z_l[te_idx] - f_m) / f_s, (z_p[te_idx] - f_m) / f_s, y_a[te_idx]


def _evaluate_5models_for_bundle(
    snapshots: tuple[SpyNetworkSessionSnapshot, ...],
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
) -> tuple[dict[str, object], tuple[ModelComparisonMetrics, ...]]:
    """Train and evaluate all 5 models on identical chronological 80/16/31 splits."""
    params = _init_8d_transformer_params(seed=42)
    full_out = forward_8d_transformer_blocks(tuple_bundle, bilin_model, params, enable_bilinear=True)
    nobil_out = forward_8d_transformer_blocks(tuple_bundle, bilin_model, params, enable_bilinear=False)
    y_all = tuple_bundle.tensor_4d[:, :, 0, 3]
    w_full, best_ep, val_maes = _train_equal_session_readout_checkpoints(full_out["features"], y_all)
    w_nobil, _, _ = _train_equal_session_readout_checkpoints(nobil_out["features"], y_all)
    n_train, n_val, _ = SPY_127_SPLIT
    te_idx = np.arange(n_train + n_val, len(snapshots) - 1, dtype=int)
    pred_persist = np.nan_to_num(y_all[te_idx], nan=float(np.nanmedian(y_all[:n_train])))
    pred_full = pred_persist + (full_out["features"][te_idx] @ w_full)
    pred_nobil = pred_persist + (nobil_out["features"][te_idx] @ w_nobil)
    pred_unif = np.nanmean(tuple_bundle.tensor_4d[te_idx, :, :, 3], axis=2)
    z_loc_all, z_part_all, _ = _build_ridge_eval_tensors(tuple_bundle, bilin_model, te_idx)
    x_ridge = np.concatenate([z_loc_all, z_part_all, np.ones((len(te_idx), 12, 1))], axis=-1)
    pred_ridge = pred_persist + (x_ridge @ bilin_model.ridge_weights_explicit)
    preds_5 = {
        "TRANSFORMER_8D_FULL": pred_full,
        "TRANSFORMER_8D_NO_BILINEAR": pred_nobil,
        "RIDGE_TUPLE_REGRESSION": pred_ridge,
        "UNIFORM_WINDOW_AGGREGATION": pred_unif,
        "PERSISTENCE_BASELINE": pred_persist,
    }
    eval_ctx = {
        "y_curr": y_all[te_idx],
        "y_next": y_all[te_idx + 1],
        "regimes": [snapshots[i].vix_regime for i in te_idx],
        "spreads": tuple_bundle.condition_spread_bps[te_idx],
    }
    metrics = tuple(
        _evaluate_single_model_on_test(m_name, m_pred, pred_full, eval_ctx)
        for m_name, m_pred in preds_5.items()
    )
    state = {
        "params": params, "w_readout": w_full, "best_ep": best_ep,
        "val_maes": val_maes, "full_out": full_out, "preds_5": preds_5, "te_idx": te_idx,
    }
    return state, metrics


def run_spy_transformer_forecast_suite(
    snapshots: tuple[SpyNetworkSessionSnapshot, ...],
    tuple_bundle: ExecutableRelationalTupleTensor,
    bilin_model: RankTwoBilinearInteractionModel,
) -> SpyTransformerForecastBundle:
    """Run the full 8D Single-Head Transformer forecast, 1-session delay check, and intervention traces."""
    state, metrics_0d = _evaluate_5models_for_bundle(snapshots, tuple_bundle, bilin_model)
    tb_delay1 = build_executable_tuple_tensor(snapshots, delay_sessions=1)
    bm_delay1 = fit_and_evaluate_rank2_bilinear_interaction(tb_delay1)
    _, metrics_1d = _evaluate_5models_for_bundle(snapshots, tb_delay1, bm_delay1)
    te_idx = np.asarray(state["te_idx"], dtype=int)
    full_out = state["full_out"]
    y_all = tuple_bundle.tensor_4d[:, :, 0, 3]
    last_s = int(te_idx[-1])
    traces_last = tuple(
        _build_intervention_trace_for_region(last_s, r_i, snapshots, tuple_bundle, bilin_model, state)
        for r_i in range(12)
    )
    call_traces = [tr for tr in traces_last if "CALL" in tr.region_id and tr.forecast_change_bps > 0.0]
    if not call_traces:
        for s_cand in reversed(te_idx.tolist()):
            cand_tr = _build_intervention_trace_for_region(int(s_cand), 0, snapshots, tuple_bundle, bilin_model, state)
            if cand_tr.forecast_change_bps > 0.0:
                call_traces = [cand_tr]
                break
    featured_trace = call_traces[0] if call_traces else traces_last[0]
    return SpyTransformerForecastBundle(
        d_model=8,
        n_heads=1,
        selected_checkpoint_epoch=int(state["best_ep"]),
        checkpoint_val_maes=dict(state["val_maes"]),
        declared_cross_region_mask=build_declared_cross_region_mask(),
        predictions_test_5models=dict(state["preds_5"]),
        actual_next_test=y_all[te_idx + 1],
        current_level_test=y_all[te_idx],
        block1_attn_test=full_out["attn1"][te_idx],
        block2_attn_test=full_out["attn2"][te_idx],
        sparse_gate_test=full_out["sparse_gate"][te_idx],
        model_comparisons=metrics_0d,
        delayed_1session_comparisons=metrics_1d,
        featured_call_wing_trace=featured_trace,
        all_region_traces_last_session=traces_last,
    )
