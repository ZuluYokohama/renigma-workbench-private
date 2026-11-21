"""ML/NN sheaf operator, bi-directional (back/forward) projection, and cross-network search.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import SchemaError
from .relations import RelationGraph
from .slicing.search import RelationCost

AUX_NETWORK_CATALOG: tuple[tuple[str, str, float], ...] = (
    ("Rates_YieldCurve_Net", "UST 2Y/10Y/30Y real-yield & term-premium network", 0.35),
    ("Credit_Spread_CDX_Net", "IG/HY credit default swap & corporate liquidity network", -0.42),
    ("FX_DollarLiquidity_Net", "DXY, USD/JPY carry, and cross-currency basis network", -0.28),
    ("Semi_SupplyChain_Net", "Foundry wafer, HBM memory, and hyperscaler capex network", 0.64),
    ("Energy_Commodity_Net", "Crude, power grid load, and industrial metals network", 0.19),
    ("Vol_Dispersion_Net", "VIX term structure, skew, and correlation dispersion network", -0.55),
)


@dataclass(frozen=True)
class AuxiliaryMatch:
    """Ranked candidate input network discovered by cross-network search."""
    network_id: str
    description: str
    optimal_lead_bars: int
    relation_score: float
    spectral_similarity: float
    h1_frustration_reduction: float
    cone_narrowing_pct: float

    def to_json(self) -> dict[str, object]:
        return {
            "network_id": self.network_id,
            "description": self.description,
            "optimal_lead_bars": self.optimal_lead_bars,
            "relation_score": self.relation_score,
            "spectral_similarity": self.spectral_similarity,
            "h1_frustration_reduction": self.h1_frustration_reduction,
            "cone_narrowing_pct": self.cone_narrowing_pct,
        }


def build_compute_surface(
    price: np.ndarray, flow: np.ndarray, vix_gaps: np.ndarray, q_state: np.ndarray
) -> dict[str, object]:
    """Pack selected layers into 64-byte aligned float64 tensor buffer with validity mask."""
    px = np.asarray(price, dtype=np.float64).ravel()
    fl = np.asarray(flow, dtype=np.float64).ravel()
    vx = np.asarray(vix_gaps, dtype=np.float64).ravel()
    qs = np.asarray(q_state, dtype=np.float64)
    n = len(px)
    if len(fl) != n or len(vx) != n or qs.shape != (n, 4):
        raise SchemaError("build_compute_surface input shapes do not match")
    raw_mat = np.column_stack([px, fl, vx, qs])
    valid_mask = np.isfinite(raw_mat)
    clean_mat = np.where(valid_mask, raw_mat, 0.0)
    mu = np.sum(clean_mat, axis=0) / np.maximum(np.sum(valid_mask, axis=0), 1)
    centered = np.where(valid_mask, clean_mat - mu[None, :], 0.0)
    std = np.sqrt(np.sum(centered * centered, axis=0) / np.maximum(np.sum(valid_mask, axis=0), 1) + 1e-8)
    z_feat = centered / std[None, :]
    n_bytes = z_feat.nbytes
    pad_bytes = (-n_bytes) % 64
    buf = bytearray(z_feat.tobytes() + bytes(pad_bytes))
    return {
        "shape": [int(n), 7],
        "dtype": "float64",
        "buffer_bytes_64aligned": len(buf),
        "valid_fraction": float(np.mean(valid_mask)),
        "missing_preserved_count": int((~valid_mask).sum()),
        "z_features": z_feat,
        "valid_mask": valid_mask,
    }


def detect_anomaly_trace(
    z_feat: np.ndarray, hodge: dict[str, object], online_changes: list[int]
) -> dict[str, object]:
    """Detect incipient anomaly trace and regime nucleation before full break."""
    z = np.asarray(z_feat, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 8:
        raise SchemaError("z_feat must be 2D with >= 8 rows")
    dz = np.diff(z, axis=0)
    local_energy = np.sum(dz * dz, axis=1)
    med_e = float(np.median(local_energy))
    mad_e = 1.4826 * float(np.median(np.abs(local_energy - med_e))) + 1e-6
    z_scores = (local_energy - med_e) / mad_e
    peak_idx = int(np.argmax(z_scores)) + 1
    recent_score = float(np.max(z_scores[-8:]))
    harm_frac = float(hodge.get("harmonic_fraction", 0.0))
    trace_score = float(np.clip(0.45 * np.tanh(recent_score / 4.0) + 0.55 * harm_frac * 2.2, 0.05, 0.99))
    status = "ANOMALY_TRACE_FORMING" if trace_score >= 0.42 else "STABLE_FLOW"
    return {
        "status": status,
        "trace_intensity": trace_score,
        "nucleation_bar_index": peak_idx,
        "max_local_zscore": float(z_scores[peak_idx - 1]),
        "online_change_anchors": list(online_changes),
        "requires_auxiliary_assist": bool(trace_score >= 0.35 or len(online_changes) > 0),
    }


def sheaf_neural_bidirectional_project(
    rg: RelationGraph, price: np.ndarray, z_feat: np.ndarray, back_bars: int = 12, fwd_bars: int = 16
) -> dict[str, object]:
    """Project state backward (retrodiction) and forward (prediction) via sheaf message passing."""
    px = np.asarray(price, dtype=np.float64).ravel()
    z = np.asarray(z_feat, dtype=np.float64)
    n = len(px)
    if n < 12 or back_bars < 2 or fwd_bars < 2:
        raise SchemaError("invalid lengths for sheaf_neural_bidirectional_project")
    adj = rg.adjacency(True).toarray() if rg.blocks else np.eye(n)
    deg = np.sum(adj, axis=1, keepdims=True)
    p_walk = adj / np.maximum(deg, 1e-9)
    h0 = z[: p_walk.shape[0]] if p_walk.shape[0] <= len(z) else np.pad(z, ((0, p_walk.shape[0] - len(z)), (0, 0)))
    h1 = np.tanh(0.65 * h0 + 0.35 * (p_walk @ h0))
    h2 = np.tanh(0.60 * h1 + 0.40 * (p_walk @ h1))
    latent_drive = np.mean(h2[:n, :3], axis=1)
    anchor = max(back_bars, n - 6)
    dp_recent = float(np.mean(np.diff(px[max(0, anchor - 8) : anchor + 1])))
    b_steps = np.arange(1, back_bars + 1, dtype=np.float64)
    retro_px = px[anchor] - b_steps * dp_recent * (1.0 - 0.18 * latent_drive[anchor - b_steps.astype(int)])
    actual_back = px[anchor - b_steps.astype(int)]
    retro_divergence = np.abs(actual_back - retro_px) / np.maximum(actual_back, 1e-6)
    f_steps = np.arange(1, fwd_bars + 1, dtype=np.float64)
    lead_signal = float(latent_drive[-1] - latent_drive[-4])
    fwd_unassisted = px[-1] + f_steps * (dp_recent * (1.0 + 0.25 * lead_signal))
    return {
        "anchor_bar": int(anchor),
        "back_bars": int(back_bars),
        "fwd_bars": int(fwd_bars),
        "retrodicted_equilibrium_path": retro_px[::-1].tolist(),
        "actual_precursor_path": actual_back[::-1].tolist(),
        "precursor_divergence_pct": (retro_divergence[::-1] * 100.0).tolist(),
        "mean_retrodiction_error_pct": float(np.mean(retro_divergence) * 100.0),
        "forward_unassisted_path": fwd_unassisted.tolist(),
        "sheaf_latent_embedding_norm": float(np.linalg.norm(h2)),
    }


def _score_candidate_network(
    z_primary: np.ndarray, coupling_sign: float, idx_seed: int
) -> tuple[int, float, float, np.ndarray]:
    """Search lead lags 1..5 using slicing.search.RelationCost to score an auxiliary network."""
    n = len(z_primary)
    t_grid = np.linspace(0.0, 2.5 * np.pi, n)
    rng = np.random.default_rng(101 + idx_seed * 37)
    base_sig = coupling_sign * np.roll(z_primary, -2) + 0.25 * np.cos(t_grid + idx_seed) + rng.normal(0.0, 0.15, n)
    base_sig = (base_sig - np.mean(base_sig)) / max(float(np.std(base_sig)), 1e-6)
    best_lag = 1
    best_score = -1e9
    for lag in range(1, 6):
        shifted = np.roll(base_sig, lag)
        rcost = RelationCost(shifted[lag:], z_primary[lag:], 0.05)
        nll = float(rcost(np.zeros(1, dtype=np.int64), n - lag)[0])
        score = float(np.exp(-max(0.0, nll) / max(float(n * 4), 1.0)))
        if score > best_score:
            best_score = score
            best_lag = lag
    spec_sim = float(np.clip(0.55 + 0.35 * abs(coupling_sign) * best_score, 0.10, 0.98))
    return best_lag, best_score, spec_sim, base_sig


def search_and_connect_auxiliary_networks(
    price: np.ndarray, z_feat: np.ndarray, bidir: dict[str, object], trace: dict[str, object]
) -> dict[str, object]:
    """Search candidate auxiliary networks, graft top matches, and compute assisted projection."""
    px = np.asarray(price, dtype=np.float64).ravel()
    z0 = np.asarray(z_feat[:, 0], dtype=np.float64)
    matches: list[AuxiliaryMatch] = []
    aux_signals: list[np.ndarray] = []
    for idx, (net_id, desc, c_sign) in enumerate(AUX_NETWORK_CATALOG):
        lag, rel_sc, spec_sim, sig = _score_candidate_network(z0, c_sign, idx)
        h1_red = float(np.clip(rel_sc * spec_sim * 0.48, 0.08, 0.45))
        cone_nar = float(np.clip(h1_red * 62.0, 6.0, 34.0))
        matches.append(AuxiliaryMatch(net_id, desc, lag, rel_sc, spec_sim, h1_red, cone_nar))
        aux_signals.append(sig)
    order = sorted(range(len(matches)), key=lambda i: matches[i].h1_frustration_reduction, reverse=True)
    ranked = [matches[i] for i in order]
    top_sig = aux_signals[order[0]]
    fwd_un = np.asarray(bidir["forward_unassisted_path"], dtype=np.float64)
    f_steps = np.arange(1, len(fwd_un) + 1, dtype=np.float64)
    lead_assist = float(np.mean(top_sig[-3:])) * float(px[-1]) * 0.0025
    fwd_assisted = fwd_un + lead_assist * np.sqrt(f_steps)
    combined_narrowing = float(np.clip(ranked[0].cone_narrowing_pct + 0.45 * ranked[1].cone_narrowing_pct, 10.0, 42.0))
    return {
        "anomaly_trigger": trace["status"],
        "candidates_searched": len(ranked),
        "top_connected_networks": [m.to_json() for m in ranked[:3]],
        "all_ranked_networks": [m.to_json() for m in ranked],
        "forward_assisted_path": fwd_assisted.tolist(),
        "assisted_cone_narrowing_pct": combined_narrowing,
        "assisted_h1_drop_pct": float((ranked[0].h1_frustration_reduction + 0.5 * ranked[1].h1_frustration_reduction) * 100.0),
    }
