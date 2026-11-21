"""
General & Market-Side Structural Involvement Mode and Method.

Adapts Subset Network Separation, Multi-Scale Fractal Relationship Search,
4-Level Involvement Expansion (L0 -> L1 -> L2 -> L3), and Activity/Condition
Decoding to Equities, Options, and Cross-Asset Streams while enforcing strict
empirical truth brackets (separating Tier-A No-Arbitrage Identities from
Tier-B Transient Regime Locks).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .fast_kernels import fast_prefix_window_ols
from . import linegraph as LG
from .weights import observed_weights, relation_node_weights

MARKET_SUBSETS: dict[str, tuple[str, ...]] = {
    "M1_Spot_Order_Flow": ("SPOT_PX", "VWAP_ANCHOR", "SIGNED_FLOW", "MICRO_SPREAD"),
    "M2_Options_Greek_Surface": ("ATM_IV", "SKEW_25D", "TERM_SLOPE", "NET_GEX", "PC_PARITY_RES"),
    "M3_Sector_Basket_ETF": ("SECTOR_ETF", "INDEX_ETF", "BASKET_BASIS", "BREADTH_ADV"),
    "M4_Volume_Variance_Clock": ("CUM_VOL", "REALIZED_QV", "TRADE_INTENSITY", "AMIHUD_ILLIQ"),
    "M5_Macro_Rates_Tail": ("VIX_SPOT", "VIX_TERM", "RATES_2Y10Y", "CREDIT_OAS"),
}

MARKET_ACTIVITY_CODES: dict[int, str] = {
    1: "INSTITUTIONAL_TREND_ACCUMULATION",
    2: "GAMMA_PINNED_COMPRESSION",
    3: "ETF_BASKET_ARBITRAGE_SWEEP",
    4: "VOL_SURFACE_SKEW_REPRICING",
    5: "LOW_PARTICIPATION_CHOP",
    6: "LIQUIDATION_TAIL_UNWIND",
}

MARKET_CONDITION_CODES: dict[int, str] = {
    0: "COHERENT_NO_ARBITRAGE_EQUILIBRIUM",
    1: "SPOT_OPTIONS_PARITY_VOL_DISLOCATION",
    2: "SINGLE_STOCK_BASKET_DISPERSION_BREAK",
    3: "GAMMA_VANNA_CONVEXITY_SQUEEZE",
    4: "MACRO_LIQUIDITY_REGIME_FRACTURE",
}

TIER_A_STRUCTURAL_IDENTITIES: set[tuple[str, str]] = {
    ("SPOT_PX", "VWAP_ANCHOR"),
    ("SPOT_PX", "PC_PARITY_RES"),
    ("ATM_IV", "REALIZED_QV"),
    ("SECTOR_ETF", "INDEX_ETF"),
    ("SPOT_PX", "SECTOR_ETF"),
    ("VIX_SPOT", "ATM_IV"),
}


@dataclass(frozen=True)
class TruthBracketedMarketLink:
    """Single discovered market relationship with explicit Tier-A vs Tier-B truth qualification."""

    ch_a: str
    ch_b: str
    subset_a: str
    subset_b: str
    truth_tier: str                 # "TIER_A_STRUCTURAL_IDENTITY" | "TIER_B_TRANSIENT_REGIME_LOCK"
    corr_1bar: float
    best_scale_bars: int
    corr_best_scale: float
    epps_scale_gain: float
    stability_survival_ratio: float
    scale_profile: tuple[float, ...]


@dataclass(frozen=True)
class MarketInvolvementModeReport:
    """Complete Stock/Options Structural Involvement Mode & Truth-Bracketed Search Report."""

    subset_names: tuple[str, ...]
    window_idx: np.ndarray
    subset_involvement_matrix: np.ndarray       # (5, n_windows)
    cross_subset_involvement: np.ndarray        # (5, 5)
    cross_subset_mismatch: np.ndarray           # (5, 5)
    discovered_links: tuple[TruthBracketedMarketLink, ...]
    tier_a_identity_count: int
    tier_b_transient_count: int
    level_hierarchy_summary: dict[str, dict[str, float]]
    activity_state_series: np.ndarray
    activity_bar_counts: dict[str, int]
    condition_state_windows: np.ndarray
    condition_window_counts: dict[str, int]


def synthesize_institutional_market_streams(n_bars: int = 2400, seed: int = 42) -> dict[str, np.ndarray]:
    """
    Generate a realistic 21-channel multi-subset equity/options microstructure stream
    exhibiting Epps-effect 1-bar noise, multi-scale locks, and regime dislocations.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 24.0, n_bars)
    macro_f = np.cumsum(0.025 * rng.normal(size=n_bars)) + 1.2 * np.sin(0.35 * t)
    sec_f = 0.85 * macro_f + np.cumsum(0.018 * rng.normal(size=n_bars))
    spot_true = 100.0 + 4.5 * sec_f + np.cumsum(0.04 * rng.normal(size=n_bars))
    vol_true = 0.22 + 0.06 * np.abs(np.gradient(spot_true)) + 0.03 * np.maximum(-macro_f, 0.0)
    # Inject high-frequency 1-bar microstructure jitter (Epps effect) that averages out at L>=16
    hf_a = rng.normal(0.0, 0.45, size=n_bars)
    hf_b = rng.normal(0.0, 0.45, size=n_bars)
    vwap = np.convolve(spot_true, np.ones(16) / 16.0, mode="same")
    s_flow = np.gradient(spot_true) * 1200.0 + rng.normal(0.0, 180.0, size=n_bars)
    pc_res = 0.02 * (spot_true - vwap) + 0.15 * hf_a
    # Inject structural parity/vol dislocation in windows around bar 900..1020 and 1750..1880
    pc_res[900:1020] += 1.65
    vol_true[1750:1880] += 0.19
    return {
        "SPOT_PX": spot_true + hf_a,
        "VWAP_ANCHOR": vwap - 0.5 * hf_a,
        "SIGNED_FLOW": s_flow,
        "MICRO_SPREAD": 0.01 + 0.008 * vol_true + np.abs(0.004 * hf_b),
        "ATM_IV": vol_true + 0.03 * hf_b,
        "SKEW_25D": 0.04 + 0.35 * vol_true - 0.01 * np.gradient(spot_true) + 0.02 * hf_a,
        "TERM_SLOPE": 0.02 - 0.25 * (vol_true - 0.22) + 0.015 * hf_b,
        "NET_GEX": 50.0 - 180.0 * (vol_true - 0.22) + 12.0 * hf_a,
        "PC_PARITY_RES": pc_res,
        "SECTOR_ETF": 50.0 + 2.2 * sec_f - 0.4 * hf_b,
        "INDEX_ETF": 400.0 + 8.0 * macro_f + 0.4 * hf_b,
        "BASKET_BASIS": (spot_true - 100.0) - 4.5 * sec_f + 0.3 * hf_a,
        "BREADTH_ADV": np.clip(0.5 + 0.18 * np.gradient(sec_f) + 0.08 * hf_b, 0.05, 0.95),
        "CUM_VOL": np.cumsum(np.abs(s_flow) + 500.0),
        "REALIZED_QV": vol_true * vol_true + 0.015 * hf_a,
        "TRADE_INTENSITY": 200.0 + 0.45 * np.abs(s_flow) + 25.0 * np.abs(hf_b),
        "AMIHUD_ILLIQ": 0.002 + 0.012 * vol_true / np.maximum(np.abs(s_flow) / 500.0 + 0.5, 0.5),
        "VIX_SPOT": 100.0 * (0.85 * vol_true + 0.04) - 0.5 * hf_a,
        "VIX_TERM": 100.0 * (0.80 * vol_true + 0.05) + 0.3 * hf_b,
        "RATES_2Y10Y": -0.25 + 0.08 * macro_f + 0.02 * hf_a,
        "CREDIT_OAS": 1.15 - 0.12 * macro_f + 0.8 * vol_true + 0.03 * hf_b,
    }


def _search_market_links(
    streams: dict[str, np.ndarray],
    scales: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
) -> list[TruthBracketedMarketLink]:
    """Search all cross-channel market pairs across dyadic bar scales and bracket Truth Tiers."""
    ch_to_sub = {c: sub for sub, chs in MARKET_SUBSETS.items() for c in chs if c in streams}
    ch_names = list(ch_to_sub.keys())
    links: list[TruthBracketedMarketLink] = []
    for i in range(len(ch_names)):
        for j in range(i + 1, len(ch_names)):
            ca, cb = ch_names[i], ch_names[j]
            xa, xb = streams[ca], streams[cb]
            prof: list[float] = []
            for L in scales:
                m = (len(xa) // L) * L
                ba = xa[:m].reshape(-1, L).mean(axis=1)
                bb = xb[:m].reshape(-1, L).mean(axis=1)
                da, db = np.diff(ba), np.diff(bb)
                r = float(np.corrcoef(da, db)[0, 1]) if (np.std(da) > 1e-9 and np.std(db) > 1e-9) else 0.0
                prof.append(round(abs(r) if np.isfinite(r) else 0.0, 4))
            r1 = prof[0]
            best_idx = int(np.argmax(prof))
            best_L = scales[best_idx]
            best_r = prof[best_idx]
            # Compute rolling window survival ratio (fraction of windows where |r| >= 0.45)
            t_grid = np.arange(len(xa), dtype=np.float64)
            ba_full = np.convolve(xa, np.ones(best_L) / best_L, mode="same")
            bb_full = np.convolve(xb, np.ones(best_L) / best_L, mode="same")
            ols = fast_prefix_window_ols(t_grid, ba_full, bb_full, width=240.0, step=60.0)
            surv = float(np.mean(np.abs(ols.corr) >= 0.45))
            is_id = (ca, cb) in TIER_A_STRUCTURAL_IDENTITIES or (cb, ca) in TIER_A_STRUCTURAL_IDENTITIES
            tier = "TIER_A_STRUCTURAL_IDENTITY" if is_id else "TIER_B_TRANSIENT_REGIME_LOCK"
            links.append(
                TruthBracketedMarketLink(
                    ch_a=ca, ch_b=cb,
                    subset_a=ch_to_sub[ca], subset_b=ch_to_sub[cb],
                    truth_tier=tier,
                    corr_1bar=r1,
                    best_scale_bars=best_L,
                    corr_best_scale=best_r,
                    epps_scale_gain=round(best_r - r1, 4),
                    stability_survival_ratio=round(surv, 4),
                    scale_profile=tuple(prof),
                )
            )
    links.sort(key=lambda d: d.epps_scale_gain, reverse=True)
    return links


def _decode_market_activity_and_condition(
    sub_inv: np.ndarray,
    mis_series: np.ndarray,
    n_bars: int,
    idx_w: np.ndarray,
) -> tuple[np.ndarray, dict[str, int], np.ndarray, dict[str, int]]:
    """Decode 1-bar Market Activity State (1..6) and Windowed Condition State (0..4)."""
    n_w = sub_inv.shape[1]
    cond_w = np.zeros(n_w, dtype=np.int64)
    act_w = np.ones(n_w, dtype=np.int64)
    q82 = float(np.percentile(mis_series, 82))
    q_opt = float(np.percentile(sub_inv[1], 75))
    q_mac = float(np.percentile(sub_inv[4], 80))
    for w in range(n_w):
        w_spot, w_opt, w_etf, w_vol, w_mac = sub_inv[:, w]
        if w_mac >= q_mac and w_opt >= q_opt:
            act_w[w] = 6  # LIQUIDATION_TAIL_UNWIND
        elif w_opt >= q_opt and w_spot < float(np.median(sub_inv[0])):
            act_w[w] = 4  # VOL_SURFACE_SKEW_REPRICING
        elif w_etf > 0.52 and w_spot > 0.48:
            act_w[w] = 3  # ETF_BASKET_ARBITRAGE_SWEEP
        elif w_vol < float(np.percentile(sub_inv[3], 20)):
            act_w[w] = 5  # LOW_PARTICIPATION_CHOP
        elif w_opt < float(np.percentile(sub_inv[1], 35)):
            act_w[w] = 2  # GAMMA_PINNED_COMPRESSION
        else:
            act_w[w] = 1  # INSTITUTIONAL_TREND_ACCUMULATION

        if mis_series[w] > 1.15 * q82:
            cond_w[w] = 1  # SPOT_OPTIONS_PARITY_VOL_DISLOCATION
        elif w_mac >= q_mac and mis_series[w] > 0.75 * q82:
            cond_w[w] = 4  # MACRO_LIQUIDITY_REGIME_FRACTURE
        elif w_opt >= q_opt and w_spot > 0.46:
            cond_w[w] = 3  # GAMMA_VANNA_CONVEXITY_SQUEEZE
        elif abs(w_spot - w_etf) > float(np.percentile(np.abs(sub_inv[0] - sub_inv[2]), 82)):
            cond_w[w] = 2  # SINGLE_STOCK_BASKET_DISPERSION_BREAK
        else:
            cond_w[w] = 0  # COHERENT_NO_ARBITRAGE_EQUILIBRIUM

    act_bars = np.interp(np.arange(n_bars), idx_w, act_w).round().astype(np.int64)
    act_counts = {nm: int(np.sum(act_bars == c)) for c, nm in MARKET_ACTIVITY_CODES.items()}
    cond_counts = {nm: int(np.sum(cond_w == c)) for c, nm in MARKET_CONDITION_CODES.items()}
    return act_bars, act_counts, cond_w, cond_counts


def run_market_structural_involvement_mode(
    streams: dict[str, np.ndarray] | None = None,
) -> MarketInvolvementModeReport:
    """Execute the General Structural Involvement & Truth-Bracketed Discovery Mode."""
    data = streams if streams is not None else synthesize_institutional_market_streams(2400, seed=42)
    n_bars = len(next(iter(data.values())))
    t_grid = np.arange(n_bars, dtype=np.float64)
    ch_w, ch_z = {}, {}
    for ch, arr in data.items():
        ch_w[ch] = np.nan_to_num(observed_weights(np.asarray(arr, float), expanding=False)["w"], nan=0.0)
        ch_z[ch] = (arr - float(np.mean(arr))) / max(float(np.std(arr)), 1e-9)
    ref_ols = fast_prefix_window_ols(t_grid, ch_z["SPOT_PX"], ch_z["VWAP_ANCHOR"], width=120.0, step=30.0)
    idx_w = np.searchsorted(t_grid, ref_ols.t_mid)
    sub_names = tuple(MARKET_SUBSETS.keys())
    sub_inv = np.vstack([np.mean(np.vstack([ch_w[c][idx_w] for c in MARKET_SUBSETS[s] if c in ch_w]), axis=0) for s in sub_names])
    links = _search_market_links(data)
    ch_list = list(data.keys())
    n2i = {nm: i for i, nm in enumerate(ch_list)}
    strong = [d for d in links if d.corr_best_scale >= 0.72][:48]
    u, v = np.array([n2i[d.ch_a] for d in strong], np.int64), np.array([n2i[d.ch_b] for d in strong], np.int64)
    it = LG.iterate(LG.from_edges(len(ch_list), u, v), levels=3, cap=100_000)
    lvl_labels = ("L0_Raw_Channels", "L1_Discovered_Links", "L2_Link_Triplets", "L3_System_Meta_Structure")
    h_sum = {
        lvl_labels[k]: {
            "items": float(st["n_nodes"]), "connections": float(st["n_edges"]),
            "mean_neighbours": round(float(st["degree_mean"]), 2),
            "degree_cv": round(float(st["degree_cv"]), 3) if np.isfinite(st["degree_cv"]) else 0.0,
        }
        for k, st in enumerate(it.get("levels", [])) if k < 4
    }
    inv_5x5 = np.array([[float(np.mean(0.5 * (sub_inv[i] + sub_inv[j]))) for j in range(5)] for i in range(5)])
    mis_5x5 = np.array([[float(np.mean(np.abs(sub_inv[i] - sub_inv[j]))) for j in range(5)] for i in range(5)])
    mis_trace = np.abs(ch_z["PC_PARITY_RES"][idx_w]) + np.abs(ch_z["ATM_IV"][idx_w] - ch_z["VIX_SPOT"][idx_w])
    act_bars, act_cnts, cond_w, cond_cnts = _decode_market_activity_and_condition(sub_inv, mis_trace, n_bars, idx_w)
    n_ta = sum(1 for d in links if d.truth_tier == "TIER_A_STRUCTURAL_IDENTITY")
    return MarketInvolvementModeReport(
        sub_names, idx_w, sub_inv, inv_5x5, mis_5x5, tuple(links),
        n_ta, len(links) - n_ta, h_sum, act_bars, act_cnts, cond_w, cond_cnts,
    )
