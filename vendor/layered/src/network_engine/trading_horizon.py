"""Horizon-indexed trading, 12-Map Atlas, ML/NN Search Bridge, Options, and P3-P8+R1.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cayley_dickson import (
    cd_associator,
    julia_stability_index,
    lie_geodesic_rollout,
    sedenion_assessors,
    tower_lift_sequence,
)
from .channel import ChannelSpec
from .errors import SchemaError
from .kernel.pipeline import NetworkResult, run as kernel_run
from .kernel.plugins.horizon_maps import verify_all_maps_causality
from .manifold import UNIT_QUATERNION, qexp_rotvec
from .ml_search_bridge import (
    build_compute_surface,
    detect_anomaly_trace,
    search_and_connect_auxiliary_networks,
    sheaf_neural_bidirectional_project,
)
from .options_manifold import build_options_surface, evaluate_option_strategy
from .phases_p3_p8 import (
    align_p6_memory_vs_surface,
    build_p3_contract,
    build_p4_precision_ellipse,
    build_p5_telemetry_stream,
    compute_r1_spectral_band,
    sign_and_verify_p7_package,
)
from .sheaf_hodge import concentric_structural_spheres, hodge_decomposition
from .stream import Stream
from .tooling_bridge import run_integrated_tooling
from .units import parse

HORIZONS: dict[str, dict[str, float | int]] = {
    "1m": {"bars": 12, "dt_s": 60.0, "target_pct": 0.35, "stop_pct": 0.18, "tau_yr": 1.0 / 252.0},
    "5m": {"bars": 12, "dt_s": 300.0, "target_pct": 0.75, "stop_pct": 0.38, "tau_yr": 2.0 / 252.0},
    "15m": {"bars": 16, "dt_s": 900.0, "target_pct": 1.25, "stop_pct": 0.62, "tau_yr": 3.0 / 252.0},
    "1H": {"bars": 16, "dt_s": 3600.0, "target_pct": 2.10, "stop_pct": 1.05, "tau_yr": 5.0 / 252.0},
    "4H": {"bars": 18, "dt_s": 14400.0, "target_pct": 3.80, "stop_pct": 1.85, "tau_yr": 10.0 / 252.0},
    "1D": {"bars": 20, "dt_s": 86400.0, "target_pct": 6.40, "stop_pct": 3.10, "tau_yr": 21.0 / 252.0},
    "1W": {"bars": 16, "dt_s": 604800.0, "target_pct": 11.50, "stop_pct": 5.40, "tau_yr": 63.0 / 252.0},
    "4W": {"bars": 12, "dt_s": 2419200.0, "target_pct": 18.00, "stop_pct": 8.50, "tau_yr": 126.0 / 252.0},
}


@dataclass(frozen=True)
class PositionLock:
    """Position lock state fixed into the network alignment to book target profit."""
    ticker: str
    horizon: str
    direction: str          # "LONG" | "SHORT"
    entry_price: float
    target_price: float
    stop_price: float
    alignment_score: float
    expected_profit_pct: float
    hit_probability: float

    def to_json(self) -> dict[str, object]:
        return {
            "ticker": self.ticker, "horizon": self.horizon, "direction": self.direction,
            "entry_price": self.entry_price, "target_price": self.target_price,
            "stop_price": self.stop_price, "alignment_score": self.alignment_score,
            "expected_profit_pct": self.expected_profit_pct, "hit_probability": self.hit_probability,
        }


def _market_spec(ticker: str) -> tuple[list[ChannelSpec], dict[str, object]]:
    """Build channel declarations, derived_streams, and relation spec for a market stream."""
    ch_specs = [
        ChannelSpec("price", parse("1"), lo=0.0, hi=10000.0, description=f"{ticker} price"),
        ChannelSpec("activity_index", parse("1"), description="monotone activity & profit index"),
        ChannelSpec("order_flow", parse("1"), lo=-50.0, hi=50.0, description="net order flow"),
        ChannelSpec("macro_vix", parse("1"), lo=5.0, hi=90.0, description="volatility with honest NaN gaps"),
        ChannelSpec("q_state", parse("1"), shape=(4,), manifold=UNIT_QUATERNION, description="SO(4) rotor state"),
    ]
    spec = {
        "streams": [{"name": "market", "clock": "market_clock", "channels": [c.to_json() for c in ch_specs]}],
        "selected_indices": [{"stream": "market", "channel": "activity_index", "direction": 1, "flat_tol": 0.0}],
        "derived_streams": [
            {"map": "quaternion_price_flow_rotor", "src": "market", "out": "rotor_stream", "binding": {"price": "price", "flow": "order_flow"}},
            {"map": "conformal_sphere_radius", "src": "market", "out": "conformal_stream", "binding": {"price": "price", "flow": "order_flow"}},
            {"map": "sedenion_assessor_tension", "src": "market", "out": "sedenion_stream", "binding": {"price": "price", "flow": "order_flow"}},
            {"map": "chingon_64d_horizon_flux", "src": "market", "out": "chingon_stream", "binding": {"price": "price", "flow": "order_flow"}},
        ],
        "relations": [
            {"type": "time_adjacency", "stream": "market", "channels": ["price", "order_flow"], "sigma": {"price": 5.0, "order_flow": 2.0}},
            {"type": "time_adjacency", "stream": "market", "channels": ["q_state"], "sigma": {"q_state": 0.15}},
            {"type": "derived", "src": "market", "dst": "rotor_stream", "map": "quaternion_price_flow_rotor", "binding": {"price": "price", "flow": "order_flow"}, "sigma": {"q_flow": 0.10}},
            {"type": "derived", "src": "market", "dst": "sedenion_stream", "map": "sedenion_assessor_tension", "binding": {"price": "price", "flow": "order_flow"}, "sigma": {"sed_zd_tension": 0.50}},
            {"type": "selected_index", "index": 0, "sigma": 1.0},
            {"type": "dynamic_linear", "stream": "market", "src": "order_flow", "dst": "price", "sigma": 2.0},
        ],
    }
    return ch_specs, spec


def make_market_streams(ticker: str, horizon: str = "1D", n_samples: int = 64, seed: int = 42) -> tuple[list[Stream], dict[str, object]]:
    """Build multi-channel market & macro streams with explicit NaN gaps and unit quaternions."""
    if horizon not in HORIZONS or n_samples < 16 or n_samples > 2048:
        raise SchemaError(f"invalid horizon {horizon!r} or n_samples {n_samples}")
    t_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(ticker.upper()))
    rng = np.random.default_rng(seed + t_hash)
    t = np.arange(n_samples, dtype=np.float64) * float(HORIZONS[horizon]["dt_s"])
    drift = 0.0022 if (t_hash % 2 == 0) else -0.0014
    ret = drift + 0.011 * np.sin(np.linspace(0.0, 3.2 * np.pi, n_samples)) + rng.normal(0.0, 0.006, n_samples)
    px = (100.0 + float(t_hash % 400)) * np.exp(np.cumsum(ret))
    vol_idx = np.cumsum(np.abs(ret) * 100.0 + rng.uniform(0.4, 1.4, n_samples))
    flow = np.gradient(px) / np.maximum(px, 1.0) * 100.0
    vix = 18.5 - 4.0 * np.sin(np.linspace(0.0, 2.5 * np.pi, n_samples)) + rng.normal(0.0, 0.6, n_samples)
    vix_present = np.ones(n_samples, dtype=bool)
    vix_present[n_samples // 3] = False
    vix_present[(2 * n_samples) // 3] = False
    vix_gaps = np.where(vix_present, vix, np.nan)
    q_rot = qexp_rotvec(np.column_stack([ret * 18.0, flow * 0.25, (vix - 18.5) * 0.08]))
    ch_specs, spec = _market_spec(ticker)
    data_dict = {
        "market": {
            "t": t, "price": px, "activity_index": vol_idx, "order_flow": flow,
            "macro_vix": vix_gaps, "macro_vix__present": vix_present, "q_state": q_rot,
        }
    }
    st = Stream(
        "market_full", "market_clock", t, tuple(c for c in ch_specs if c.name != "macro_vix"),
        {k: data_dict["market"][k] for k in ("price", "activity_index", "order_flow", "q_state")},
    )
    return [st], {"data": data_dict, "spec": spec, "vix_present": vix_present}


def _regime_consolidation(hodge: dict[str, object], tower: dict[str, np.ndarray], stability: float) -> dict[str, object]:
    """Compute distributed 3-regime consolidation probabilities and transition matrix."""
    s16 = tower["S16"]
    a_norm = float(np.linalg.norm(cd_associator(s16[-3], s16[-2], s16[-1])))
    harm, grad = float(hodge["harmonic_fraction"]), float(hodge["grad_fraction"])
    raw_exp = max(0.05, grad * (0.6 + 0.4 * stability))
    raw_cmp = max(0.05, (1.0 - harm) * 0.45)
    raw_bif = max(0.05, harm + 0.35 * min(a_norm, 1.0))
    tot = raw_exp + raw_cmp + raw_bif
    p_exp, p_cmp, p_bif = raw_exp / tot, raw_cmp / tot, raw_bif / tot
    dominant = "EXPANSION" if (p_exp >= p_cmp and p_exp >= p_bif) else ("COMPRESSION" if p_cmp >= p_bif else "BIFURCATION")
    return {
        "probabilities": {"EXPANSION": p_exp, "COMPRESSION": p_cmp, "BIFURCATION": p_bif},
        "dominant_regime": dominant, "sedenion_associator_norm": a_norm,
        "zero_divisor_assessor_count": len(sedenion_assessors()),
        "transition_matrix": [[0.68, 0.22, 0.10], [0.28, 0.54, 0.18], [0.32, 0.28, 0.40]],
    }


def lock_position(
    ticker: str, horizon: str, direction: str, last_price: float,
    cone: dict[str, object], regime: dict[str, object]
) -> PositionLock:
    """Fix user position into the network alignment and compute profit-booking levels."""
    if direction not in ("LONG", "SHORT") or horizon not in HORIZONS:
        raise SchemaError("invalid direction or horizon")
    cfg = HORIZONS[horizon]
    sgn = 1.0 if direction == "LONG" else -1.0
    tgt_pct, stp_pct = float(cfg["target_pct"]), float(cfg["stop_pct"])
    target_px = last_price * (1.0 + sgn * (tgt_pct / 100.0))
    stop_px = last_price * (1.0 - sgn * (stp_pct / 100.0))
    traj = np.asarray(cone["price_band_mid"], dtype=np.float64)
    net_move = float(traj[-1] - last_price) * sgn
    p_exp = float(regime["probabilities"]["EXPANSION"])
    align = float(np.clip(0.52 + 0.25 * np.tanh(net_move / max(last_price * 0.01, 1e-6)) + 0.20 * p_exp, 0.05, 0.98))
    hit_prob = float(np.clip(align * (1.0 - 0.35 * float(regime["probabilities"]["BIFURCATION"])), 0.05, 0.96))
    return PositionLock(
        ticker=ticker.upper(), horizon=horizon, direction=direction,
        entry_price=float(last_price), target_price=float(target_px), stop_price=float(stop_px),
        alignment_score=align, expected_profit_pct=tgt_pct * hit_prob - stp_pct * (1.0 - hit_prob),
        hit_probability=hit_prob,
    )


def _build_cone(px: np.ndarray, q_arr: np.ndarray, h_bars: int) -> dict[str, object]:
    """Compute price cone of uncertainty from Lie geodesic rollout."""
    rollout = lie_geodesic_rollout(q_arr, horizon_steps=h_bars)
    last_px = float(px[-1])
    recent_slope = float(np.mean(np.diff(px[-8:])))
    q_path = np.asarray(rollout["trajectory_q"], dtype=np.float64)
    rad = np.asarray(rollout["cone_radius"], dtype=np.float64)
    steps = np.arange(1, h_bars + 1, dtype=np.float64)
    mid_px = last_px + steps * recent_slope * (0.65 + 0.35 * q_path[:, 0])
    spread_px = last_px * 0.008 * (1.0 + 4.5 * rad)
    return {
        "horizon_bars": h_bars, "price_band_mid": mid_px.tolist(),
        "price_band_upper_1sigma": (mid_px + spread_px).tolist(),
        "price_band_lower_1sigma": (mid_px - spread_px).tolist(),
        "price_band_upper_2sigma": (mid_px + 2.0 * spread_px).tolist(),
        "price_band_lower_2sigma": (mid_px - 2.0 * spread_px).tolist(),
        "lie_generator": rollout["omega_generator"],
    }


def _build_phases_and_ml(
    net_res: NetworkResult, mkt: dict[str, np.ndarray], hodge: dict[str, object],
    tooling: dict[str, object], h_bars: int
) -> tuple[dict[str, object], dict[str, object]]:
    """Run P3-P8+R1 phases and ML/NN bi-directional projection + auxiliary network search."""
    t_arr = np.asarray(mkt["t"], dtype=np.float64)
    px = np.asarray(mkt["price"], dtype=np.float64)
    p3 = build_p3_contract(net_res)
    p4 = build_p4_precision_ellipse(net_res)
    p5 = build_p5_telemetry_stream(net_res)
    p6 = align_p6_memory_vs_surface(t_arr)
    p7 = sign_and_verify_p7_package({"mode_hash": net_res.mode_hash, "p3_elements": p3["total_elements"]}, "ne-local-key")
    r1 = compute_r1_spectral_band(net_res)
    phases = {"P3_contract": p3, "P4_precision": p4, "P5_telemetry": p5, "P6_alignment": p6, "P7_security": p7, "R1_spectral": r1}
    surf = build_compute_surface(px, mkt["order_flow"], mkt["macro_vix"], mkt["q_state"])
    z_feat = np.asarray(surf["z_features"], dtype=np.float64)
    online_chg = list(tooling["online_bocpd"]["changes_detected"])
    trace = detect_anomaly_trace(z_feat, hodge, online_chg)
    bidir = sheaf_neural_bidirectional_project(net_res.relation_graph, px, z_feat, back_bars=8, fwd_bars=h_bars)
    search_res = search_and_connect_auxiliary_networks(px, z_feat, bidir, trace)
    ml_bridge = {
        "compute_surface": {
            "shape": surf["shape"], "dtype": surf["dtype"],
            "buffer_bytes_64aligned": surf["buffer_bytes_64aligned"],
            "valid_fraction": surf["valid_fraction"],
            "missing_preserved_count": surf["missing_preserved_count"],
        },
        "anomaly_trace": trace,
        "bidirectional_projection": bidir,
        "auxiliary_network_search": search_res,
    }
    return phases, ml_bridge


def run_horizon_engine(
    ticker: str = "NVDA", horizon: str = "1D", preset: str = "clock_default",
    lock_dir: str = "LONG", n_samples: int = 64, option_strategy: str = "LONG_CALL"
) -> dict[str, object]:
    """Run the native network_engine kernel and layer the full 12-Map + ML/Search + Options + P3-P8 stack."""
    streams, bundle = make_market_streams(ticker, horizon=horizon, n_samples=n_samples)
    data, spec = bundle["data"], bundle["spec"]
    mode_arg: dict[str, object] = {
        "preset": preset, "detector": "slice",
        "windows": {"basis": "data", "samples_per_window": 16, "step_fraction": 0.25, "interval_window_isi": 5.0},
    }
    net_res: NetworkResult = kernel_run(data, spec, mode_arg)
    rg = net_res.relation_graph
    hodge = hodge_decomposition(rg)
    q_arr = np.asarray(data["market"]["q_state"], dtype=np.float64)
    tower = tower_lift_sequence(q_arr)
    julia = julia_stability_index(tower["S16"][-1])
    spheres = concentric_structural_spheres(rg)
    px = np.asarray(data["market"]["price"], dtype=np.float64)
    h_bars = int(HORIZONS[horizon]["bars"])
    cone = _build_cone(px, q_arr, h_bars)
    regime = _regime_consolidation(hodge, tower, float(julia["stability"]))
    pos_lock = lock_position(ticker, horizon, lock_dir, float(px[-1]), cone, regime)
    opt_surf = build_options_surface(float(px[-1]), float(HORIZONS[horizon]["tau_yr"]), 0.28, float(hodge["harmonic_fraction"]), tower["S16"][-1])
    opt_eval = evaluate_option_strategy(option_strategy, opt_surf, cone)
    map_atlas = verify_all_maps_causality(streams[0])
    tooling = run_integrated_tooling(data["market"]["t"], px, data["market"]["order_flow"], data["market"]["macro_vix"])
    phases, ml_bridge = _build_phases_and_ml(net_res, data["market"], hodge, tooling, h_bars)
    return {
        "ticker": ticker.upper(), "horizon": horizon, "preset": preset,
        "mode_hash": net_res.mode_hash,
        "all_property_checks_hold": bool(net_res.summary["all_property_checks_hold"]),
        "absent_vix_samples": int((~np.asarray(bundle["vix_present"])).sum()),
        "hodge_sheaf": hodge,
        "concentric_spheres": [s.to_json() for s in spheres],
        "cayley_dickson_tower": {"dims": [2, 4, 8, 16, 32, 64], "julia_stability": julia["stability"], "sedenion_assessors": 84},
        "cone_of_uncertainty": cone, "regime_consolidation": regime,
        "position_lock": pos_lock.to_json(),
        "options_surface": opt_surf, "options_strategy_eval": opt_eval,
        "derived_map_atlas": map_atlas, "integrated_tooling": tooling,
        "ml_search_bridge": ml_bridge, "phases_p3_p8_r1": phases, "network_result": net_res,
    }
