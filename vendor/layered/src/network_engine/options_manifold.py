"""Options chain surface, 4D quaternion Greeks, sedenion Vanna/Charm, and strategy payoff cones.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import norm

from .cayley_dickson import cd_associator, cd_mul
from .errors import SchemaError
from .manifold import qexp_rotvec

STRATEGIES = (
    "SPOT_EQUITY",
    "LONG_CALL",
    "LONG_PUT",
    "BULL_CALL_SPREAD",
    "BEAR_PUT_SPREAD",
    "LONG_STRADDLE",
)
STRIKE_RATIOS = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)


@dataclass(frozen=True)
class OptionGreeks:
    """First- and second-order Greeks embedded on unit quaternion and sedenion manifolds."""
    strike: float
    moneyness: float
    call_price: float
    put_price: float
    market_iv: float
    network_iv: float
    iv_edge: float
    delta_call: float
    delta_put: float
    gamma: float
    vega: float
    theta: float
    vanna: float
    charm: float
    q_greek_rotor: tuple[float, float, float, float]

    def to_json(self) -> dict[str, object]:
        return {
            "strike": self.strike, "moneyness": self.moneyness,
            "call_price": self.call_price, "put_price": self.put_price,
            "market_iv": self.market_iv, "network_iv": self.network_iv, "iv_edge": self.iv_edge,
            "delta_call": self.delta_call, "delta_put": self.delta_put,
            "gamma": self.gamma, "vega": self.vega, "theta": self.theta,
            "vanna": self.vanna, "charm": self.charm,
            "q_greek_rotor": list(self.q_greek_rotor),
        }


def _bs_d1_d2(spot: float, strike: float, tau_yr: float, sigma: float, rate: float = 0.045) -> tuple[float, float]:
    """Compute Black-Scholes d1 and d2 with safe floor on tau_yr and sigma."""
    if spot <= 0 or strike <= 0:
        raise SchemaError("spot and strike must be positive")
    t_safe = max(float(tau_yr), 1.0 / (365.25 * 24.0 * 60.0))
    v_safe = max(float(sigma), 0.02)
    sqrt_t = math.sqrt(t_safe)
    d1 = (math.log(spot / strike) + (rate + 0.5 * v_safe * v_safe) * t_safe) / (v_safe * sqrt_t)
    return d1, d1 - v_safe * sqrt_t


def compute_strike_greeks(
    spot: float, strike: float, tau_yr: float, market_iv: float, network_iv: float
) -> OptionGreeks:
    """Compute option prices, 1st/2nd order Greeks, and unit-quaternion rotor embedding."""
    if spot <= 0 or strike <= 0:
        raise SchemaError("spot and strike must be > 0")
    t_safe = max(float(tau_yr), 1.0 / (365.25 * 24.0 * 60.0))
    v_mkt, v_net, rate = max(float(market_iv), 0.02), max(float(network_iv), 0.02), 0.045
    d1, d2 = _bs_d1_d2(spot, strike, t_safe, v_net, rate)
    sqrt_t, disc = math.sqrt(t_safe), math.exp(-rate * t_safe)
    nd1, nd2, pdf_d1 = float(norm.cdf(d1)), float(norm.cdf(d2)), float(norm.pdf(d1))
    call_px = float(spot * nd1 - strike * disc * nd2)
    put_px = float(strike * disc * float(norm.cdf(-d2)) - spot * float(norm.cdf(-d1)))
    gamma = float(pdf_d1 / (spot * v_net * sqrt_t))
    vega = float(spot * pdf_d1 * sqrt_t * 0.01)
    theta = float((-spot * pdf_d1 * v_net / (2.0 * sqrt_t) - rate * strike * disc * nd2) / 365.25)
    vanna = float(-pdf_d1 * d2 / v_net)
    charm = float(-pdf_d1 * (2.0 * rate * t_safe - d2 * v_net * sqrt_t) / (2.0 * t_safe * v_net * sqrt_t))
    q_rot = qexp_rotvec(np.array([nd1 * 0.8, gamma * spot * 4.0, vega / max(spot * 0.01, 1e-6)], dtype=np.float64))
    return OptionGreeks(
        strike=float(strike), moneyness=float(strike / spot),
        call_price=call_px, put_price=put_px,
        market_iv=v_mkt, network_iv=v_net, iv_edge=float(v_net - v_mkt),
        delta_call=nd1, delta_put=float(nd1 - 1.0),
        gamma=gamma, vega=vega, theta=theta, vanna=vanna, charm=charm,
        q_greek_rotor=(float(q_rot[0]), float(q_rot[1]), float(q_rot[2]), float(q_rot[3])),
    )


def build_options_surface(
    spot: float, tau_yr: float, base_iv: float, hodge_harm: float, sed_vec: np.ndarray
) -> dict[str, object]:
    """Construct strike chain, network-implied vol skew, and sedenion convexity flux."""
    if spot <= 0:
        raise SchemaError("spot must be > 0")
    s16 = np.asarray(sed_vec, dtype=np.float64).ravel()
    if len(s16) < 16:
        raise SchemaError("sed_vec must have at least 16 components")
    a_vec = cd_associator(s16[:16], np.roll(s16[:16], 3), np.roll(s16[:16], 7))
    skew_tilt = float(np.tanh(a_vec[1] * 2.5)) * 0.045
    smile_curv = float(0.18 + 0.45 * hodge_harm + 0.15 * np.linalg.norm(a_vec))
    chain: list[dict[str, object]] = []
    for ratio in STRIKE_RATIOS:
        k_strike = round(spot * ratio, 2)
        m_log = math.log(ratio)
        mkt_iv = max(0.08, base_iv * (1.0 - 0.35 * m_log + 1.2 * m_log * m_log))
        net_iv = max(0.08, mkt_iv + skew_tilt * m_log + 0.035 * smile_curv * (0.5 + abs(m_log)))
        chain.append(compute_strike_greeks(spot, k_strike, tau_yr, mkt_iv, net_iv).to_json())
    s_prod = cd_mul(s16[:16], np.roll(s16[:16], 1))
    return {
        "spot_reference": float(spot), "tau_years": float(tau_yr),
        "base_market_iv": float(base_iv), "network_atm_iv": float(chain[3]["network_iv"]),
        "iv_regime_edge": float(chain[3]["iv_edge"]),
        "sedenion_vanna_charm_coupling": float(np.linalg.norm(s_prod[:8])),
        "strikes": chain,
    }


def _payoff_at_spot(strategy: str, s_val: float, legs: dict[str, float]) -> float:
    """Evaluate terminal strategy PnL at underlying price s_val."""
    k1, c1, p1 = legs["k1"], legs["c1"], legs["p1"]
    if strategy == "SPOT_EQUITY":
        return s_val - legs["spot"]
    if strategy == "LONG_CALL":
        return max(0.0, s_val - k1) - c1
    if strategy == "LONG_PUT":
        return max(0.0, k1 - s_val) - p1
    if strategy == "BULL_CALL_SPREAD":
        return (max(0.0, s_val - k1) - max(0.0, s_val - legs["k_call2"])) - legs["cost"]
    if strategy == "BEAR_PUT_SPREAD":
        return (max(0.0, k1 - s_val) - max(0.0, legs["k_put2"] - s_val)) - legs["cost"]
    return abs(s_val - k1) - legs["cost"]


def evaluate_option_strategy(
    strategy: str, surface: dict[str, object], cone: dict[str, object], strike_idx: int = 3
) -> dict[str, object]:
    """Price an option-in strategy across the horizon cone of uncertainty."""
    if strategy not in STRATEGIES:
        raise SchemaError(f"unknown strategy {strategy!r}; valid: {STRATEGIES}")
    strikes = list(surface["strikes"])
    idx = max(0, min(int(strike_idx), len(strikes) - 1))
    row = strikes[idx]
    spot, k1 = float(surface["spot_reference"]), float(row["strike"])
    c1, p1 = max(float(row["call_price"]), 0.01), max(float(row["put_price"]), 0.01)
    otm_c, otm_p = strikes[min(idx + 2, len(strikes) - 1)], strikes[max(idx - 2, 0)]
    costs = {
        "SPOT_EQUITY": spot, "LONG_CALL": c1, "LONG_PUT": p1,
        "BULL_CALL_SPREAD": max(c1 - float(otm_c["call_price"]), 0.01),
        "BEAR_PUT_SPREAD": max(p1 - float(otm_p["put_price"]), 0.01),
        "LONG_STRADDLE": c1 + p1,
    }
    cost = costs[strategy]
    legs = {"spot": spot, "k1": k1, "c1": c1, "p1": p1, "k_call2": float(otm_c["strike"]), "k_put2": float(otm_p["strike"]), "cost": cost}
    s_mid = float(cone["price_band_mid"][-1])
    s_up = float(cone["price_band_upper_1sigma"][-1])
    s_lo = float(cone["price_band_lower_1sigma"][-1])
    p_mid = _payoff_at_spot(strategy, s_mid, legs)
    p_up = _payoff_at_spot(strategy, s_up, legs)
    p_lo = _payoff_at_spot(strategy, s_lo, legs)
    be = spot if strategy == "SPOT_EQUITY" else (k1 - cost if "PUT" in strategy else k1 + cost)
    return {
        "strategy": strategy, "selected_strike": k1, "premium_debit": float(cost),
        "breakeven_price": float(be), "expected_mid_pnl": float(p_mid),
        "upper_1sigma_pnl": float(p_up), "lower_1sigma_pnl": float(p_lo),
        "convexity_roi_pct": float((max(p_mid, p_up, p_lo) / max(cost, 1e-6)) * 100.0),
        "greeks": row,
    }
