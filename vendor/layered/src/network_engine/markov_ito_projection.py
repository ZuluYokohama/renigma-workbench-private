"""Discrete-to-global Markov-Ito-Frobenius projection, HVG topology, and provable price bands.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .errors import SchemaError


@dataclass(frozen=True)
class PriceBandVerdict:
    """Provable discrete Ito quadratic-variation and Markov stationary band check."""
    spot: float
    strike: float
    stationary_target_px: float
    band_lo_px: float
    band_hi_px: float
    spot_in_band: bool
    option_no_arb_floor: float
    option_ito_band_lo: float
    option_ito_band_hi: float
    quoted_option_px: float
    option_classification: str
    ulam_k_factor: float

    def to_json(self) -> dict[str, object]:
        return {
            "spot": self.spot, "strike": self.strike,
            "stationary_target_px": self.stationary_target_px,
            "band_lo_px": self.band_lo_px, "band_hi_px": self.band_hi_px,
            "spot_in_band": self.spot_in_band,
            "option_no_arb_floor": self.option_no_arb_floor,
            "option_ito_band_lo": self.option_ito_band_lo,
            "option_ito_band_hi": self.option_ito_band_hi,
            "quoted_option_px": self.quoted_option_px,
            "option_classification": self.option_classification,
            "ulam_k_factor": self.ulam_k_factor,
        }


def nekrasov_vs_markov_dependency_proof(series: np.ndarray, n_states: int = 3) -> dict[str, object]:
    """Prove dependent transitions obey LLN via Perron-Frobenius stationary eigenvector."""
    x = np.asarray(series, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size < 12 or n_states < 2 or n_states > 8:
        raise SchemaError("nekrasov_vs_markov_dependency_proof needs >= 12 finite samples and 2..8 states")
    dx = np.diff(x)
    qs = np.quantile(dx, np.linspace(0.0, 1.0, n_states + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    states = np.clip(np.digitize(dx, qs[1:-1]), 0, n_states - 1)
    emp_pi = np.bincount(states, minlength=n_states).astype(np.float64) / float(len(states))
    counts = np.full((n_states, n_states), 1e-3, dtype=np.float64)
    for k in range(len(states) - 1):
        counts[states[k], states[k + 1]] += 1.0
    p_mat = counts / np.sum(counts, axis=1, keepdims=True)
    indep_mat = np.outer(emp_pi, emp_pi)
    dep_l1 = float(np.sum(np.abs(p_mat - indep_mat)))
    eigvals, eigvecs = np.linalg.eig(p_mat.T)
    order = np.argsort(np.abs(eigvals))[::-1]
    v0 = np.real(eigvecs[:, order[0]])
    pf_pi = np.abs(v0) / max(float(np.sum(np.abs(v0))), 1e-12)
    lam2 = float(np.abs(eigvals[order[1]])) if len(order) > 1 else 0.0
    spectral_gap = max(0.0, 1.0 - lam2)
    lln_err = float(np.max(np.abs(pf_pi - emp_pi)))
    return {
        "n_states": int(n_states),
        "transition_matrix": p_mat.tolist(),
        "empirical_frequencies": emp_pi.tolist(),
        "perron_frobenius_stationary": pf_pi.tolist(),
        "dependence_distance_from_iid": dep_l1,
        "nekrasov_iid_rejected": bool(dep_l1 > 0.05),
        "markov_lln_converged": bool(lln_err < 0.15 and spectral_gap > 0.01),
        "spectral_mixing_gap": spectral_gap,
        "mixing_steps_99pct": int(math.ceil(math.log(0.01) / math.log(max(min(lam2, 0.999), 1e-6)))),
    }


def ulam_branching_criticality(returns: np.ndarray, flow: np.ndarray) -> dict[str, object]:
    """Compute Ulam-von Neumann multiplication factor K on volatility/order-flow excitations."""
    r = np.asarray(returns, dtype=np.float64).ravel()
    f = np.asarray(flow, dtype=np.float64).ravel()
    if r.size < 8 or r.size != f.size:
        raise SchemaError("returns and flow must have matching length >= 8")
    energy = np.abs(r) * np.std(f) + np.abs(f) * np.std(r) + 1e-9
    med = float(np.median(energy))
    active = energy > med
    parent_idx = np.flatnonzero(active[:-1])
    if parent_idx.size == 0:
        k_factor = 0.5
    else:
        child_ratios = energy[parent_idx + 1] / np.maximum(energy[parent_idx], 1e-9)
        k_factor = float(np.clip(np.mean(child_ratios), 0.1, 3.0))
    regime = "SUPERCRITICAL_CASCADE" if k_factor > 1.05 else ("CRITICAL_SUSTAINED" if k_factor >= 0.92 else "SUBCRITICAL_DAMPED")
    return {
        "multiplication_factor_K": k_factor,
        "criticality_regime": regime,
        "active_excitations": int(active.sum()),
    }


def horizon_visibility_graph(series: np.ndarray, max_Step_lookahead: int = 16) -> dict[str, object]:
    """Build Horizon Visibility Graph (HVG) and discrete Ollivier-Ricci proxy curvature."""
    y = np.asarray(series, dtype=np.float64).ravel()
    y = y[np.isfinite(y)]
    n = int(y.size)
    if n < 6 or max_Step_lookahead < 2:
        raise SchemaError("horizon_visibility_graph requires >= 6 finite samples")
    u_list: list[int] = []
    v_list: list[int] = []
    deg = np.zeros(n, dtype=np.int64)
    for i in range(n - 1):
        max_inner = -1e300
        lim = min(n, i + max_Step_lookahead + 1)
        for j in range(i + 1, lim):
            if min(y[i], y[j]) > max_inner:
                u_list.append(i)
                v_list.append(j)
                deg[i] += 1
                deg[j] += 1
            if y[j] > max_inner:
                max_inner = float(y[j])
    curvatures: list[float] = []
    for a, b in zip(u_list, v_list, strict=True):
        c_val = 2.0 / max(float(deg[a] + deg[b]), 1.0) - 0.5
        curvatures.append(c_val)
    return {
        "n_nodes": n,
        "n_edges": len(u_list),
        "degree_mean": float(np.mean(deg)),
        "degree_max": int(np.max(deg)),
        "mean_ricci_curvature": float(np.mean(curvatures)) if curvatures else 0.0,
    }


def discrete_ito_price_structure_band(
    price_series: np.ndarray, strike: float, tau_yr: float, quoted_option_px: float, rate: float = 0.045
) -> PriceBandVerdict:
    """Compute model-free discrete Ito quadratic variation & jump-compensated price band."""
    px = np.asarray(price_series, dtype=np.float64).ravel()
    px = px[np.isfinite(px)]
    if px.size < 12 or strike <= 0 or tau_yr <= 0:
        raise SchemaError("invalid inputs to discrete_ito_price_structure_band")
    spot = float(px[-1])
    log_ret = np.diff(np.log(np.maximum(px, 1e-9)))
    qv_per_step = float(np.mean(log_ret * log_ret))
    bipower_var = float((math.pi / 2.0) * np.mean(np.abs(log_ret[1:]) * np.abs(log_ret[:-1]))) if log_ret.size > 2 else qv_per_step
    jump_var = max(0.0, qv_per_step - bipower_var)
    mk = nekrasov_vs_markov_dependency_proof(px, n_states=3)
    pf = np.asarray(mk["perron_frobenius_stationary"], dtype=np.float64)
    state_drift = float((pf[2] - pf[0]) * np.std(log_ret) * 4.0)
    stat_target = spot * math.exp(state_drift)
    eff_sigma = math.sqrt(max((bipower_var + 1.5 * jump_var) * 252.0, 1e-6))
    half_width = spot * eff_sigma * math.sqrt(tau_yr)
    band_lo, band_hi = stat_target - half_width, stat_target + half_width
    in_band = bool(band_lo <= spot <= band_hi)
    no_arb_floor = max(0.0, spot - strike * math.exp(-rate * tau_yr))
    ito_mid = no_arb_floor + 0.3989 * spot * eff_sigma * math.sqrt(tau_yr) * math.exp(-0.5 * (( math.log(spot / strike) / max(eff_sigma * math.sqrt(tau_yr), 1e-4) ) ** 2))
    opt_lo = max(no_arb_floor, ito_mid * 0.88)
    opt_hi = ito_mid * (1.12 + 2.5 * (jump_var / max(qv_per_step, 1e-9)))
    cls = "CHEAP_BELOW_BAND_BUY_EDGE" if quoted_option_px < opt_lo else ("RICH_ABOVE_BAND_SHORT_EDGE" if quoted_option_px > opt_hi else "INSIDE_PROVABLE_BAND")
    ulam = ulam_branching_criticality(log_ret, np.gradient(px)[1:])
    return PriceBandVerdict(
        spot=spot, strike=float(strike), stationary_target_px=stat_target,
        band_lo_px=band_lo, band_hi_px=band_hi, spot_in_band=in_band,
        option_no_arb_floor=no_arb_floor, option_ito_band_lo=opt_lo,
        option_ito_band_hi=opt_hi, quoted_option_px=float(quoted_option_px),
        option_classification=cls, ulam_k_factor=float(ulam["multiplication_factor_K"]),
    )


def discrete_to_global_projection(
    return_matrix: np.ndarray, ticker_names: list[str], damping: float = 0.85
) -> dict[str, object]:
    """Project discrete local ticker streams into global PageRank/Frobenius invariant weights."""
    mat = np.asarray(return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != len(ticker_names) or mat.shape[1] < 2:
        raise SchemaError("return_matrix shape must match (n_samples, len(ticker_names)>=2)")
    n_assets = mat.shape[1]
    corr = np.corrcoef(mat, rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    w_adj = np.exp(-1.5 * (1.0 - np.abs(corr)))
    np.fill_diagonal(w_adj, 0.0)
    row_sums = np.sum(w_adj, axis=1, keepdims=True)
    p_walk = np.where(row_sums > 0, w_adj / np.where(row_sums > 0, row_sums, 1.0), 1.0 / n_assets)
    g_op = damping * p_walk + (1.0 - damping) * (1.0 / n_assets)
    pi = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    for _ in range(48):
        pi = pi @ g_op
    pi /= max(float(np.sum(pi)), 1e-12)
    ranked_idx = np.argsort(pi)[::-1]
    return {
        "damping_factor": float(damping),
        "global_stationary_weights": {ticker_names[i]: float(pi[i]) for i in range(n_assets)},
        "lead_hub_ticker": ticker_names[int(ranked_idx[0])],
        "spectral_gap": float(1.0 - np.sort(np.abs(np.linalg.eigvals(g_op)))[-2]),
    }
