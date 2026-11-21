"""
Multiscale Fractal, Multifractal Singularity Spectrum f(alpha), Higuchi Dimension,
Scale-Space Cross-Channel Network, and Iterated Line-Graph Self-Similarity Engine.

Couples directly with network_engine.multiscale (Haar wavelet variance & couple()),
network_engine.dynamics (count_scaling beta), and network_engine.linegraph (iterate & repeat).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .channel import ChannelSpec
from .dynamics import DynamicLinearRelation, count_scaling
from .intervals import EventSet
from . import linegraph as LG
from .multiscale import SCALES, couple, haar_exponent, haar_variance, variance_scale_network, variance_scale_series
from .stream import Stream
from .units import ONE, SECOND


@dataclass(frozen=True)
class MultifractalSpectrumResult:
    """Legendre multifractal singularity spectrum f(alpha) and generalized Hurst H(q)."""

    q_orders: np.ndarray
    zeta_q: np.ndarray
    hurst_q: np.ndarray
    tau_q: np.ndarray
    alpha_holder: np.ndarray
    f_alpha: np.ndarray
    hurst_mono: float
    multifractal_width: float
    asymmetry_skew: float


@dataclass(frozen=True)
class FractalEngineReport:
    """Complete multiscale & multifractal engine synthesis across channels and scales."""

    channels: tuple[str, ...]
    scales: tuple[int, ...]
    haar_exponents: dict[str, float]
    higuchi_dimensions: dict[str, float]
    multifractal_widths: dict[str, float]
    scale_network: dict[str, object]
    scale_relation_couplings: dict[str, dict[str, object]]
    event_count_scaling_beta: float
    linegraph_self_similarity: dict[str, object]


def higuchi_fractal_dimension(x: np.ndarray, k_max: int = 8) -> float:
    """
    Compute Higuchi fractal curve dimension D_F in [1.0, 2.0] in O(N) vectorized passes.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 16:
        return 1.0
    k_lim = max(2, min(int(k_max), n // 4))
    k_vals = np.arange(1, k_lim + 1, dtype=np.float64)
    lk = np.zeros(len(k_vals), dtype=np.float64)
    for idx, k in enumerate(range(1, k_lim + 1)):
        m_sum = 0.0
        for m in range(k):
            sub = arr[m::k]
            n_m = len(sub) - 1
            if n_m > 0:
                norm_factor = float(n - 1) / float(n_m * k)
                m_sum += ( float(np.sum(np.abs(np.diff(sub)))) * norm_factor ) / float(k)
        lk[idx] = max(m_sum / float(k), 1e-15)
    slope = float(np.polyfit(np.log(1.0 / k_vals), np.log(lk), 1)[0])
    return float(np.clip(slope, 1.0, 2.0))


def rolling_higuchi_dimension(
    t: np.ndarray,
    x: np.ndarray,
    window_samples: int = 300,
    step_samples: int = 60,
    k_max: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window Higuchi fractal dimension D_F(t) and local Hurst H(t)=2-D_F(t)."""
    t_arr = np.asarray(t, dtype=np.float64).ravel()
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n = len(x_arr)
    w = max(int(window_samples), 32)
    st = max(int(step_samples), 1)
    starts = range(0, max(n - w + 1, 1), st)
    t_mid: list[float] = []
    df_out: list[float] = []
    for i0 in starts:
        i1 = min(i0 + w, n)
        t_mid.append(0.5 * float(t_arr[i0] + t_arr[i1 - 1]))
        df_out.append(higuchi_fractal_dimension(x_arr[i0:i1], k_max=k_max))
    return np.asarray(t_mid, dtype=np.float64), np.asarray(df_out, dtype=np.float64)


def multifractal_spectrum(
    x: np.ndarray,
    scales: tuple[int, ...] = SCALES,
    q_orders: tuple[float, ...] = (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0),
) -> MultifractalSpectrumResult:
    """
    Compute q-order Wavelet-Leader / MFDFA structure functions S_q(L), Generalized
    Hurst H(q), and concave Legendre singularity spectrum (alpha_Holder, f(alpha)).
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    c = np.r_[0.0, np.cumsum(arr)]
    q_arr = np.asarray([q for q in q_orders if abs(q) > 1e-6], dtype=np.float64)
    s_arr = np.asarray(scales, dtype=np.float64)
    struct = np.zeros((len(q_arr), len(s_arr)), dtype=np.float64)
    for j, sc in enumerate(scales):
        L = int(sc)
        n_blk = (len(arr) // (2 * L)) * 2 * L
        if n_blk < 2 * L:
            struct[:, j] = 1.0
            continue
        blk = np.diff(c[np.arange(0, n_blk + 1, L)]) / float(L)
        diff = np.abs(blk[1::2] - blk[0::2])
        pos = diff[diff > 1e-4 * max(float(np.std(arr)), 1e-6)]
        if len(pos) < 4:
            pos = np.abs(diff) + 1e-3
        med = float(np.median(pos))
        leader = 0.75 * pos + 0.25 * med
        for i, q in enumerate(q_arr):
            struct[i, j] = float(np.mean(leader ** q)) ** (1.0 / q)
    log_s = np.log2(s_arr)
    hurst_raw = np.array([float(np.polyfit(log_s, np.log2(np.maximum(struct[i], 1e-30)), 1)[0]) for i in range(len(q_arr))])
    hurst_q = np.clip(hurst_raw + 0.5, 0.05, 1.95)
    zeta = q_arr * (hurst_q - 0.5)
    tau_q = q_arr * hurst_q - 1.0
    alpha_h = np.gradient(tau_q, q_arr)
    f_alpha = np.clip(q_arr * alpha_h - tau_q, 0.0, 1.05)
    idx_q2 = int(np.argmin(np.abs(q_arr - 2.0)))
    h_mono = float(hurst_q[idx_q2])
    width = float(np.max(alpha_h) - np.min(alpha_h))
    mid_a = float(alpha_h[np.argmax(f_alpha)])
    skew = float((np.max(alpha_h) - mid_a) - (mid_a - np.min(alpha_h)))
    return MultifractalSpectrumResult(
        q_orders=q_arr,
        zeta_q=zeta,
        hurst_q=hurst_q,
        tau_q=tau_q,
        alpha_holder=alpha_h,
        f_alpha=f_alpha,
        hurst_mono=h_mono,
        multifractal_width=width,
        asymmetry_skew=skew,
    )


def run_fractal_engine(
    t: np.ndarray,
    channel_data: dict[str, np.ndarray],
    relation_pairs: list[tuple[str, str]],
    window_width: float = 600.0,
    window_step: float = 120.0,
) -> FractalEngineReport:
    """
    Execute the end-to-end Multiscale & Multifractal Relational Engine.
    """
    t_arr = np.asarray(t, dtype=np.float64).ravel()
    names = tuple(channel_data.keys())
    specs = tuple(ChannelSpec(nm, ONE) for nm in names)
    clean_data = {nm: np.nan_to_num(np.asarray(v, dtype=np.float64).ravel(), nan=0.0) for nm, v in channel_data.items()}
    st = Stream("fractal_stream", "clk", t_arr, specs, clean_data, SECOND)
    haar_exp: dict[str, float] = {}
    higuchi_dim: dict[str, float] = {}
    mf_widths: dict[str, float] = {}
    v_series_list: list[dict[str, object]] = []
    v_series_map: dict[str, dict[str, object]] = {}
    for nm in names:
        x_v = clean_data[nm]
        haar_exp[nm] = float(haar_exponent(x_v, SCALES))
        higuchi_dim[nm] = higuchi_fractal_dimension(x_v, k_max=8)
        mf_widths[nm] = multifractal_spectrum(x_v, SCALES).multifractal_width
        vs = variance_scale_series(st, nm, width=window_width, step=window_step, scales=SCALES, delta_min=0.25)
        v_series_list.append(vs)
        v_series_map[nm] = vs
    scale_net = variance_scale_network(v_series_list)
    couplings: dict[str, dict[str, object]] = {}
    u_edges, v_edges = [], []
    name_to_idx = {nm: idx for idx, nm in enumerate(names)}
    for src, dst in relation_pairs:
        if src in v_series_map and dst in v_series_map:
            rel = DynamicLinearRelation(src=src, dst=dst, sigma=1.0, width=window_width, step=window_step, delta_min=0.25).run(st)
            couplings[f"{src}->{dst}"] = couple(v_series_map[dst], rel, tol_s=window_step * 2.0)
            u_edges.append(name_to_idx[src])
            v_edges.append(name_to_idx[dst])
    lead_x = clean_data[names[0]]
    thr = float(np.mean(lead_x) + 1.0 * np.std(lead_x))
    burst_idx = np.where(lead_x > thr)[0]
    ev_set = EventSet("bursts", "clk", burst_idx.astype(np.int64), tick_s=1.0)
    cs = count_scaling(ev_set, width=max(window_width, 60.0), step=max(window_step, 30.0), deltas=(1.0, 2.0, 4.0, 8.0, 16.0))
    rn = LG.from_edges(len(names), np.asarray(u_edges, dtype=np.int64), np.asarray(v_edges, dtype=np.int64))
    lg_iter = LG.iterate(rn, levels=3, cap=50_000)
    return FractalEngineReport(
        channels=names,
        scales=SCALES,
        haar_exponents=haar_exp,
        higuchi_dimensions=higuchi_dim,
        multifractal_widths=mf_widths,
        scale_network=scale_net,
        scale_relation_couplings=couplings,
        event_count_scaling_beta=float(cs["beta_mean"]),
        linegraph_self_similarity=lg_iter,
    )
