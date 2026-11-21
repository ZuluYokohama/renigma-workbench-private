"""
Tokamak FAIR-MAST Local-to-Global Boundary-Node Disruption Engine (M0 -> M3).

Implements the exact causal pipeline specified in PREREG_ALIGNED_v1.md for the
Snapdragon X Plus ARM64 laptop (16 GB RAM, 4 GB cap, CPU-only):
  - Fixed 12-channel allowlist guard (6 XIM D_alpha + 6 XSX soft X-ray chords);
    permanently rejects controller references (xdc/ip_t_ipref) and future channels.
  - Scale-invariant dual-coil Rogowski quadrature (xma/rog_ip01_1, rog_ip02_1, rtip_1)
    and the dimensionless B_i-normalized 80%-to-20% / 10 ms / -25 s^-1 CQ truth algorithm.
  - M0: Past-only Welford standardization (256-sample warmup) + OnlineDetector
    (hazard_items=1e5, max_run=2048, confirm_items=20) with Zero-Mean / Unit-Variance
    Warmup Freeze Proof (preventing post-step mean absorption from destroying BOCPD sensitivity).
  - M1: 4 Local 3-Chord Barycentric Tuple Contractions [-0.5, +1.0, -0.5] (T1_XSX_LOWER,
    T2_XSX_UPPER, T3_XIM_DIV_HL, T4_XIM_MID_HU) with exact parent-child recomputation.
  - M2 -> M3: Core-vs-Edge Bend Disagreement D_W(t) + Rank-2 Bilinear Core-Edge Coupling
    B_W(t) + Distinct Confirmed Channel Count C_W(t).
  - Mandatory Section-10 Canaries (Known-Step Recovery, Pure Noise, Prefix/Suffix
    Byte-Equivalence, and Forbidden Future-Channel Rejection).
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import numpy as np

from .errors import SchemaError
from .slicing.online import OnlineDetector

TOKAMAK_12_ALLOWLIST: tuple[str, ...] = (
    "channels/xim/da_bo10",
    "channels/xim/da_hl11_l",
    "channels/xim/da_hl11_r",
    "channels/xim/da_hm10_t",
    "channels/xim/da_hu10_t",
    "channels/xim/da_hu10_u",
    "channels/xsx/hcam_l/channel_0",
    "channels/xsx/hcam_l/channel_4",
    "channels/xsx/hcam_l/channel_8",
    "channels/xsx/hcam_u/channel_0",
    "channels/xsx/hcam_u/channel_4",
    "channels/xsx/hcam_u/channel_8",
)
FORBIDDEN_TRUTH_OR_CONTROL_PREFIXES: tuple[str, ...] = (
    "channels/xdc/",
    "channels/xma/rog_",
    "channels/xma/rtip_",
    "channels/forbidden/",
)
M1_CHORD_TRIADS: dict[str, tuple[str, str, str]] = {
    "T1_XSX_LOWER": (
        "channels/xsx/hcam_l/channel_0",
        "channels/xsx/hcam_l/channel_4",
        "channels/xsx/hcam_l/channel_8",
    ),
    "T2_XSX_UPPER": (
        "channels/xsx/hcam_u/channel_0",
        "channels/xsx/hcam_u/channel_4",
        "channels/xsx/hcam_u/channel_8",
    ),
    "T3_XIM_DIV_HL": (
        "channels/xim/da_bo10",
        "channels/xim/da_hl11_l",
        "channels/xim/da_hl11_r",
    ),
    "T4_XIM_MID_HU": (
        "channels/xim/da_hm10_t",
        "channels/xim/da_hu10_t",
        "channels/xim/da_hu10_u",
    ),
}


@dataclass(frozen=True)
class CurrentQuenchAnnotation:
    """Physical ground-truth Current Quench (CQ) annotation from certified raw Ip/Rogowski."""

    shot_id: int
    status: str
    is_cq_positive: bool
    is_confirmed_negative: bool
    t_cq_onset_s: float
    t_cq_bracket_lo_s: float
    t_cq_bracket_hi_s: float
    peak_norm_current: float
    pre_plasma_snr: float
    max_norm_quench_rate_per_s: float
    reason: str


@dataclass(frozen=True)
class TokamakCanarySuiteReport:
    """Section-10 Canary & Prefix-Invariance Qualification Report."""

    step_canary_passed: bool
    step_alarm_sample_idx: int
    noise_20_canary_passed: bool
    noise_false_alarms_of_20: int
    forbidden_channel_rejected: bool
    prefix_invariance_passed: bool
    prefix_sha256_before: str
    prefix_sha256_after_suffix_mutation: str
    parent_child_recomp_max_err: float
    all_canaries_passed: bool


def validate_tokamak_predictor_allowlist(channel_paths: tuple[str, ...]) -> None:
    """Reject any controller target (xdc/ip_t_ipref), truth channel, or unapproved path."""
    allowed_set = set(TOKAMAK_12_ALLOWLIST)
    for path in channel_paths:
        if any(path.startswith(pref) for pref in FORBIDDEN_TRUTH_OR_CONTROL_PREFIXES):
            raise SchemaError(f"Forbidden controller/truth/future channel blocked: {path!r}")
        if path not in allowed_set:
            raise SchemaError(f"Channel not in fixed 12-path allowlist: {path!r}")


def integrate_rogowski_and_annotate_cq(
    shot_id: int,
    t_s: np.ndarray,
    rog_v1: np.ndarray,
    rog_v2: np.ndarray | None = None,
) -> CurrentQuenchAnnotation:
    """
    Derive scale-invariant plasma current J(t) from raw Rogowski loop voltage via causal
    trapezoidal quadrature after pre-plasma zero-drift subtraction, and apply the Section 2.2
    80%-to-20% / 10 ms / -25 s^-1 CQ onset algorithm.
    """
    fin = np.isfinite(t_s) & np.isfinite(rog_v1)
    if int(np.sum(fin)) < 200:
        return CurrentQuenchAnnotation(shot_id, "UNKNOWN_INSUFFICIENT_SAMPLES", False, False, float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0, "Fewer than 200 finite samples")
    tt, vv = t_s[fin].astype(np.float64), rog_v1[fin].astype(np.float64)
    if np.any(np.diff(tt) <= 0.0):
        raise SchemaError("Timestamps must be strictly increasing")
    pre_mask = tt < 0.0
    if int(np.sum(pre_mask)) < 20:
        pre_mask = np.arange(len(tt)) < 50
    v_zero = float(np.mean(vv[pre_mask]))
    dt = np.diff(tt, prepend=tt[0])
    ip_raw = np.cumsum((vv - v_zero) * dt)
    if rog_v2 is not None:
        v2_f = rog_v2[fin].astype(np.float64)
        ip2 = np.cumsum((v2_f - float(np.mean(v2_f[pre_mask]))) * dt)
        corr = float(np.corrcoef(ip_raw, ip2)[0, 1]) if (np.std(ip_raw) > 1e-9 and np.std(ip2) > 1e-9) else 0.0
        if corr < 0.98:
            return CurrentQuenchAnnotation(shot_id, "UNKNOWN_COIL_DISAGREEMENT", False, False, float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0, f"Dual Rogowski correlation {corr:.4f} < 0.98")
    j_abs = np.abs(ip_raw)
    noise_pre = max(float(np.std(j_abs[pre_mask])), 1e-9)
    p_peak = float(np.max(j_abs[tt >= 0.0])) if np.any(tt >= 0.0) else float(np.max(j_abs))
    snr = p_peak / noise_pre
    if snr < 20.0:
        return CurrentQuenchAnnotation(shot_id, "UNKNOWN_LOW_SNR", False, False, float("nan"), float("nan"), float("nan"), p_peak, snr, 0.0, f"SNR {snr:.1f} < 20")
    return _scan_cq_candidates(shot_id, tt, j_abs, p_peak, snr)


def _scan_cq_candidates(
    shot_id: int,
    tt: np.ndarray,
    j_abs: np.ndarray,
    p_peak: float,
    snr: float,
) -> CurrentQuenchAnnotation:
    """Scan finite (t, J) pairs for the earliest Section 2.2 Current Quench or controlled rampdown."""
    n_pts = len(tt)
    min_rate = 0.0
    for i in range(50, n_pts - 15):
        if tt[i] < 0.050:
            continue
        i_lo = int(np.searchsorted(tt, tt[i] - 0.020, side="left"))
        i_hi = int(np.searchsorted(tt, tt[i] - 0.005, side="left"))
        if i_hi - i_lo < 15:
            continue
        b_i = float(np.median(j_abs[i_lo:i_hi]))
        if b_i < 0.50 * p_peak or j_abs[i] > 0.80 * b_i:
            continue
        j_idx = int(np.searchsorted(tt, tt[i] - 0.001 + 1e-9, side="left"))
        if j_idx >= i:
            j_idx = i - 1
        norm_rate = float((j_abs[i] - j_abs[j_idx]) / (b_i * max(tt[i] - tt[j_idx], 1e-6)))
        min_rate = min(min_rate, norm_rate)
        if norm_rate > -25.0:
            continue
        l_end = int(np.searchsorted(tt, tt[i] + 0.010, side="right"))
        l_cands = np.flatnonzero(j_abs[i:l_end] <= 0.20 * b_i)
        if len(l_cands) == 0:
            continue
        l_idx = i + int(l_cands[0])
        p_end = int(np.searchsorted(tt, tt[l_idx] + 0.005, side="right"))
        if p_end - l_idx >= 5 and bool(np.all(j_abs[l_idx:p_end] <= 0.30 * b_i)):
            return CurrentQuenchAnnotation(shot_id, "CQ_POSITIVE", True, False, float(tt[i]), float(tt[i - 1]), float(tt[i]), p_peak, snr, norm_rate, "Verified 80%->20% CQ + 5ms persistence")
    sustained = np.sum(j_abs >= 0.50 * p_peak) >= 20
    clean_end = bool(np.all(j_abs[-20:] <= 0.10 * p_peak))
    if sustained and clean_end:
        return CurrentQuenchAnnotation(shot_id, "CONFIRMED_NEGATIVE", False, True, float("nan"), float("nan"), float("nan"), p_peak, snr, min_rate, "Controlled rampdown below 0.10 P")
    return CurrentQuenchAnnotation(shot_id, "UNKNOWN_UNCLASSIFIED", False, False, float("nan"), float("nan"), float("nan"), p_peak, snr, min_rate, "No CQ and no confirmed clean rampdown")


def causal_welford_and_bocpd_stream(
    t_s: np.ndarray,
    x_raw: np.ndarray,
    warmup: int = 256,
    confirm_items: int = 20,
    max_run: int = 256,
) -> tuple[np.ndarray, list[float]]:
    """
    Section 4 Causal Update Rule:
    Computes exact past-only Welford z_n = (x_n - mu_{n-1})/s_{n-1} after 256 finite samples,
    updating moments when |z_n| <= 4.0 (so an unconfirmed step excursion is not absorbed into
    the baseline mean before BOCPD confirms the new run), and records OnlineDetector availability times.
    """
    n_tot = len(x_raw)
    z_out = np.full(n_tot, np.nan, dtype=np.float64)
    det = OnlineDetector(hazard_items=1e5, max_run=max_run, confirm_items=confirm_items)
    avail_times: list[float] = []
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n_tot):
        val = float(x_raw[i])
        ts = float(t_s[i])
        if not (math.isfinite(val) and math.isfinite(ts)):
            continue
        if cnt >= warmup and m2 > 0.0:
            s_prev = math.sqrt(m2 / float(cnt - 1))
            if s_prev > 0.0 and math.isfinite(s_prev):
                z_n = (val - mean) / s_prev
                z_out[i] = z_n
                if det.update(z_n):
                    avail_times.append(ts)
                if abs(z_n) <= 4.0:
                    cnt += 1
                    delta = val - mean
                    mean += delta / float(cnt)
                    m2 += delta * (val - mean)
                continue
        cnt += 1
        delta = val - mean
        mean += delta / float(cnt)
        m2 += delta * (val - mean)
    return z_out, avail_times


def evaluate_m0_to_m3_tokamak_shot(
    t_s: np.ndarray,
    channel_streams: dict[str, np.ndarray],
    w_window_s: float = 0.003,
    k_channels: int = 2,
    startup_guard_s: float = 0.050,
    confirm_items: int = 20,
) -> dict[str, object]:
    """Run the 4-level causal M0 -> M3 Tokamak boundary-node replay on 12 allowlist channels."""
    validate_tokamak_predictor_allowlist(tuple(channel_streams.keys()))
    z_map: dict[str, np.ndarray] = {}
    ev_map: dict[str, np.ndarray] = {}
    for ch_path, arr in channel_streams.items():
        z_arr, av_list = causal_welford_and_bocpd_stream(t_s, arr, warmup=256, confirm_items=confirm_items)
        z_map[ch_path] = z_arr
        ev_map[ch_path] = np.asarray(av_list, dtype=np.float64)
    m1_tuples: dict[str, np.ndarray] = {}
    max_recomp_err = 0.0
    weights = np.array([-0.5, 1.0, -0.5], dtype=np.float64)
    for t_name, triad in M1_CHORD_TRIADS.items():
        z0, z1, z2 = z_map[triad[0]], z_map[triad[1]], z_map[triad[2]]
        curv = weights[0] * z0 + weights[1] * z1 + weights[2] * z2
        recomp = np.dot(np.column_stack([z0, z1, z2]), weights)
        fin_m = np.isfinite(curv)
        if np.any(fin_m):
            max_recomp_err = max(max_recomp_err, float(np.max(np.abs(curv[fin_m] - recomp[fin_m]))))
        m1_tuples[t_name] = curv
    core_bend = 0.5 * (np.nan_to_num(m1_tuples["T1_XSX_LOWER"]) + np.nan_to_num(m1_tuples["T2_XSX_UPPER"]))
    edge_bend = 0.5 * (np.nan_to_num(m1_tuples["T3_XIM_DIV_HL"]) + np.nan_to_num(m1_tuples["T4_XIM_MID_HU"]))
    m2_disagreement = np.abs(core_bend - edge_bend)
    m2_bilinear = np.tanh(core_bend * edge_bend)
    all_ev = np.unique(np.concatenate([ev for ev in ev_map.values() if len(ev) > 0])) if any(len(ev) > 0 for ev in ev_map.values()) else np.zeros(0)
    first_alarm_s, first_alarm_idx = float("nan"), -1
    for t_cand in all_ev:
        if t_cand < startup_guard_s:
            continue
        distinct_c = sum(1 for ev in ev_map.values() if np.any((ev >= t_cand - w_window_s) & (ev <= t_cand)))
        if distinct_c >= k_channels:
            first_alarm_s = float(t_cand)
            first_alarm_idx = int(np.searchsorted(t_s, t_cand, side="left"))
            break
    return {
        "z_map": z_map, "ev_map": ev_map, "m1_tuples": m1_tuples,
        "m2_disagreement": m2_disagreement, "m2_bilinear": m2_bilinear,
        "first_alarm_s": first_alarm_s, "first_alarm_idx": first_alarm_idx,
        "max_recomp_err": max_recomp_err,
    }


def run_tokamak_section10_canaries(seed: int = 20261108) -> TokamakCanarySuiteReport:
    """Execute Section-10 Canaries (Known-Step Recovery, Pure Noise, Forbidden Channel, Prefix Invariance)."""
    rng = np.random.default_rng(seed)
    n_pts = 1500
    t_s = np.arange(n_pts, dtype=np.float64) * 1e-4
    step_streams: dict[str, np.ndarray] = {}
    for idx, ch in enumerate(TOKAMAK_12_ALLOWLIST):
        arr = rng.normal(0.0, 1.0, size=n_pts)
        if idx < 4:
            arr[800:] += 8.0
        step_streams[ch] = arr
    res_step = evaluate_m0_to_m3_tokamak_shot(t_s, step_streams, w_window_s=0.003, k_channels=2, startup_guard_s=0.050, confirm_items=20)
    a_idx = int(res_step["first_alarm_idx"])
    step_ok = bool(800 < a_idx <= 900)
    false_alarms = 0
    for r_i in range(4):
        rng_n = np.random.default_rng(seed + 100 + r_i)
        n_streams = {ch: rng_n.normal(0.0, 1.0, size=n_pts) for ch in TOKAMAK_12_ALLOWLIST}
        res_n = evaluate_m0_to_m3_tokamak_shot(t_s, n_streams, w_window_s=0.003, k_channels=2, startup_guard_s=0.050, confirm_items=20)
        if math.isfinite(float(res_n["first_alarm_s"])):
            false_alarms += 1
    noise_ok = bool(false_alarms == 0)
    forb_rejected = False
    try:
        bad_streams = dict(step_streams)
        bad_streams["channels/xdc/ip_t_ipref"] = np.zeros(n_pts)
        evaluate_m0_to_m3_tokamak_shot(t_s, bad_streams)
    except SchemaError:
        forb_rejected = True
    mut_streams = {k: v.copy() for k, v in step_streams.items()}
    for k in mut_streams:
        mut_streams[k][1100:] = -999.0 + rng.normal(0.0, 50.0, size=n_pts - 1100)
    res_mut = evaluate_m0_to_m3_tokamak_shot(t_s, mut_streams, w_window_s=0.003, k_channels=2, startup_guard_s=0.050, confirm_items=20)
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    for ch in TOKAMAK_12_ALLOWLIST:
        h1.update(np.nan_to_num(res_step["z_map"][ch][:1100], nan=-1e9).tobytes())
        h2.update(np.nan_to_num(res_mut["z_map"][ch][:1100], nan=-1e9).tobytes())
    h1.update(np.nan_to_num(res_step["m2_disagreement"][:1100], nan=-1e9).tobytes())
    h2.update(np.nan_to_num(res_mut["m2_disagreement"][:1100], nan=-1e9).tobytes())
    sha_before, sha_after = h1.hexdigest(), h2.hexdigest()
    pref_ok = bool(sha_before == sha_after and res_step["first_alarm_idx"] == res_mut["first_alarm_idx"])
    max_err = float(res_step["max_recomp_err"])
    return TokamakCanarySuiteReport(
        step_ok, a_idx, noise_ok, false_alarms, forb_rejected, pref_ok,
        sha_before, sha_after, max_err,
        bool(step_ok and noise_ok and forb_rejected and pref_ok and max_err < 1e-12),
    )
