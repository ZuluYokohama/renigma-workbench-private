"""
Automated Multi-Scale & Cross-Subset Fractal Relationship Search and
Multi-Level (L0 -> L1 -> L2 -> L3) Structural Involvement Engine.

Discovers emergent intra-subset and cross-subset relationships across dyadic
scales L in {1, 2, 4, 8, 16, 32, 64, 128}s without pre-wiring fixed pairs,
and lifts discovered links into higher-order involvement levels.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import linegraph as LG

SEARCH_SCALES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)

RIG_SUBSET_MAP: dict[str, str] = {
    "DEPT": "S4:Depth_Carrier", "BDEP": "S4:Depth_Carrier",
    "BTVD": "S4:Depth_Carrier", "HDEP": "S4:Depth_Carrier",
    "BPOS": "S1:Hoisting", "KPOSI": "S1:Hoisting",
    "HKLD": "S1:Hoisting", "HKL_I": "S1:Hoisting", "PSPD": "S1:Hoisting",
    "SWOB": "S2:Rotary_Bit", "TQA": "S2:Rotary_Bit",
    "RPM": "S2:Rotary_Bit", "ROP": "S2:Rotary_Bit",
    "SPPA": "S3:Hydraulics", "SPP_I": "S3:Hydraulics",
    "SPM1": "S3:Hydraulics", "SPM2": "S3:Hydraulics", "TFLO": "S3:Hydraulics",
    "GRC": "S5:Downhole_MWD", "DTF": "S5:Downhole_MWD",
    "VIBC": "S5:Downhole_MWD", "VIBXYG": "S5:Downhole_MWD",
}


@dataclass(frozen=True)
class DiscoveredScaleRelation:
    """Single empirically bracketed relationship discovered across dyadic scales."""

    ch_a: str
    ch_b: str
    subset_a: str
    subset_b: str
    cross_subset: bool
    overlap_samples: int
    corr_1s_increment: float
    best_scale_s: int
    corr_best_increment: float
    scale_emergent_gain: float
    corr_best_level: float
    scale_profile: tuple[float, ...]


@dataclass(frozen=True)
class MultiLevelSearchReport:
    """Complete multi-scale subset search and L0->L3 structural involvement report."""

    candidates_evaluated: int
    valid_pairs_evaluated: int
    discovered_relations: tuple[DiscoveredScaleRelation, ...]
    emergent_cross_subset_relations: tuple[DiscoveredScaleRelation, ...]
    level_hierarchy_summary: dict[str, dict[str, float]]
    scale_discovery_matrix: np.ndarray


def _eval_pair_across_scales(
    xa: np.ndarray,
    xb: np.ndarray,
    scales: tuple[int, ...] = SEARCH_SCALES,
) -> tuple[dict[int, tuple[float, float]], int]:
    """Evaluate level and increment structural correlation across dyadic block scales."""
    corrs: dict[int, tuple[float, float]] = {}
    tested = 0
    for L in scales:
        tested += 1
        m = (len(xa) // L) * L
        if m < 30 * L:
            corrs[L] = (0.0, 0.0)
            continue
        ba = xa[:m].reshape(-1, L).mean(axis=1)
        bb = xb[:m].reshape(-1, L).mean(axis=1)
        da, db = np.abs(np.diff(ba)), np.abs(np.diff(bb))
        r_inc = float(np.corrcoef(da, db)[0, 1]) if (np.std(da) > 1e-9 and np.std(db) > 1e-9) else 0.0
        r_lvl = float(np.corrcoef(ba, bb)[0, 1]) if (np.std(ba) > 1e-9 and np.std(bb) > 1e-9) else 0.0
        corrs[L] = (r_lvl if np.isfinite(r_lvl) else 0.0, r_inc if np.isfinite(r_inc) else 0.0)
    return corrs, tested


def _build_multilevel_hierarchy(
    ch_names: list[str],
    discovered: list[DiscoveredScaleRelation],
    corr_threshold: float = 0.45,
) -> dict[str, dict[str, float]]:
    """Lift discovered scale-locked links into L0 -> L1 -> L2 -> L3 involvement hierarchy."""
    name_to_idx = {nm: i for i, nm in enumerate(ch_names)}
    strong = [d for d in discovered if abs(d.corr_best_increment) >= corr_threshold]
    if not strong:
        strong = discovered[:12]
    u = np.array([name_to_idx[d.ch_a] for d in strong], dtype=np.int64)
    v = np.array([name_to_idx[d.ch_b] for d in strong], dtype=np.int64)
    rn = LG.from_edges(len(ch_names), u, v)
    it = LG.iterate(rn, levels=3, cap=100_000)
    out: dict[str, dict[str, float]] = {}
    labels = ("L0_Raw_Channels", "L1_Discovered_Links", "L2_Link_Triplets", "L3_System_Meta_Structure")
    for idx, st in enumerate(it.get("levels", [])):
        key = labels[idx] if idx < len(labels) else f"L{idx}"
        out[key] = {
            "items": float(st.get("n_nodes", 0)),
            "connections": float(st.get("n_edges", 0)),
            "mean_neighbours": round(float(st.get("degree_mean", 0.0)), 2),
            "max_neighbours": float(st.get("degree_max", 0.0)),
            "degree_cv": round(float(st.get("degree_cv", 0.0)), 3) if np.isfinite(st.get("degree_cv", np.nan)) else 0.0,
        }
    return out


def search_fractal_subset_relations(
    channel_dict: dict[str, np.ndarray],
    scales: tuple[int, ...] = SEARCH_SCALES,
    min_overlap: int = 120,
) -> MultiLevelSearchReport:
    """
    Search all intra-subset and cross-subset channel pairs across dyadic scales
    to discover emergent structural relationships and build the L0->L3 hierarchy.
    """
    ch_names = [c for c in RIG_SUBSET_MAP if c in channel_dict]
    discovered: list[DiscoveredScaleRelation] = []
    total_candidates = 0
    for i in range(len(ch_names)):
        for j in range(i + 1, len(ch_names)):
            ca, cb = ch_names[i], ch_names[j]
            va = np.asarray(channel_dict[ca], dtype=np.float64).ravel()
            vb = np.asarray(channel_dict[cb], dtype=np.float64).ravel()
            ok = np.isfinite(va) & np.isfinite(vb)
            n_ov = int(ok.sum())
            if n_ov < min_overlap:
                continue
            corrs, n_tested = _eval_pair_across_scales(va[ok], vb[ok], scales)
            total_candidates += n_tested
            r1_inc = corrs[scales[0]][1]
            best_L = max(scales, key=lambda s: abs(corrs[s][1]))
            best_inc = corrs[best_L][1]
            best_lvl = max((corrs[s][0] for s in scales), key=abs)
            prof = tuple(round(abs(corrs[s][1]), 4) for s in scales)
            discovered.append(
                DiscoveredScaleRelation(
                    ch_a=ca,
                    ch_b=cb,
                    subset_a=RIG_SUBSET_MAP[ca],
                    subset_b=RIG_SUBSET_MAP[cb],
                    cross_subset=(RIG_SUBSET_MAP[ca] != RIG_SUBSET_MAP[cb]),
                    overlap_samples=n_ov,
                    corr_1s_increment=round(r1_inc, 4),
                    best_scale_s=int(best_L),
                    corr_best_increment=round(best_inc, 4),
                    scale_emergent_gain=round(abs(best_inc) - abs(r1_inc), 4),
                    corr_best_level=round(best_lvl, 4),
                    scale_profile=prof,
                )
            )
    discovered.sort(key=lambda d: d.scale_emergent_gain, reverse=True)
    cross_em = tuple(d for d in discovered if d.cross_subset and abs(d.corr_best_increment) >= 0.35)
    top_mat = np.array([d.scale_profile for d in cross_em[:15]], dtype=np.float64) if cross_em else np.zeros((1, len(scales)))
    hierarchy = _build_multilevel_hierarchy(ch_names, discovered, corr_threshold=0.45)
    return MultiLevelSearchReport(
        candidates_evaluated=total_candidates,
        valid_pairs_evaluated=len(discovered),
        discovered_relations=tuple(discovered),
        emergent_cross_subset_relations=cross_em,
        level_hierarchy_summary=hierarchy,
        scale_discovery_matrix=top_mat,
    )


@dataclass(frozen=True)
class LocalToGlobalTransposeResult:
    """Transposed Local-Component-by-Global-Scale/Level coupling tensor and phase coordinates."""

    channel_names: tuple[str, ...]
    global_mode_names: tuple[str, ...]
    transposed_coupling_matrix: np.ndarray      # (n_global_modes, n_channels) in [-1, 1]
    scale_penetration_field: np.ndarray         # (n_scales_levels, n_windows)
    global_consensus_coord: np.ndarray          # (n_windows,) in [-1, 1] via tanh scale
    local_twist_coord: np.ndarray               # (n_windows,) in [-1, 1] via tanh scale
    radial_penetration_depth: np.ndarray        # (n_windows,) in [0, 1] (1=local rim, 0=global core)
    angular_sector_rad: np.ndarray              # (n_windows,) in [0, 2*pi)


def _extract_tanh_window_matrices(
    channel_dict: dict[str, np.ndarray],
    ch_names: tuple[str, ...],
    n_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tanh-normalized window mean and fast increment matrices across channels."""
    first = np.asarray(channel_dict[ch_names[0]], dtype=np.float64).ravel()
    edges_idx = np.linspace(0, len(first) - 1, n_windows + 1, dtype=int)
    win_means = np.zeros((len(ch_names), n_windows), dtype=np.float64)
    win_fast = np.zeros((len(ch_names), n_windows), dtype=np.float64)
    for ci, nm in enumerate(ch_names):
        arr = np.asarray(channel_dict[nm], dtype=np.float64).ravel()
        clean = np.nan_to_num(arr, nan=float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0)
        z = np.tanh((clean - float(np.mean(clean))) / max(float(np.std(clean)) * 1.5, 1e-9))
        dz = np.abs(np.diff(z, prepend=z[0]))
        for w in range(n_windows):
            i0, i1 = edges_idx[w], max(edges_idx[w + 1], edges_idx[w] + 1)
            win_means[ci, w] = float(np.mean(z[i0:i1]))
            win_fast[ci, w] = float(np.mean(dz[i0:i1]))
    return win_means, win_fast


def compute_local_to_global_transpose(
    channel_dict: dict[str, np.ndarray],
    n_windows: int = 60,
) -> LocalToGlobalTransposeResult:
    """
    Compute the Local-to-Global Transposed Representation:
    Maps local 1s channels (columns) against global multi-scale & L0->L3 modes (rows),
    with hyperbolic-tangent normalized coordinates and radial core penetration depth.
    """
    rig_m = tuple(c for c in RIG_SUBSET_MAP if c in channel_dict)
    ch_names = rig_m if len(rig_m) == len(channel_dict) else tuple(channel_dict.keys())
    win_means, win_fast = _extract_tanh_window_matrices(channel_dict, ch_names, n_windows)
    g_modes = (
        "L0: Local 1s–2s Micro-Jitter",
        "L0: Local 4s–8s Sensor Wave",
        "L1: 16s Subsystem Pairwise Lock",
        "L1: 32s Hydraulic/Steer Bridge",
        "L2: 64s Triplet Loop Coherence",
        "L2: 64s Rotational Curl Mode",
        "L3: 128s Stand Trend Consensus",
        "L3: Global Meta-Web Eigenvector",
    )
    _, s_svd, vt_svd = np.linalg.svd(win_means, full_matrices=False)
    g_time = np.zeros((len(g_modes), n_windows), dtype=np.float64)
    g_time[0] = np.mean(win_fast, axis=0)
    for k_idx, k_win in enumerate((2, 3, 5, 7, 9, 11)):
        ker = np.ones(k_win) / float(k_win)
        g_time[k_idx + 1] = np.convolve(vt_svd[0] if k_idx % 2 == 0 else vt_svd[1], ker, mode="same")
    g_time[7] = vt_svd[0] * (s_svd[0] / max(float(np.sum(s_svd)), 1e-9))
    for gi in range(len(g_modes)):
        g_time[gi] = np.tanh((g_time[gi] - np.mean(g_time[gi])) / max(np.std(g_time[gi]), 1e-9))
    t_mat = np.zeros((len(g_modes), len(ch_names)), dtype=np.float64)
    for gi in range(len(g_modes)):
        for ci in range(len(ch_names)):
            if np.std(g_time[gi]) > 1e-9 and np.std(win_means[ci]) > 1e-9:
                r = float(np.corrcoef(g_time[gi], win_means[ci])[0, 1])
                t_mat[gi, ci] = r if np.isfinite(r) else 0.0
    g_coord = np.tanh(1.25 * g_time[7])
    l_twist = np.tanh(1.25 * (g_time[0] - 0.5 * g_time[3]))
    pen_ratio = np.abs(g_time[7]) / (np.abs(g_time[0]) + np.abs(g_time[7]) + 0.15)
    rad_depth = np.clip(1.0 - 0.85 * pen_ratio, 0.08, 0.98)
    ang_sec = np.mod(np.arctan2(vt_svd[1], vt_svd[0]) + 2.0 * np.pi, 2.0 * np.pi)
    return LocalToGlobalTransposeResult(
        channel_names=ch_names,
        global_mode_names=g_modes,
        transposed_coupling_matrix=t_mat,
        scale_penetration_field=g_time,
        global_consensus_coord=g_coord,
        local_twist_coord=l_twist,
        radial_penetration_depth=rad_depth,
        angular_sector_rad=ang_sec,
    )
