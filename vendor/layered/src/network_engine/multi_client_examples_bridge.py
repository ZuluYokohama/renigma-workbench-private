"""
Multi-Client Examples Bridge (EOG H&P 379, Anadarko PD 566, Chevron Wolfcamp):
  1. 200+ Channel Pason LAS Ingestion, Pre-Spud Depth-Reset Isolation & DQ1 Screening
  2. Sub-Tick Min/Max Dynamic Range Extraction (HL-MHKL, SPP-MPRS, DIFP-DFPMN, TOR-MTOR, RPM-MRPM, WOB-MWOB)
  3. Simultaneous Time-Depth-Survey (INCL, AZ, MTF, GTF, GDEP, PLAD) Quaternion Dogleg & BHA Offset Analysis
  4. Global-to-Local-and-Back-Again Bidirectional Scale & Variance Mapping Across the
     Planck-to-Unitary Window (PLANCK_TIME_S -> Sub-Tick Min/Max -> L0..L3 -> Unitary [0, 1]).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .stream import PLANCK_TIME_S
from .fast_kernels import parallel_quaternion_scan
from .fractal_relationship_search import compute_local_to_global_transpose


MERIT_CHANNEL_GROUPS: dict[str, tuple[str, ...]] = {
    "S1_Hoisting_MinMax": ("DEPT", "HL", "dHL_sub"),
    "S2_Rotary_Torque_MinMax": ("WOB", "dWOB_sub", "TOR", "dTOR_sub", "RPM", "dRPM_sub", "BR_BitRPM", "OBR_ROP"),
    "S3_Hydraulics_Diff_MinMax": ("SPP", "dSPP_sub", "DIFP", "dDIFP_sub", "TPO_Flow"),
    "S4_Survey_3D_Toolface": ("INCL", "AZ"),
    "S5_Formation_Gas_PVT": ("GAMB", "PGAS", "VTGL"),
}


@dataclass(frozen=True)
class MultiClientWellSummary:
    """Empirical summary of a parsed multi-client Pason/CWLS LAS dataset."""

    client_tag: str
    well_name: str
    rig_name: str
    api_number: str
    total_rows: int
    total_columns: int
    active_columns: int
    dead_sentinel_columns: int
    pre_spud_carryover_rows: int
    on_bottom_drilling_rows: int
    rotary_drilling_rows: int
    sliding_motor_rows: int
    active_depth_min_ft: float
    active_depth_max_ft: float
    inclination_max_deg: float
    bha_gamma_offset_ft: float
    annular_lag_offset_ft: float
    full_stick_slip_stall_ticks: int
    peak_torque_snap_depth_ft: float
    peak_diff_surge_depth_ft: float
    peak_gas_trace_depth_ft: float
    peak_overpull_depth_ft: float


@dataclass(frozen=True)
class PlanckToUnitaryBidirectionalMap:
    """
    Bidirectional Global <-> Local scale and variance map across the
    Planck-to-Unitary window continuum (u in [0, 1]).
    """

    client_tag: str
    planck_quantum_s: float
    unitary_grid: np.ndarray                    # (n_bins,) in [0, 1]
    depth_at_unitary: np.ndarray                # (n_bins,) in feet
    scale_tier_names: tuple[str, ...]
    bottom_up_local_to_global_var: np.ndarray   # (5_tiers, n_bins)
    top_down_global_to_local_resid: np.ndarray  # (5_tiers, n_bins)
    subtick_minmax_dominance_ratio: np.ndarray  # (n_bins,)
    survey_quaternion_trajectory: np.ndarray    # (n_bins, 4)
    dogleg_severity_deg100ft: np.ndarray        # (n_bins,)
    transposed_coupling_matrix: np.ndarray      # (8, 21)
    channel_names: tuple[str, ...]


def _load_las_headers_and_array(las_path: str | Path) -> tuple[dict[str, str], list[str], np.ndarray]:
    """Read CWLS LAS 2.0 ~Well metadata, ~A column headers, and numeric matrix."""
    with open(las_path, "r", errors="replace") as f:
        lines = f.readlines()
    well_meta: dict[str, str] = {}
    col_names: list[str] = []
    data_idx = 0
    in_well = False
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("~"):
            in_well = s.upper().startswith("~W")
            if s.upper().startswith("~A"):
                col_names = s.split()[1:]
                data_idx = i + 1
                break
            continue
        if in_well and s and not s.startswith("#") and ":" in s:
            left = s.split(":", 1)[0]
            mnem = left.split(".")[0].strip()
            val = " ".join(left.split(".")[1].split()[1:]) if "." in left else ""
            well_meta[mnem] = val.strip()
    raw = np.loadtxt(lines[data_idx:], dtype=np.float64)
    clean = np.where(np.isclose(raw, -999.25, atol=1e-2), np.nan, raw)
    return well_meta, col_names, clean


def _build_merit_channel_dict(clean: np.ndarray, idx: dict[str, int], m: np.ndarray) -> dict[str, np.ndarray]:
    """Extract the 21 standardized channels of merit including sub-tick Min/Max spreads."""
    return {
        "DEPT": clean[m, idx["DEPT"]],
        "HL": clean[m, idx["HL"]],
        "dHL_sub": np.clip(clean[m, idx["HL"]] - clean[m, idx["MHKL"]], 0.0, 100.0),
        "SPP": clean[m, idx["SPP"]],
        "dSPP_sub": np.clip(clean[m, idx["SPP"]] - clean[m, idx["MPRS"]], 0.0, 2500.0),
        "DIFP": np.clip(clean[m, idx["DIFP"]], -500.0, 3500.0),
        "dDIFP_sub": np.clip(clean[m, idx["DIFP"]] - clean[m, idx["DFPMN"]], 0.0, 2500.0),
        "WOB": np.clip(clean[m, idx["WOB"]], 0.0, 150.0),
        "dWOB_sub": np.clip(clean[m, idx["WOB"]] - clean[m, idx["MWOB"]], 0.0, 80.0),
        "TOR": np.clip(clean[m, idx["TOR"]], 0.0, 45.0),
        "dTOR_sub": np.clip(clean[m, idx["TOR"]] - clean[m, idx["MTOR"]], 0.0, 35.0),
        "RPM": clean[m, idx["RPM"]],
        "dRPM_sub": np.clip(clean[m, idx["RPM"]] - clean[m, idx["MRPM"]], 0.0, 150.0),
        "BR_BitRPM": clean[m, idx["BR"]],
        "OBR_ROP": np.clip(clean[m, idx["OBR"]], 0.0, 600.0),
        "TPO_Flow": clean[m, idx["TPO"]],
        "INCL": np.where((clean[m, idx["INCL"]] >= 0) & (clean[m, idx["INCL"]] <= 95), clean[m, idx["INCL"]], np.nan),
        "AZ": np.where((clean[m, idx["AZ"]] >= 0) & (clean[m, idx["AZ"]] <= 360), clean[m, idx["AZ"]], np.nan),
        "GAMB": np.where((clean[m, idx["GAMB"]] >= 0) & (clean[m, idx["GAMB"]] <= 500), clean[m, idx["GAMB"]], np.nan),
        "PGAS": np.clip(clean[m, idx["PGAS"]], 0.0, 100.0),
        "VTGL": np.clip(clean[m, idx["VTGL"]], -100.0, 100.0),
    }


def analyze_pason_client_las(
    las_path: str | Path,
    client_tag: str,
    n_unitary_bins: int = 64,
) -> tuple[MultiClientWellSummary, PlanckToUnitaryBidirectionalMap]:
    """
    Parse a Pason multi-client LAS file, isolate pre-spud carryover & telemetry spikes,
    extract sub-tick Min/Max spreads & 3D survey doglegs, and build the bidirectional
    Planck-to-Unitary scale and variance map.
    """
    meta, cols, clean = _load_las_headers_and_array(las_path)
    idx = {nm: j for j, nm in enumerate(cols)}
    valid_col_counts = np.sum(np.isfinite(clean), axis=0)
    n_act = int(np.sum(valid_col_counts > 0))
    dept_all = clean[:, idx["DEPT"]]
    m_active = np.isfinite(dept_all) & (dept_all < 15000.0)
    pre_spud = int(np.sum(~m_active))
    ch = _build_merit_channel_dict(clean, idx, m_active)
    on_btm = (ch["WOB"] > 2.0) & (ch["SPP"] > 400.0) & (ch["OBR_ROP"] > 1.0)
    rot_m = on_btm & (ch["RPM"] >= 15.0)
    sld_m = on_btm & (ch["RPM"] < 15.0) & (clean[m_active, idx["MTRPM"]] > 80.0)
    stalls = int(np.sum(rot_m & (ch["RPM"] > 30.0) & (clean[m_active, idx["MRPM"]] < 2.0)))
    gdep = clean[m_active, idx["GDEP"]]
    plad = clean[m_active, idx["PLAD"]]
    g_ok = on_btm & np.isfinite(gdep) & (gdep > 100.0) & (gdep < 25000.0)
    g_off = float(np.median((ch["DEPT"] - gdep)[g_ok])) if np.any(g_ok) else 0.0
    l_off = float(np.median((ch["DEPT"] - plad)[on_btm & np.isfinite(plad)]))
    i_tor = int(np.nanargmax(np.where(on_btm, ch["dTOR_sub"], 0.0)))
    i_dif = int(np.nanargmax(np.where(on_btm, ch["dDIFP_sub"], 0.0)))
    i_gas = int(np.nanargmax(np.nan_to_num(ch["PGAS"], nan=0.0)))
    ovrp = np.where(np.isfinite(clean[m_active, idx["OVRP"]]) & (clean[m_active, idx["OVRP"]] < 200.0), clean[m_active, idx["OVRP"]], 0.0)
    i_ovp = int(np.argmax(ovrp))
    summary = MultiClientWellSummary(
        client_tag=client_tag,
        well_name=meta.get("WELL", client_tag),
        rig_name=meta.get("RIG", "Unknown_Rig"),
        api_number=meta.get("API", "Unknown_API"),
        total_rows=int(clean.shape[0]),
        total_columns=len(cols),
        active_columns=n_act,
        dead_sentinel_columns=len(cols) - n_act,
        pre_spud_carryover_rows=pre_spud,
        on_bottom_drilling_rows=int(on_btm.sum()),
        rotary_drilling_rows=int(rot_m.sum()),
        sliding_motor_rows=int(sld_m.sum()),
        active_depth_min_ft=round(float(np.nanmin(ch["DEPT"])), 2),
        active_depth_max_ft=round(float(np.nanmax(ch["DEPT"])), 2),
        inclination_max_deg=round(float(np.nanmax(ch["INCL"])), 2),
        bha_gamma_offset_ft=round(g_off, 2),
        annular_lag_offset_ft=round(l_off, 2),
        full_stick_slip_stall_ticks=stalls,
        peak_torque_snap_depth_ft=round(float(ch["DEPT"][i_tor]), 1),
        peak_diff_surge_depth_ft=round(float(ch["DEPT"][i_dif]), 1),
        peak_gas_trace_depth_ft=round(float(ch["DEPT"][i_gas]), 1),
        peak_overpull_depth_ft=round(float(ch["DEPT"][i_ovp]), 1),
    )
    bmap = _compute_planck_unitary_map(client_tag, ch, n_unitary_bins)
    return summary, bmap


def _compute_planck_unitary_map(
    client_tag: str,
    ch: dict[str, np.ndarray],
    n_bins: int,
) -> PlanckToUnitaryBidirectionalMap:
    """Compute the Planck-to-Unitary bidirectional variance map and 4D survey quaternion scan."""
    ltg = compute_local_to_global_transpose(ch, n_windows=n_bins)
    u_grid = np.linspace(0.0, 1.0, n_bins)
    d_grid = np.linspace(float(np.nanmin(ch["DEPT"])), float(np.nanmax(ch["DEPT"])), n_bins)
    edges = np.linspace(0, len(ch["DEPT"]) - 1, n_bins + 1, dtype=int)
    sub_ratio = np.zeros(n_bins, dtype=np.float64)
    inc_b = np.zeros(n_bins, dtype=np.float64)
    az_b = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        i0, i1 = edges[b], max(edges[b + 1], edges[b] + 1)
        tor_s = np.nanmean(ch["dTOR_sub"][i0:i1]) / max(np.nanmean(ch["TOR"][i0:i1]) + 1.0, 1.0)
        spp_s = np.nanmean(ch["dSPP_sub"][i0:i1]) / max(np.nanmean(ch["SPP"][i0:i1]) + 10.0, 10.0)
        sub_ratio[b] = float(np.tanh(1.8 * (tor_s + 2.5 * spp_s)))
        inc_seg = ch["INCL"][i0:i1]
        az_seg = ch["AZ"][i0:i1]
        inc_b[b] = float(np.nanmedian(inc_seg)) if np.isfinite(inc_seg).any() else (inc_b[b - 1] if b > 0 else 1.0)
        az_b[b] = float(np.nanmedian(az_seg)) if np.isfinite(az_seg).any() else (az_b[b - 1] if b > 0 else 180.0)
    d_inc = np.deg2rad(np.gradient(inc_b))
    d_az = np.deg2rad(np.gradient(az_b))
    rot_vecs = np.column_stack([d_inc, d_az * np.sin(np.deg2rad(inc_b)), d_az * np.cos(np.deg2rad(inc_b))])
    from .manifold import qexp_rotvec
    q_steps = np.vstack([qexp_rotvec(rv) for rv in rot_vecs])
    q_traj = parallel_quaternion_scan(q_steps)
    ds_ft = np.maximum(np.abs(np.gradient(d_grid)), 10.0)
    dls = np.rad2deg(np.hypot(d_inc, d_az * np.sin(np.deg2rad(inc_b)))) * (100.0 / ds_ft)
    tiers = (
        "Tier -1: Planck/Sub-Tick Min-Max Spread (<1s)",
        "Tier 0: Local Tick Wave L0 (10s-20s)",
        "Tier 1: Subsystem Pairwise Bridge L1 (40s-160s)",
        "Tier 2: Triplet Curl Loop L2 (320s-640s)",
        "Tier 3: Unitary Wellbore Consensus L3 (u in [0,1])",
    )
    bot_up = np.vstack([
        sub_ratio,
        ltg.scale_penetration_field[0],
        ltg.scale_penetration_field[2],
        ltg.scale_penetration_field[5],
        ltg.scale_penetration_field[7],
    ])
    g_ref = ltg.scale_penetration_field[7]
    top_down = np.vstack([np.tanh(bot_up[k] - 0.65 * g_ref) for k in range(5)])
    return PlanckToUnitaryBidirectionalMap(
        client_tag=client_tag,
        planck_quantum_s=PLANCK_TIME_S,
        unitary_grid=u_grid,
        depth_at_unitary=d_grid,
        scale_tier_names=tiers,
        bottom_up_local_to_global_var=bot_up,
        top_down_global_to_local_resid=top_down,
        subtick_minmax_dominance_ratio=sub_ratio,
        survey_quaternion_trajectory=q_traj,
        dogleg_severity_deg100ft=np.clip(dls, 0.0, 18.0),
        transposed_coupling_matrix=ltg.transposed_coupling_matrix,
        channel_names=ltg.channel_names,
    )


def compare_cross_client_invariants(
    map_a: PlanckToUnitaryBidirectionalMap,
    map_b: PlanckToUnitaryBidirectionalMap,
) -> dict[str, float]:
    """Compare singular value spectra and L0/L3 channel roles across two distinct clients."""
    _, s_a, _ = np.linalg.svd(map_a.transposed_coupling_matrix, full_matrices=False)
    _, s_b, _ = np.linalg.svd(map_b.transposed_coupling_matrix, full_matrices=False)
    cos_sim = float(np.dot(s_a, s_b) / max(np.linalg.norm(s_a) * np.linalg.norm(s_b), 1e-9))
    l3_a = np.abs(map_a.transposed_coupling_matrix[7])
    l3_b = np.abs(map_b.transposed_coupling_matrix[7])
    l3_corr = float(np.corrcoef(l3_a, l3_b)[0, 1])
    return {
        "spectral_cosine_similarity": round(cos_sim, 4),
        "l3_global_role_correlation": round(l3_corr, 4),
        "mean_subtick_dominance_a": round(float(np.mean(map_a.subtick_minmax_dominance_ratio)), 4),
        "mean_subtick_dominance_b": round(float(np.mean(map_b.subtick_minmax_dominance_ratio)), 4),
    }
