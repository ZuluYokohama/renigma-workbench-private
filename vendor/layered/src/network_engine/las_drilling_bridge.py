"""
LAS 2.0/3.0 Drilling Mechanics & MWD Constituent Relational Decomposition Bridge.

Parses multi-rate rig-floor and downhole MWD logs (enforcing 'Missing is not zero'
on -999.25 sentinels), constructs multi-sheeted branched depth coverings, and
isolates connection make-up torque, reactive back-spin, and active-drilling
hydraulic/mechanical sheaf coboundary anomalies.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .fast_kernels import fast_prefix_window_ols, parallel_quaternion_scan
from .manifold import qexp_rotvec
from .subsurface_mpd_bridge import BranchedDepthSheet, build_wellbore_branched_covering


@dataclass(frozen=True)
class LASConstituentSummary:
    """Structured constituent decomposition of a drilling mechanics LAS time log."""

    well_name: str
    uwi: str
    sample_count: int
    duration_hours: float
    depth_min_ft: float
    depth_max_ft: float
    total_curves: int
    dead_sentinel_curves: tuple[str, ...]
    sparse_mwd_curves: tuple[str, ...]
    continuous_surface_curves: tuple[str, ...]
    rotary_drilling_seconds: int
    slide_drilling_seconds: int
    connection_flat_seconds: int
    reaming_trip_seconds: int
    backspin_seconds: int
    branched_sheet_count: int
    revisit_sheet_count: int
    median_pump_eff_gpm_per_spm: float
    median_mech_slope_ftlb_per_klbf: float
    terminal_quaternion: tuple[float, float, float, float]
    top_drilling_anomalies: tuple[dict[str, float], ...]


def _parse_las_header_and_matrix(las_path: str | Path) -> tuple[dict[str, str], list[str], np.ndarray]:
    """Read LAS 2.0 header metadata, curve mnemonics, and -999.25 sentinel-masked matrix."""
    p = Path(las_path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    meta: dict[str, str] = {"WELL": "UNKNOWN", "UWI": "UNKNOWN"}
    curves: list[str] = []
    in_curves = False
    data_start = 0
    for idx, raw_line in enumerate(lines):
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("~"):
            in_curves = s.upper().startswith("~CURVE")
            if s.upper().startswith("~ASCII"):
                data_start = idx + 1
                break
            continue
        if ":" in s and not in_curves:
            left, _ = s.split(":", 1)
            if "WELL." in left:
                meta["WELL"] = left.split("WELL.", 1)[1].strip()
            elif "UWI" in left and "." in left:
                meta["UWI"] = left.split(".", 1)[1].strip()
        elif in_curves and ":" in s:
            left, _ = s.split(":", 1)
            mnem = left.split(".", 1)[0].strip().replace(" ", "_")
            curves.append(mnem)
    mat = np.loadtxt(lines[data_start:], dtype=np.float64)
    clean = np.where(np.isclose(mat, -999.25, atol=1e-2), np.nan, mat)
    return meta, curves, clean


def _classify_curve_tiers(curves: list[str], clean: np.ndarray) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Partition LAS curves into dead (-999.25 only), sparse MWD (<50%), and continuous (>=50%)."""
    dead: list[str] = []
    sparse_mwd: list[str] = []
    cont: list[str] = []
    n_rows = max(clean.shape[0], 1)
    for j, name in enumerate(curves):
        cov = float(np.isfinite(clean[:, j]).sum()) / float(n_rows)
        if cov == 0.0:
            dead.append(name)
        elif cov < 0.50:
            sparse_mwd.append(name)
        else:
            cont.append(name)
    return tuple(dead), tuple(sparse_mwd), tuple(cont)


def _find_drilling_sheaf_anomalies(
    t_hr: np.ndarray,
    bdep: np.ndarray,
    sppa: np.ndarray,
    tflo: np.ndarray,
    swob: np.ndarray,
    tqa: np.ndarray,
) -> tuple[dict[str, float], ...]:
    """Identify top active-drilling hydraulic/mechanical relational decoupling events."""
    circ = np.nan_to_num(tflo, nan=0.0) > 300.0
    wob_on = np.nan_to_num(swob, nan=0.0) > 2.0
    drlg_idx = np.where(circ & wob_on)[0]
    if len(drlg_idx) < 10:
        return ()
    sppa_d, tflo_d = sppa[drlg_idx], tflo[drlg_idx]
    swob_d, tqa_d = swob[drlg_idx], tqa[drlg_idx]
    c_hyd = np.polyfit(tflo_d, sppa_d, 1)
    c_mech = np.polyfit(swob_d, tqa_d, 1)
    sppa_hat = np.polyval(c_hyd, tflo_d)
    tqa_hat = np.polyval(c_mech, swob_d)
    h_res = (sppa_d - sppa_hat) / max(float(np.std(sppa_d - sppa_hat)), 1.0)
    m_res = (tqa_d - tqa_hat) / max(float(np.std(tqa_d - tqa_hat)), 1.0)
    energy = 0.5 * (h_res * h_res + m_res * m_res)
    order = np.argsort(-energy)
    events: list[dict[str, float]] = []
    used_times: list[float] = []
    for k in order:
        ii = int(drlg_idx[k])
        th = float(t_hr[ii])
        if any(abs(th - ut) < 0.25 for ut in used_times):
            continue
        used_times.append(th)
        events.append({
            "t_hr": round(th, 2),
            "bdep_ft": round(float(bdep[ii]), 1),
            "sppa_psi": round(float(sppa[ii]), 0),
            "sppa_expected_psi": round(float(sppa_hat[k]), 0),
            "tflo_gpm": round(float(tflo[ii]), 0),
            "swob_klbf": round(float(swob[ii]), 1),
            "tqa_ftlb": round(float(tqa[ii]), 0),
            "tqa_expected_ftlb": round(float(tqa_hat[k]), 0),
            "sheaf_energy": round(float(energy[k]), 2),
        })
        if len(events) >= 5:
            break
    return tuple(events)


def analyze_las_drilling_log(
    las_path: str | Path,
    decimate_step: int = 10,
) -> LASConstituentSummary:
    """
    Parse and decompose a drilling mechanics LAS time log into constituent layers.
    """
    meta, curves, clean = _parse_las_header_and_matrix(las_path)
    dead, sparse_mwd, cont = _classify_curve_tiers(curves, clean)
    t_rel = clean[:, 0] - clean[0, 0]
    t_hr = t_rel / 3600.0
    bdep = clean[:, 2]
    swob = np.nan_to_num(clean[:, 11], nan=0.0)
    tqa = np.nan_to_num(clean[:, 13], nan=0.0)
    rpm = np.nan_to_num(clean[:, 15], nan=0.0)
    sppa = np.nan_to_num(clean[:, 16], nan=0.0)
    spm_tot = np.nan_to_num(clean[:, 18] + clean[:, 19], nan=0.0)
    tflo = np.nan_to_num(clean[:, 25], nan=0.0)
    step = max(int(decimate_step), 1)
    _, sheets = build_wellbore_branched_covering(t_rel[::step], bdep[::step], flat_tol=0.05)
    n_rev = sum(1 for s in sheets if s.revisit or s.direction == "decreasing")
    hole_env = np.maximum.accumulate(bdep)
    on_btm = (np.abs(bdep - hole_env) <= 0.5) & (tflo > 300.0) & (swob > 2.0)
    rot_s = int(np.sum(on_btm & (rpm >= 15.0)))
    slide_s = int(np.sum(on_btm & (rpm < 15.0) & (rpm >= -2.0)))
    conn_s = int(np.sum((np.abs(np.gradient(bdep, t_rel)) <= 0.001) & (tflo <= 100.0)))
    ream_s = int(np.sum((~on_btm) & (tflo > 300.0) & (np.abs(np.gradient(bdep, t_rel)) > 0.005)))
    backspin_s = int(np.sum(rpm < -1.0))
    rel_pump = fast_prefix_window_ols(t_rel, spm_tot, tflo, width=300.0, step=60.0)
    rel_mech = fast_prefix_window_ols(t_rel, swob, tqa, width=300.0, step=60.0)
    omega = np.column_stack([np.zeros(len(t_rel[::step])), np.zeros(len(t_rel[::step])), rpm[::step] * 0.001])
    q_scan = parallel_quaternion_scan(qexp_rotvec(omega))
    anomalies = _find_drilling_sheaf_anomalies(t_hr, bdep, sppa, tflo, swob, tqa)
    return LASConstituentSummary(
        well_name=meta["WELL"],
        uwi=meta["UWI"],
        sample_count=int(clean.shape[0]),
        duration_hours=round(float(t_hr[-1]), 2),
        depth_min_ft=round(float(np.nanmin(bdep)), 2),
        depth_max_ft=round(float(np.nanmax(bdep)), 2),
        total_curves=len(curves),
        dead_sentinel_curves=dead,
        sparse_mwd_curves=sparse_mwd,
        continuous_surface_curves=cont,
        rotary_drilling_seconds=rot_s,
        slide_drilling_seconds=slide_s,
        connection_flat_seconds=conn_s,
        reaming_trip_seconds=ream_s,
        backspin_seconds=backspin_s,
        branched_sheet_count=len(sheets),
        revisit_sheet_count=n_rev,
        median_pump_eff_gpm_per_spm=round(float(np.median(rel_pump.F)), 3),
        median_mech_slope_ftlb_per_klbf=round(float(np.median(rel_mech.F)), 1),
        terminal_quaternion=tuple(float(round(v, 4)) for v in q_scan[-1]),
        top_drilling_anomalies=anomalies,
    )
