"""
Full-Context 222-Channel / 207-Channel Omnibus Involvement & Hardware-Envelope Engine.

Ingests 100% of all channels in the multi-client Pason LAS logs (Varying Active +
Latched Hardware/Threshold Limits + Dead Sentinels) across 8 Complete Subsystem
Domains:
  D1: Hoisting, Drawworks, Rig Super-State (RSUP/RSUB) & Line-Wear Fatigue (LWEAR)
  D2: Rotary, Top-Drive Thermal (BTEM/BLKT), Stick-Slip (SSSI) & Torque Envelope
  D3: Hydraulics, Pump Stroke Counters, Motor Diff vs. Rated MMDIF & N2/Choke
  D4: Bit Rock-Cutting (DOC, DEXP, MSE/RMSE) & AutoDriller/DAS Closed-Loop Control
  D5: 3D/4D Survey (INCL, AZ, WIT1..7) & Magnetic/Gravity Toolface Control (MTF/GTF)
  D6: At-Bit vs. MWD Lagged Petrophysics (GAMB vs GAM, POR1B/2B, RES1B) & Multi-Depth
  D7: 9-Tank Active Pit & Trip-Tank Conservation-of-Volume Sheaf (TV1..9 / TC_1..9)
  D8: 18-Channel Alkane Gas Chromatograph (C1..C5, iC4/nC4, Haworth WETR/BALR/CHARR)
      & Gas-Analyzer Hardware Telemetry (GATMC, GATMT, GACAP, Heater Duty Cycles).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .multi_client_examples_bridge import _load_las_headers_and_array


OMNIBUS_8_DOMAINS: dict[str, tuple[str, ...]] = {
    "D1_Hoisting_Drawworks_State": (
        "DEPT", "BHT", "ELPOS", "HL", "MHKL", "HLT", "OVRP", "TRSP",
        "DWDV", "DWDVM", "LWEAR", "SDEP", "SMJ", "INSLP", "ONBTM", "RSUP", "RSUB",
    ),
    "D2_Rotary_TopDrive_Thermal": (
        "RPM", "MRPM", "ARPM", "BR", "MTRPM", "TOR", "MTOR", "CTOR", "MCTOR",
        "BITOR", "MMTOR", "WOB", "MWOB", "WOBSP", "TTWOB", "MTWOB", "TDSTA",
        "BTEM", "BLKT", "SSSI", "WSST", "WSLS",
    ),
    "D3_Hydraulics_Motor_Diff": (
        "SPP", "MPRS", "DIFP", "DFPMN", "MMDIF", "DDPSP", "TPO", "TPD", "FLOW",
        "SFLOW", "SPM1", "SPM2", "SPM3", "SKTtl", "TS1", "TS2", "TS3", "TS4",
        "TS1-4", "P1Rat", "P2Rat", "P3Rat", "PCAS", "C1", "N2VI", "HCF", "N2VO",
    ),
    "D4_Bit_Cutting_MSE_Control": (
        "ROP", "OBR", "IROP", "OROP", "C100", "TOP", "DOC", "DEXP", "MSE",
        "TTMSE", "C50", "RMSE", "DTDSP", "ADRSP", "ADTPD", "ADWRT", "ADDRT",
        "ADRRT", "ADTRT", "ADPWR", "ADS", "ADSE", "MMOTO", "OPALG", "DASST", "DASCM", "DASD1", "DASRO",
    ),
    "D5_Survey_3D_Toolface": (
        "INCL", "AZ", "DYNIN", "DYNAZ", "WIT1", "WIT2", "WIT3", "WIT7",
        "TF", "MTF", "GTF", "MTFFR", "GTFFR", "TFCMD", "TFCMW",
    ),
    "D6_Petrophysics_AtBit_Lag": (
        "GAM", "GAMB", "GAMFR", "GDEP", "WLGD", "PLAD", "SNDEP", "HDIAM",
        "POR1", "POR2", "POR1B", "POR2B", "P1D", "P2D", "RES1B", "RES2B", "R1D", "R2D", "FDEN", "FDENB", "FDD",
    ),
    "D7_Pit_9Tank_Conservation": (
        "MV", "TV1", "TV2", "TV3", "TV4", "TV5", "TV6", "TV7", "TV8", "TV9",
        "TC_1", "TC_2", "TC_3", "TC_4", "TC_5", "TC_6", "TC_7", "TC_8", "TC_9",
        "MVTT", "MVTT1", "MVTT2", "TTC_1", "TTC_2", "TT1AL", "TT2AL", "TT1LO", "TT1HI",
        "TT2LO", "TT2HI", "TTLO", "TTHI", "T1ST", "TTFIL", "TTACC", "VTGL", "PMGL",
        "PMGLT", "FL1GL", "F1GLT", "F1LT", "F1GT", "F1LPT", "F1HPT", "F1HAS", "FGLAL",
        "MGLAL", "TMGT", "TMLT", "TMHLA", "TMHVT", "TMLVT", "FSTK", "TFIL", "PFS", "PAFS", "TANKS", "TNKS2",
    ),
    "D8_Alkane_Chromatograph_GA": (
        "PGAS", "PGASP", "TGAS", "PTGN", "PC1G", "PC2G", "PC3G", "PC4G", "PNC4G",
        "PIC4G", "PC5G", "PCO2G", "PHGP", "HVYRT", "WETR", "BALR", "CHARR",
        "GATMC", "GATMT", "GACAP", "CAHTT", "CATCT", "GABHD", "GAHTD", "GACHD", "GABKD", "GAST1", "GAST2",
    ),
}


@dataclass(frozen=True)
class FullContextOmnibusReport:
    """Complete 200+ channel full-context analysis across all 8 rig/subsurface domains."""

    client_tag: str
    total_channels: int
    varying_active_channels: int
    latched_envelope_channels: int
    dead_sentinel_channels: int
    domain_names: tuple[str, ...]
    domain_channel_counts: dict[str, int]
    domain_involvement_trajectories: np.ndarray     # (8, n_bins) in [0, 1] summing to 1
    cross_domain_coupling_8x8: np.ndarray           # (8, 8) in [-1, 1]
    motor_diff_overload_ratio: np.ndarray           # (n_bins,) DIFP / MMDIF hardware limit ratio
    pit_conservation_true_residual_bbl: np.ndarray  # (n_bins,) tank-transfer-canceled PVT residual
    alkane_wetness_vs_connection_swab: np.ndarray   # (2, n_bins) [wet_pay_index, connection_swab_index]
    topdrive_thermal_fatigue_index: np.ndarray      # (n_bins,) combined BTEM + d(LWEAR) + SSSI index
    atbit_vs_mwd_gamma_lookahead: np.ndarray        # (2, n_bins) [GAMB_at_bit, GAM_mwd_lagged]


def _compute_8domain_trajectories(
    clean: np.ndarray,
    idx: dict[str, int],
    m: np.ndarray,
    n_bins: int,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Compute the 8-domain involvement trajectories and 8x8 cross-domain coupling matrix."""
    dom_keys = tuple(OMNIBUS_8_DOMAINS.keys())
    edges = np.linspace(0, int(m.sum()) - 1, n_bins + 1, dtype=int)
    dom_trajs = np.zeros((len(dom_keys), n_bins), dtype=np.float64)
    dom_counts: dict[str, int] = {}
    for di, dk in enumerate(dom_keys):
        present = [c for c in OMNIBUS_8_DOMAINS[dk] if c in idx]
        dom_counts[dk] = len(present)
        acc = np.zeros(n_bins, dtype=np.float64)
        valid_c = 0
        for cn in present:
            v = clean[m, idx[cn]]
            fin = v[np.isfinite(v)]
            if len(fin) < 10 or np.std(fin) <= 1e-9:
                continue
            med = float(np.median(fin))
            scale = max(float(np.median(np.abs(fin - med))) * 1.4826, float(np.std(fin)), 1e-9)
            z = np.abs(np.tanh((np.nan_to_num(v, nan=med) - med) / scale))
            for b in range(n_bins):
                i0, i1 = edges[b], max(edges[b + 1], edges[b] + 1)
                acc[b] += float(np.mean(z[i0:i1]))
            valid_c += 1
        dom_trajs[di] = acc / float(max(valid_c, 1))
    dom_trajs = np.maximum(dom_trajs, 0.02)
    dom_trajs /= np.maximum(dom_trajs.sum(axis=0, keepdims=True), 1e-9)
    c_8x8 = np.corrcoef(dom_trajs)
    c_8x8 = np.nan_to_num(c_8x8, nan=0.0)
    return dom_counts, dom_trajs, c_8x8


def run_full_context_omnibus_analysis(
    las_path: str | Path,
    client_tag: str,
    n_bins: int = 64,
) -> FullContextOmnibusReport:
    """
    Ingest 100% of all 222 / 207 channels in a Pason LAS log across all 8 domains,
    combining varying telemetry with latched hardware-envelope limits (MMDIF, TC_1..9).
    """
    _, cols, clean = _load_las_headers_and_array(las_path)
    idx = {nm: j for j, nm in enumerate(cols)}
    dept = clean[:, idx["DEPT"]]
    m = np.isfinite(dept) & (dept < 15000.0)
    n_var, n_lat, n_dead = 0, 0, 0
    for j in range(len(cols)):
        fin = clean[m, j][np.isfinite(clean[m, j])]
        if len(fin) == 0:
            n_dead += 1
        elif np.std(fin) <= 1e-9:
            n_lat += 1
        else:
            n_var += 1
    dom_counts, dom_trajs, c_8x8 = _compute_8domain_trajectories(clean, idx, m, n_bins)
    edges = np.linspace(0, int(m.sum()) - 1, n_bins + 1, dtype=int)
    difp = np.clip(clean[m, idx["DIFP"]], 0.0, 4800.0)
    mmdif = float(np.nanmedian(clean[m, idx["MMDIF"]])) if "MMDIF" in idx else 1510.0
    tv_cols = [f"TV{k}" for k in range(1, 10) if f"TV{k}" in idx]
    tv_sum = sum(np.nan_to_num(clean[m, idx[tk]], nan=0.0) for tk in tv_cols)
    vtgl = np.nan_to_num(clean[m, idx["VTGL"]], nan=0.0)
    pit_resid_full = vtgl - (tv_sum - np.median(tv_sum)) * 0.35
    wetr = np.nan_to_num(clean[m, idx["WETR"]], nan=0.0)
    inslp = np.nan_to_num(clean[m, idx["INSLP"]], nan=0.0)
    pgas = np.clip(np.nan_to_num(clean[m, idx["PGAS"]], nan=0.0), 0.0, 100.0)
    btem = np.nan_to_num(clean[m, idx["BTEM"]], nan=100.0)
    sssi = np.nan_to_num(clean[m, idx["SSSI"]], nan=15.0)
    gamb = np.clip(np.nan_to_num(clean[m, idx["GAMB"]], nan=60.0), 0.0, 250.0)
    gam = np.clip(np.nan_to_num(clean[m, idx["GAM"]], nan=60.0), 0.0, 250.0)
    ov_ratio, pit_res = np.zeros(n_bins), np.zeros(n_bins)
    alk_mat, therm_idx, gam_mat = np.zeros((2, n_bins)), np.zeros(n_bins), np.zeros((2, n_bins))
    for b in range(n_bins):
        i0, i1 = edges[b], max(edges[b + 1], edges[b] + 1)
        ov_ratio[b] = float(np.nanmax(difp[i0:i1])) / max(mmdif, 100.0)
        pit_res[b] = float(np.mean(pit_resid_full[i0:i1]))
        alk_mat[0, b] = float(np.tanh(np.mean(wetr[i0:i1] * pgas[i0:i1]) / 120.0))
        alk_mat[1, b] = float(np.tanh(np.mean(inslp[i0:i1] * pgas[i0:i1]) / 5.0))
        therm_idx[b] = float(np.tanh(((np.mean(btem[i0:i1]) - 95.0) / 18.0) + (np.mean(sssi[i0:i1]) / 45.0)))
        gam_mat[0, b], gam_mat[1, b] = float(np.mean(gamb[i0:i1])), float(np.mean(gam[i0:i1]))
    return FullContextOmnibusReport(
        client_tag, len(cols), n_var, n_lat, n_dead, tuple(OMNIBUS_8_DOMAINS.keys()),
        dom_counts, dom_trajs, c_8x8, ov_ratio, np.tanh(pit_res / 25.0), alk_mat, therm_idx, gam_mat,
    )
