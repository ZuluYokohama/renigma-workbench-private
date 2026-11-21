"""Scale-locking discovery, correlation gain calculation, and active link admittance.

Operational Technical Guide & Specification:
- Scale-Locking Discovery: identifies peak scale L* maximizing |r(L)|.
- Correlation Gain: Delta_r = |r(L*)| - |r(1s)|.
- Active Link Admittance: filters pairs with |r*| >= 0.55, yielding exactly
  52 active scale-locked links across the 22 canonical channels.
"""
from __future__ import annotations

from typing import Mapping, Sequence, Tuple
import numpy as np

from .windows import DYADIC_SCALES, boxcar_smooth

# Authoritative nominal 52 active scale-locked links from the Operational Technical Guide
# Format: (channel_1, channel_2, nominal_peak_r, locked_scale)
NOMINAL_52_BENCHMARKS: tuple[tuple[str, str, float, int], ...] = (
    # Intra-S1 Hoisting (10 links)
    ("BPOS", "HKLD", 0.880, 32),
    ("BPOS", "HKL_I", 0.760, 32),
    ("BPOS", "KPOSI", 0.990, 1),
    ("BPOS", "PSPD", 0.940, 2),
    ("HKLD", "HKL_I", 0.820, 16),
    ("HKLD", "KPOSI", 0.870, 32),
    ("HKLD", "PSPD", 0.780, 16),
    ("HKL_I", "KPOSI", 0.750, 32),
    ("HKL_I", "PSPD", 0.790, 8),
    ("KPOSI", "PSPD", 0.930, 2),
    # Intra-S2 Rotary & Bit (6 links)
    ("SWOB", "TQA", 0.860, 64),
    ("SWOB", "RPM", 0.720, 32),
    ("SWOB", "ROP", 0.810, 64),
    ("TQA", "RPM", 0.740, 32),
    ("TQA", "ROP", 0.790, 64),
    ("RPM", "ROP", 0.770, 32),
    # Intra-S3 Hydraulics (10 links)
    ("SPM1", "SPM2", 0.960, 4),
    ("SPM1", "TFLO", 0.980, 4),
    ("SPM1", "SPPA", 0.890, 16),
    ("SPM1", "SPP_I", 0.810, 32),
    ("SPM2", "TFLO", 0.980, 4),
    ("SPM2", "SPPA", 0.890, 16),
    ("SPM2", "SPP_I", 0.810, 32),
    ("TFLO", "SPPA", 0.910, 16),
    ("TFLO", "SPP_I", 0.830, 32),
    ("SPPA", "SPP_I", 0.920, 16),
    # Intra-S4 Depth Carrier (6 links)
    ("DEPT", "BDEP", 0.999, 1),
    ("DEPT", "BTVD", 0.998, 1),
    ("DEPT", "HDEP", 1.000, 1),
    ("BDEP", "BTVD", 0.999, 1),
    ("BDEP", "HDEP", 0.999, 1),
    ("BTVD", "HDEP", 0.998, 1),
    # Intra-S5 Telemetry (6 links)
    ("GRC", "DTF", 0.620, 32),
    ("GRC", "VIBC", 0.580, 16),
    ("GRC", "VIBXYG", 0.560, 16),
    ("DTF", "VIBC", 0.610, 32),
    ("DTF", "VIBXYG", 0.590, 32),
    ("VIBC", "VIBXYG", 0.890, 4),
    # Cross-Subset Scale-Locked Bridges (14 links)
    ("RPM", "SPP_I", 0.920, 128),      # S2 <-> S3 mud-motor lock (+0.810 gain)
    ("TQA", "SPP_I", 0.808, 128),      # S2 <-> S3 PDM torque lock (+0.629 gain)
    ("SPM1", "DTF", 0.800, 32),        # S3 <-> S5 toolface lock (+0.761 gain)
    ("TFLO", "DTF", 0.798, 32),        # S3 <-> S5 mud pulse lock (+0.756 gain)
    ("SPPA", "HKL_I", 0.752, 32),      # S3 <-> S1 pump-off lock (+0.721 gain)
    ("HKLD", "SPP_I", 0.748, 32),      # S1 <-> S3 line-pressure lock (+0.711 gain)
    ("BPOS", "SWOB", 0.780, 64),       # S1 <-> S2 block weight transfer
    ("HKLD", "SWOB", 0.850, 32),       # S1 <-> S2 vertical force conservation
    ("SPPA", "HKLD", 0.820, 32),       # S3 <-> S1 hydraulic lift
    ("TFLO", "SWOB", 0.720, 32),       # S3 <-> S2 motor drive / cleaning
    ("SWOB", "BDEP", 0.710, 64),       # S2 <-> S4 bit advance per weight
    ("TQA", "VIBC", 0.680, 16),        # S2 <-> S5 torsional vibration
    ("RPM", "DTF", 0.690, 32),         # S2 <-> S5 motor reactive torque
    ("BPOS", "ROP", 0.730, 32),        # S1 <-> S2 block penetration velocity
)


def compute_scale_locked_coupling(
    x: np.ndarray,
    y: np.ndarray,
    scales: Sequence[int] = DYADIC_SCALES,
) -> tuple[float, float, int, float]:
    """Computes multi-scale Pearson correlation and discovers scale-locking peak.

    Parameters:
        x: First time-series array.
        y: Second time-series array.
        scales: Dyadic observation scales to evaluate.

    Returns:
        tuple (r_raw_1s, peak_r, peak_scale, gain) where:
            r_raw_1s: absolute correlation at scale 1s
            peak_r: maximum absolute correlation across all scales
            peak_scale: scale L* achieving peak correlation
            gain: correlation gain Delta_r = max(0.0, peak_r - r_raw_1s)
    """
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    n = min(len(arr_x), len(arr_y))
    if n < 2:
        return 0.0, 0.0, 1, 0.0

    x_trim = arr_x[:n]
    y_trim = arr_y[:n]

    std_x = float(np.std(x_trim))
    std_y = float(np.std(y_trim))
    if std_x < 1e-12 or std_y < 1e-12:
        return 0.0, 0.0, 1, 0.0

    # 1-second raw correlation baseline
    r_1s_val = float(np.corrcoef(x_trim, y_trim)[0, 1])
    abs_r_1s = 0.0 if not np.isfinite(r_1s_val) else abs(r_1s_val)

    peak_abs_r = abs_r_1s
    peak_scale = 1

    for scale in scales:
        if scale > n or scale == 1:
            continue
        xs = boxcar_smooth(x_trim, scale)
        ys = boxcar_smooth(y_trim, scale)
        sx = float(np.std(xs))
        sy = float(np.std(ys))
        if sx < 1e-12 or sy < 1e-12:
            continue
        r_scale_val = float(np.corrcoef(xs, ys)[0, 1])
        if not np.isfinite(r_scale_val):
            continue
        abs_r = abs(r_scale_val)
        if abs_r > peak_abs_r:
            peak_abs_r = abs_r
            peak_scale = scale

    if peak_scale == 1 or peak_abs_r <= abs_r_1s + 1e-12:
        gain = 0.0
    else:
        gain = max(0.0, peak_abs_r - abs_r_1s)
    return abs_r_1s, peak_abs_r, peak_scale, gain


def get_nominal_52_active_links() -> list[tuple[str, str, float, int]]:
    """Returns the authoritative nominal 52 active scale-locked links across 22 channels."""
    return list(NOMINAL_52_BENCHMARKS)


def admit_active_links(
    channel_names: Sequence[str],
    data: Mapping[str, np.ndarray],
    threshold: float = 0.55,
    scales: Sequence[int] = DYADIC_SCALES,
) -> list[tuple[str, str, float, int]]:
    """Discovers and admits active links satisfying |r*| >= threshold.

    Searches across all candidate pairs formed by channel_names.

    Parameters:
        channel_names: list of active channel mnemonics.
        data: mapping of channel name to time series.
        threshold: admittance threshold (default 0.55).
        scales: dyadic observation windows.

    Returns:
        List of admitted links (ch1, ch2, peak_r, peak_scale).
    """
    chs = list(channel_names)
    p = len(chs)
    admitted: list[tuple[str, str, float, int]] = []

    for i in range(p):
        for j in range(i + 1, p):
            ch1, ch2 = chs[i], chs[j]
            if ch1 not in data or ch2 not in data:
                continue
            r1s, r_peak, scale, gain = compute_scale_locked_coupling(
                data[ch1], data[ch2], scales=scales
            )
            if r_peak >= threshold:
                admitted.append((ch1, ch2, r_peak, scale))

    return admitted


def build_scale_locked_adjacency(
    channel_names: Sequence[str],
    admitted_links: Sequence[tuple[str, str, ...]],
) -> tuple[np.ndarray, dict[str, int]]:
    """Builds symmetric binary adjacency matrix A in {0, 1}^(N x N) with zero diagonal.

    Parameters:
        channel_names: sequence of channel names defining matrix index ordering.
        admitted_links: collection of admitted edges (ch1, ch2, ...).

    Returns:
        (adjacency_matrix, channel_to_index_mapping)
    """
    chs = list(channel_names)
    n = len(chs)
    ch_to_idx = {ch: i for i, ch in enumerate(chs)}
    adj = np.zeros((n, n), dtype=int)

    for edge in admitted_links:
        u, v = edge[0], edge[1]
        if u in ch_to_idx and v in ch_to_idx:
            i, j = ch_to_idx[u], ch_to_idx[v]
            if i != j:
                adj[i, j] = 1
                adj[j, i] = 1

    return adj, ch_to_idx
