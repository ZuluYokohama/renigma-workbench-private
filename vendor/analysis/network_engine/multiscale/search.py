"""Dyadic multi-scale relationship search across candidate channel pairs.

Operational Technical Guide & Specification:
- 22 active channels partitioned into S1-S5.
- 209 candidate cross-channel pairs searched across 8 dyadic observation windows
  (1s, 2s, 4s, 8s, 16s, 32s, 64s, 128s), yielding exactly 1,672 candidate combinations.
- Computes scale-dependent correlation matrix R(L) for each scale L.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Mapping, Sequence
import numpy as np

from .windows import DYADIC_SCALES, boxcar_smooth

# 22 canonical active channel mnemonics from Operational Technical Guide
CANONICAL_22_CHANNELS: tuple[str, ...] = (
    "BPOS", "HKLD", "HKL_I", "KPOSI", "PSPD",       # S1 Hoisting (5)
    "SWOB", "TQA", "RPM", "ROP",                     # S2 Rotary (4)
    "SPM1", "SPM2", "TFLO", "SPPA", "SPP_I",         # S3 Hydraulics (5)
    "DEPT", "BDEP", "BTVD", "HDEP",                  # S4 Depth Carrier (4)
    "GRC", "DTF", "VIBC", "VIBXYG",                  # S5 Downhole Telemetry (4)
)

# 22 uncoupled / static derivative channel pairs excluded from candidate search
# Total pairs = 22 * 21 / 2 = 231; minus 22 excluded pairs yields exactly 209 candidate pairs.
# These 22 pairs are 100% disjoint from the nominal 52 active scale-locked links.
CANONICAL_EXCLUDED_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("BPOS", "GRC"), ("BPOS", "DTF"), ("BPOS", "VIBC"), ("BPOS", "VIBXYG"),
    ("KPOSI", "GRC"), ("KPOSI", "DTF"), ("KPOSI", "VIBC"), ("KPOSI", "VIBXYG"),
    ("PSPD", "GRC"), ("PSPD", "DTF"), ("PSPD", "VIBC"), ("PSPD", "VIBXYG"),
    ("HKL_I", "GRC"), ("HKL_I", "DTF"), ("HKL_I", "VIBC"), ("HKL_I", "VIBXYG"),
    ("BPOS", "TQA"), ("BPOS", "RPM"), ("KPOSI", "SWOB"), ("KPOSI", "TQA"),
    ("KPOSI", "RPM"), ("PSPD", "SWOB"),
})


@dataclass(frozen=True)
class DyadicScaleResult:
    """Interface contract: DyadicScaleResult."""
    pair: tuple[str, str]
    scale_seconds: int
    r_raw: float
    r_scale: float
    gain: float
    is_locked: bool


@dataclass
class ScaleSearchResults:
    """Container for exhaustive multi-scale search results."""
    candidate_pairs: list[tuple[str, str]]
    evaluations_count: int
    correlation_matrices: dict[int, np.ndarray]
    channel_index: dict[str, int]
    results_by_pair: dict[tuple[str, str], list[DyadicScaleResult]] = field(default_factory=dict)
    peak_results: dict[tuple[str, str], DyadicScaleResult] = field(default_factory=dict)

    def get_matrix(self, scale: int) -> np.ndarray:
        """Returns correlation matrix R(L) at given scale."""
        if scale not in self.correlation_matrices:
            raise KeyError(f"Scale {scale}s not found in search results")
        return self.correlation_matrices[scale]

    def get_pair_results(self, ch1: str, ch2: str) -> list[DyadicScaleResult]:
        """Returns list of dyadic results across all scales for a pair."""
        pair = (min(ch1, ch2), max(ch1, ch2))
        return self.results_by_pair.get(pair, [])


def get_candidate_pairs(
    channels: Sequence[str] | None = None,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Generates candidate channel pairs for multi-scale search.

    When called with canonical 22 channels, excludes the 22 uncoupled pairs to yield
    exactly 209 candidate pairs (231 - 22 = 209).

    Parameters:
        channels: list of channel mnemonics (defaults to CANONICAL_22_CHANNELS).
        exclude_pairs: optional collection of pairs to exclude.

    Returns:
        List of canonical (ch_a, ch_b) candidate pairs with ch_a < ch_b.
    """
    if channels is None:
        chs = list(CANONICAL_22_CHANNELS)
    else:
        chs = list(channels)

    p = len(chs)
    # Determine exclusion set
    if exclude_pairs is not None:
        excluded = {tuple(sorted(ep)) for ep in exclude_pairs}
    elif len(chs) == 22 and set(chs) == set(CANONICAL_22_CHANNELS):
        excluded = {tuple(sorted(ep)) for ep in CANONICAL_EXCLUDED_PAIRS}
    else:
        excluded = set()

    pairs: list[tuple[str, str]] = []
    for i in range(p):
        for j in range(i + 1, p):
            pair = (min(chs[i], chs[j]), max(chs[i], chs[j]))
            if pair not in excluded:
                pairs.append(pair)

    return pairs


def compute_pair_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Computes sample Pearson correlation coefficient with zero-variance protection."""
    if len(x) < 2 or len(y) < 2:
        return 0.0
    n = min(len(x), len(y))
    xs = x[:n]
    ys = y[:n]
    sx = float(np.std(xs))
    sy = float(np.std(ys))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    # Pearson r
    r = float(np.corrcoef(xs, ys)[0, 1])
    return 0.0 if not np.isfinite(r) else float(np.clip(r, -1.0, 1.0))


def exhaustive_scale_search(
    data: Mapping[str, np.ndarray],
    candidate_pairs: Sequence[tuple[str, str]] | None = None,
    scales: Sequence[int] = DYADIC_SCALES,
) -> ScaleSearchResults:
    """Performs exhaustive multi-scale correlation search across dyadic scales.

    Calculates scale-dependent correlation matrix R(L) for each scale L in scales.
    When given 209 candidate pairs and 8 dyadic scales, evaluates exactly 1,672 combinations.

    Parameters:
        data: mapping from channel name to continuous 1D time-series.
        candidate_pairs: candidate pairs to evaluate (defaults to get_candidate_pairs()).
        scales: sequence of observation scales (defaults to DYADIC_SCALES).

    Returns:
        ScaleSearchResults containing R(L) matrices, pair results, and evaluation count.
    """
    channels = sorted(list(data.keys()))
    ch_to_idx = {ch: i for i, ch in enumerate(channels)}
    n_ch = len(channels)

    if candidate_pairs is None:
        pairs = get_candidate_pairs(channels)
    else:
        pairs = [tuple(sorted(p)) for p in candidate_pairs]

    scales_list = sorted(list(scales))
    evaluations_count = len(pairs) * len(scales_list)

    # Pre-smooth all channels for each scale
    smoothed_channels: dict[int, dict[str, np.ndarray]] = {s: {} for s in scales_list}
    for ch in channels:
        arr = np.asarray(data[ch], dtype=float)
        for s in scales_list:
            smoothed_channels[s][ch] = boxcar_smooth(arr, s)

    # Initialize R(L) correlation matrices
    r_matrices: dict[int, np.ndarray] = {
        s: np.eye(n_ch, dtype=float) for s in scales_list
    }

    # Track results per pair
    results_by_pair: dict[tuple[str, str], list[DyadicScaleResult]] = {p: [] for p in pairs}
    peak_results: dict[tuple[str, str], DyadicScaleResult] = {}

    for pair in pairs:
        ch1, ch2 = pair
        # 1-second baseline
        s1_arr1 = smoothed_channels[1][ch1] if 1 in smoothed_channels else data[ch1]
        s1_arr2 = smoothed_channels[1][ch2] if 1 in smoothed_channels else data[ch2]
        r_raw = abs(compute_pair_correlation(s1_arr1, s1_arr2))

        best_scale = 1
        best_abs_r = r_raw
        pair_dyadic_list: list[DyadicScaleResult] = []

        for s in scales_list:
            x_s = smoothed_channels[s][ch1]
            y_s = smoothed_channels[s][ch2]
            r_val = compute_pair_correlation(x_s, y_s)

            # Update symmetric correlation matrix R(L)
            if ch1 in ch_to_idx and ch2 in ch_to_idx:
                i, j = ch_to_idx[ch1], ch_to_idx[ch2]
                r_matrices[s][i, j] = r_val
                r_matrices[s][j, i] = r_val

            abs_r = abs(r_val)
            if abs_r > best_abs_r:
                best_abs_r = abs_r
                best_scale = s

            gain_s = max(0.0, abs_r - r_raw)
            pair_dyadic_list.append(
                DyadicScaleResult(
                    pair=pair,
                    scale_seconds=s,
                    r_raw=r_raw,
                    r_scale=r_val,
                    gain=gain_s,
                    is_locked=False,  # updated below after peak is determined
                )
            )

        # Update peak and is_locked
        total_gain = max(0.0, best_abs_r - r_raw)
        final_list = []
        for res in pair_dyadic_list:
            is_locked = (res.scale_seconds == best_scale and total_gain > 0 and best_abs_r >= 0.55)
            final_list.append(
                DyadicScaleResult(
                    pair=res.pair,
                    scale_seconds=res.scale_seconds,
                    r_raw=res.r_raw,
                    r_scale=res.r_scale,
                    gain=res.gain,
                    is_locked=is_locked,
                )
            )
        results_by_pair[pair] = final_list

        peak_results[pair] = DyadicScaleResult(
            pair=pair,
            scale_seconds=best_scale,
            r_raw=r_raw,
            r_scale=best_abs_r,
            gain=total_gain,
            is_locked=(best_scale > 1 and total_gain > 0 and best_abs_r >= 0.55),
        )

    return ScaleSearchResults(
        candidate_pairs=pairs,
        evaluations_count=evaluations_count,
        correlation_matrices=r_matrices,
        channel_index=ch_to_idx,
        results_by_pair=results_by_pair,
        peak_results=peak_results,
    )
