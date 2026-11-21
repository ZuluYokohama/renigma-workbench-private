"""Subsystem Involvement Trajectories (Feature 14).

Calculates instantaneous and causal windowed normalized involvement weights W_G(t)
for the 5 canonical physical subset networks (S1-S5) across oilfield telemetry.
Enforces strict partition of unity (sum_G W_G(t) == 1.0), with uniform fallback
on zero total energy / quiescence.

Authoritative Specification: SPEC-NAE-001 (Operational Technical Guide, Well REV GF STATE T7-50-41 1H).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

# 5 Physical Subset Networks (22 Active Channels)
CANONICAL_SUBSETS: dict[str, tuple[str, ...]] = {
    "S1_Hoisting": ("BPOS", "HKLD", "HKL_I", "KPOSI", "PSPD"),
    "S2_Rotary": ("SWOB", "TQA", "RPM", "ROP"),
    "S3_Hydraulics": ("SPM1", "SPM2", "TFLO", "SPPA", "SPP_I"),
    "S4_Depth": ("DEPT", "BDEP", "BTVD", "HDEP"),
    "S5_Telemetry": ("GRC", "DTF", "VIBC", "VIBXYG"),
}

STANDARD_SUBSETS = CANONICAL_SUBSETS

SUBSET_NAMES: tuple[str, ...] = (
    "S1_Hoisting", "S2_Rotary", "S3_Hydraulics", "S4_Depth", "S5_Telemetry"
)

EMPIRICAL_BASELINE_WEIGHTS: dict[str, float] = {
    "S1_Hoisting": 0.28,
    "S2_Rotary": 0.24,
    "S3_Hydraulics": 0.30,
    "S4_Depth": 0.10,
    "S5_Telemetry": 0.08,
}

DEFAULT_BASELINE_WEIGHTS = EMPIRICAL_BASELINE_WEIGHTS


@dataclass(frozen=True)
class InvolvementTrajectory:
    """Interface contract: Subsystem Involvement Trajectory across time.

    Attributes:
        timestamps: 1D array of sample timestamps.
        weights: Dictionary mapping subset name -> 1D array of normalized involvement weights W_G(t).
                 Keys: 'S1_Hoisting', 'S2_Rotary', 'S3_Hydraulics', 'S4_Depth', 'S5_Telemetry'.
                 Invariant: sum_G weights[G][t] == 1.0 (within 1e-6) for all t.
    """
    timestamps: np.ndarray
    weights: dict[str, np.ndarray]

    def to_matrix(self) -> np.ndarray:
        """Returns (N, 5) float64 array of weights ordered by SUBSET_NAMES."""
        return np.column_stack([self.weights[name] for name in SUBSET_NAMES])

    def get_mean_weights(self) -> dict[str, float]:
        """Returns mean involvement weight for each subset over the full duration."""
        return {name: float(np.mean(self.weights[name])) if len(self.weights[name]) > 0 else 0.0
                for name in SUBSET_NAMES}


def compute_subsystem_weights(
    data: Mapping[str, np.ndarray | Sequence[float]],
    subsets: Mapping[str, Sequence[str]] | None = None,
    window_slice: slice = slice(None),
) -> dict[str, float]:
    """Computes normalized subsystem involvement weight vector W_G(t) over a window.

    Calculates absolute signal energy per subset group:
        Energy_G = sum_{ch in G} sum_{t} |x_{ch}(t)|
    and normalizes by total energy across all subsets. If total energy <= 1e-12,
    falls back to uniform maximum-entropy distribution (1 / N_subsets).

    Parameters:
        data: Mapping of channel name -> numeric sequence.
        subsets: Optional subset group mapping (defaults to CANONICAL_SUBSETS).
        window_slice: Optional slice defining temporal window.

    Returns:
        Dictionary mapping subset name -> normalized weight (summing strictly to 1.0).
    """
    sub_map = subsets if subsets is not None else CANONICAL_SUBSETS
    sub_energies: dict[str, float] = {}

    for sub_name, ch_list in sub_map.items():
        energy = 0.0
        for ch in ch_list:
            if ch in data:
                sig = np.asarray(data[ch])[window_slice]
                energy += float(np.sum(np.abs(sig)))
        sub_energies[sub_name] = energy

    total_energy = sum(sub_energies.values())
    if total_energy <= 1e-12:
        n_subs = len(sub_map)
        uniform = 1.0 / float(n_subs) if n_subs > 0 else 0.0
        return {name: uniform for name in sub_map}

    return {name: e / total_energy for name, e in sub_energies.items()}


def compute_involvement_trajectories(
    data: Mapping[str, np.ndarray | Sequence[float]],
    timestamps: np.ndarray | Sequence[float] | None = None,
    subsets: Mapping[str, Sequence[str]] | None = None,
    window_size: int = 32,
) -> InvolvementTrajectory:
    """Vectorized calculation of W_G(t) across all timestamps with causal rolling boxcar.

    Achieves sub-microsecond per-tick evaluation using O(N) cumulative prefix sums.
    Strictly preserves causality (no future information leakage) and partition of unity.

    Parameters:
        data: Mapping of channel name -> numeric sequence.
        timestamps: Optional 1D timestamp sequence.
        subsets: Optional subset group mapping (defaults to CANONICAL_SUBSETS).
        window_size: Rolling window width in samples (default 32).

    Returns:
        InvolvementTrajectory instance containing timestamps and normalized weights dict.
    """
    sub_map = subsets if subsets is not None else CANONICAL_SUBSETS

    if len(data) == 0:
        ts = np.array([], dtype=float) if timestamps is None else np.asarray(timestamps, dtype=float)
        return InvolvementTrajectory(
            timestamps=ts,
            weights={name: np.array([], dtype=float) for name in sub_map}
        )

    first_ch = next(iter(data.values()))
    n_samples = len(first_ch)

    if timestamps is None:
        ts = np.arange(n_samples, dtype=float)
    else:
        ts = np.asarray(timestamps, dtype=float)

    if n_samples == 0:
        return InvolvementTrajectory(
            timestamps=ts,
            weights={name: np.array([], dtype=float) for name in sub_map}
        )

    w = max(1, min(int(window_size), n_samples))
    sub_names = list(sub_map.keys())
    energies = np.zeros((n_samples, len(sub_names)), dtype=np.float64)

    for g_idx, (sub_name, channels) in enumerate(sub_map.items()):
        sub_sum = np.zeros(n_samples, dtype=np.float64)
        for ch in channels:
            if ch in data:
                sub_sum += np.abs(np.asarray(data[ch], dtype=float))

        # Causal rolling sum via prefix sums (O(N))
        cs = np.cumsum(sub_sum)
        roll = np.empty(n_samples, dtype=np.float64)
        roll[:w] = cs[:w]
        roll[w:] = cs[w:] - cs[:-w]
        energies[:, g_idx] = roll

    totals = np.sum(energies, axis=1, keepdims=True)
    zero_mask = (totals.squeeze(axis=1) <= 1e-12)
    uniform_weight = 1.0 / float(len(sub_names)) if len(sub_names) > 0 else 0.0

    weights_mat = np.empty_like(energies)
    non_zero = ~zero_mask
    if np.any(non_zero):
        weights_mat[non_zero] = energies[non_zero] / totals[non_zero]
    if np.any(zero_mask):
        weights_mat[zero_mask] = uniform_weight

    weights_dict = {
        name: weights_mat[:, i] for i, name in enumerate(sub_names)
    }

    return InvolvementTrajectory(timestamps=ts, weights=weights_dict)


# Alias for backward and prototype compatibility
compute_involvement_trajectories_vectorized = compute_involvement_trajectories
