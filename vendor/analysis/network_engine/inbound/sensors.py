"""Oilfield sensor partitioning, aliasing and dead/stuck sensor quarantine."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

from .ingest import RawSpec

NULL_SENTINEL = -999.25

SUBSETS: dict[str, tuple[str, ...]] = {
    "S1_Hoisting": ("BPOS", "HKLD", "HKL_I", "KPOSI", "PSPD"),
    "S2_Rotary": ("SWOB", "TQA", "RPM", "ROP"),
    "S3_Hydraulics": ("SPM1", "SPM2", "TFLO", "SPPA", "SPP_I"),
    "S4_Depth": ("DEPT", "BDEP", "BTVD", "HDEP"),
    "S5_Telemetry": ("GRC", "DTF", "VIBC", "VIBXYG"),
}

CHANNEL_ALIASES: dict[str, str] = {
    "BLOCK_POS": "BPOS",
    "HOOKLOAD": "HKLD",
    "HOOKLOAD_INDEX": "HKL_I",
    "WEIGHT_ON_BIT": "SWOB",
    "TORQUE": "TQA",
    "ROTARY_SPEED": "RPM",
    "STANDPIPE_PRESSURE": "SPPA",
    "FLOW_IN": "TFLO",
    "TOOLFACE": "DTF",
    "GAMMA": "GRC",
}


@dataclass(frozen=True)
class QuarantineRecord:
    channel: str
    reason: str
    detail: str


def sanitize_channel_name(name: str) -> str:
    cleaned = name.strip().upper()
    return CHANNEL_ALIASES.get(cleaned, cleaned)


def partition_and_quarantine(
    raw_channels: Mapping[str, Any],
    *,
    timestamps: np.ndarray | None = None,
    null_threshold_frac: float = 0.50,
    min_variance: float = 1e-12,
) -> tuple[dict[str, RawSpec], list[QuarantineRecord]]:
    """Quarantine dead/stuck sensors and partition remaining channels into S1-S5."""
    active_specs: dict[str, RawSpec] = {}
    quarantined: list[QuarantineRecord] = []

    all_canonical = {ch: grp for grp, channels in SUBSETS.items() for ch in channels}

    for raw_name, data in raw_channels.items():
        canonical = sanitize_channel_name(raw_name)
        v = np.asarray(data, dtype=float).ravel()
        null_mask = np.isnan(v) | np.isinf(v) | np.isclose(v, NULL_SENTINEL, atol=1e-2)
        null_frac = float(np.mean(null_mask))

        if null_frac >= null_threshold_frac:
            quarantined.append(QuarantineRecord(canonical, "dead_null_constant", f"null fraction {null_frac:.2%} >= {null_threshold_frac:.2%}"))
            continue

        valid_vals = v[~null_mask]
        if len(valid_vals) < 2 or float(np.var(valid_vals)) <= min_variance:
            quarantined.append(QuarantineRecord(canonical, "stuck_zero_variance", f"variance {float(np.var(valid_vals)):.2e} <= {min_variance:.2e}"))
            continue

        if canonical not in all_canonical:
            # Valid data, but not part of S1-S5 canonical subset catalog
            continue

        # Forward fill or interpolate any sparse nulls
        if np.any(null_mask):
            filled = v.copy()
            valid_idx = np.flatnonzero(~null_mask)
            filled[null_mask] = np.interp(np.flatnonzero(null_mask), valid_idx, v[valid_idx])
            v = filled

        active_specs[canonical] = RawSpec(
            values=v,
            index=timestamps,
            lift="raw",
            role=all_canonical[canonical],
        )

    return active_specs, quarantined
