"""12 Physical Bridge Ledgers (Feature 15).

Tracks 12 physical intra- and cross-subsystem bridges (B01-B12) defined in SPEC-NAE-001.
Monitors bridge involvement weight W_a(t) and relational mismatch |Delta z_a(t)|
between coupled channel pairs across operational states.

Authoritative Specification: SPEC-NAE-001 (Operational Technical Guide, Well REV GF STATE T7-50-41 1H).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple, Sequence
import numpy as np


class BridgeSpec(NamedTuple):
    """Specification of a physical relational bridge between two telemetry channels."""
    bridge_id: str
    category: str
    channel_1: str
    channel_2: str
    nominal_threshold: float
    description: str = ""


# 12 Canonical Bridges Specification (5 Intra-Subsystem, 7 Cross-Subsystem)
BRIDGES_12: tuple[BridgeSpec, ...] = (
    BridgeSpec("B01", "G3 Intra-Hydraulics", "SPM1", "TFLO", 0.15, "Positive displacement pump delivery law"),
    BridgeSpec("B02", "G3 Intra-Hydraulics", "TFLO", "SPPA", 0.20, "Hydraulic system pressure drop law"),
    BridgeSpec("B03", "G2 Intra-Rotary", "SWOB", "TQA", 0.25, "Bit torque-on-bit law"),
    BridgeSpec("B04", "G2 Intra-Rotary", "RPM", "TQA", 0.20, "String frictional drag law"),
    BridgeSpec("B05", "G1 Intra-Hoisting", "BPOS", "HKLD", 0.18, "String buoyant weight suspension law"),
    BridgeSpec("B06", "G1-G2 Cross-Bridge", "BPOS", "SWOB", 0.25, "Drillstring weight transfer to bottom"),
    BridgeSpec("B07", "G1-G2 Cross-Bridge", "HKLD", "SWOB", 0.15, "Conservation of vertical force law"),
    BridgeSpec("B08", "G1-G3 Cross-Bridge", "SPPA", "HKLD", 0.22, "Hydraulic pump-off force opposing string weight"),
    BridgeSpec("B09", "G3-G2 Cross-Bridge", "TFLO", "SWOB", 0.25, "Motor differential pressure drive & cleaning"),
    BridgeSpec("B10", "G2-G4 Cross-Bridge", "SWOB", "BDEP", 0.20, "Bit penetration advance per applied weight"),
    BridgeSpec("B11", "G2-G5 Cross-Bridge", "TQA", "VIBC", 0.30, "Torsional vibration and shock coupling"),
    BridgeSpec("B12", "G2-G5 Cross-Bridge", "RPM", "DTF", 0.28, "Motor reactive torque and toolface response"),
)


@dataclass(frozen=True)
class BridgeLedger:
    """Interface contract: BridgeLedger single record matching PROJECT.md.

    Attributes:
        timestamp: Time in seconds.
        bridge_name: Canonical bridge identifier (e.g. 'B01', 'B08').
        weight: Bridge involvement weight W_a(t) in [0.0, 1.0].
        mismatch: Relational mismatch |Delta z_a(t)| >= 0.0.
    """
    timestamp: float
    bridge_name: str
    weight: float
    mismatch: float

    @property
    def bridge_id(self) -> str:
        return self.bridge_name


@dataclass
class BridgeLedgerSeries:
    """Time-series ledger for a single physical bridge across all timestamps."""
    bridge_id: str
    category: str
    channel_1: str
    channel_2: str
    weights: np.ndarray      # Shape (N,), involvement weight W_a(t)
    mismatches: np.ndarray   # Shape (N,), relational mismatch |Delta z_a(t)|
    is_alert: np.ndarray     # Shape (N,), boolean mask where mismatch > threshold


class BridgeLedgerTimeline(list):
    """Interface contract: BridgeLedger timeline that also acts as a list of BridgeLedger records."""
    def __init__(
        self,
        timestamps: np.ndarray,
        bridges: dict[str, BridgeLedgerSeries],
        ledgers: list[BridgeLedger] | None = None,
    ) -> None:
        self.timestamps = timestamps
        self.bridges = bridges

        if ledgers is not None:
            super().__init__(ledgers)
        else:
            records: list[BridgeLedger] = []
            n_samples = len(timestamps)
            if n_samples > 0:
                limit = min(n_samples, 2000)
                step = max(1, n_samples // limit)
                for i in range(0, n_samples, step):
                    t = float(timestamps[i])
                    for b_id, s in bridges.items():
                        records.append(
                            BridgeLedger(
                                timestamp=t,
                                bridge_name=b_id,
                                weight=float(s.weights[i]),
                                mismatch=float(s.mismatches[i]),
                            )
                        )
            super().__init__(records)


def compute_bridge_mismatches(
    data: Mapping[str, np.ndarray | Sequence[float]],
    window_slice: slice = slice(None),
) -> dict[str, float]:
    """Computes relational mismatch |Delta z_a| across all 12 physical bridges.

    Evaluates Pearson correlation distance:
        mismatch = max(0.0, 1.0 - r(sig1, sig2))
    Handles constant signals and missing channels safely by defaulting to 0.0.

    Parameters:
        data: Mapping of channel name -> numeric sequence.
        window_slice: Optional slice defining temporal evaluation window.

    Returns:
        Dictionary mapping bridge ID (e.g. 'B01'..'B12') -> mismatch float >= 0.0.
    """
    mismatches: dict[str, float] = {}

    for spec in BRIDGES_12:
        ch1, ch2 = spec.channel_1, spec.channel_2
        if ch1 in data and ch2 in data:
            sig1 = np.asarray(data[ch1])[window_slice]
            sig2 = np.asarray(data[ch2])[window_slice]
            if len(sig1) < 2 or len(sig2) < 2:
                mismatches[spec.bridge_id] = 0.0
                continue
            std1, std2 = float(np.std(sig1)), float(np.std(sig2))
            if std1 > 1e-6 and std2 > 1e-6:
                r = float(np.corrcoef(sig1, sig2)[0, 1])
                diff = max(0.0, 1.0 - r)
            else:
                diff = 0.0
            mismatches[spec.bridge_id] = diff
        else:
            mismatches[spec.bridge_id] = 0.0

    return mismatches


def compute_bridge_ledgers(
    data: Mapping[str, np.ndarray | Sequence[float]],
    timestamps: np.ndarray | Sequence[float] | None = None,
    window_size: int = 32,
) -> BridgeLedgerTimeline:
    """Vectorized calculation of 12 physical bridge ledgers across all timestamps.

    Computes rolling z-scores, rolling mismatch |z1(t) - z2(t)|, and rolling
    involvement weights W_a(t) using O(N) cumulative prefix sums.

    Parameters:
        data: Mapping of channel name -> numeric sequence.
        timestamps: Optional 1D timestamp sequence.
        window_size: Rolling window width in samples (default 32).

    Returns:
        BridgeLedgerTimeline instance (which also inherits from list[BridgeLedger]).
    """
    if len(data) == 0:
        ts = np.array([], dtype=float) if timestamps is None else np.asarray(timestamps, dtype=float)
        return BridgeLedgerTimeline(timestamps=ts, bridges={}, ledgers=[])

    first_ch = next(iter(data.values()))
    n_samples = len(first_ch)

    if timestamps is None:
        ts = np.arange(n_samples, dtype=float)
    else:
        ts = np.asarray(timestamps, dtype=float)

    if n_samples == 0:
        return BridgeLedgerTimeline(timestamps=ts, bridges={}, ledgers=[])

    w = max(2, min(int(window_size), n_samples))

    # Calculate rolling means and standard deviations for all available channels
    means: dict[str, np.ndarray] = {}
    stds: dict[str, np.ndarray] = {}

    lens = np.empty(n_samples, dtype=np.float64)
    lens[:w] = np.arange(1, w + 1)
    lens[w:] = w

    for ch, arr in data.items():
        v = np.asarray(arr, dtype=float)
        cs = np.cumsum(v)
        cs2 = np.cumsum(v * v)

        r_sum = np.empty(n_samples, dtype=np.float64)
        r_sum[:w] = cs[:w]
        r_sum[w:] = cs[w:] - cs[:-w]

        r_sum2 = np.empty(n_samples, dtype=np.float64)
        r_sum2[:w] = cs2[:w]
        r_sum2[w:] = cs2[w:] - cs2[:-w]

        m = r_sum / lens
        var_ = np.maximum(0.0, (r_sum2 / lens) - (m * m))
        s = np.sqrt(var_)
        means[ch] = m
        stds[ch] = s

    # Calculate 12 bridge ledgers
    bridge_records: dict[str, BridgeLedgerSeries] = {}

    for spec in BRIDGES_12:
        ch1, ch2 = spec.channel_1, spec.channel_2
        if ch1 in data and ch2 in data:
            v1 = np.asarray(data[ch1], dtype=float)
            v2 = np.asarray(data[ch2], dtype=float)
            m1, s1 = means[ch1], stds[ch1]
            m2, s2 = means[ch2], stds[ch2]

            valid_mask = (s1 > 1e-6) & (s2 > 1e-6)

            z1 = np.zeros(n_samples, dtype=np.float64)
            z2 = np.zeros(n_samples, dtype=np.float64)
            z1[valid_mask] = (v1[valid_mask] - m1[valid_mask]) / s1[valid_mask]
            z2[valid_mask] = (v2[valid_mask] - m2[valid_mask]) / s2[valid_mask]

            # Rolling smoothed mismatch: |z1 - z2|
            raw_mismatch = np.abs(z1 - z2)
            cs_m = np.cumsum(raw_mismatch)
            smooth_mismatch = np.empty(n_samples, dtype=np.float64)
            smooth_mismatch[:w] = cs_m[:w] / lens[:w]
            smooth_mismatch[w:] = (cs_m[w:] - cs_m[:-w]) / float(w)

            # Bridge weight W_a(t): rolling absolute correlation
            cs_prod = np.cumsum(v1 * v2)
            r_prod = np.empty(n_samples, dtype=np.float64)
            r_prod[:w] = cs_prod[:w]
            r_prod[w:] = cs_prod[w:] - cs_prod[:-w]
            cov = (r_prod / lens) - (m1 * m2)
            denom = s1 * s2
            corr = np.zeros(n_samples, dtype=np.float64)
            corr[valid_mask] = np.clip(cov[valid_mask] / denom[valid_mask], -1.0, 1.0)
            weight = np.abs(corr)

            # Alert mask: mismatch > nominal_threshold
            is_alert = (smooth_mismatch > spec.nominal_threshold)

            bridge_records[spec.bridge_id] = BridgeLedgerSeries(
                bridge_id=spec.bridge_id,
                category=spec.category,
                channel_1=ch1,
                channel_2=ch2,
                weights=weight,
                mismatches=smooth_mismatch,
                is_alert=is_alert,
            )
        else:
            zeros = np.zeros(n_samples, dtype=np.float64)
            bridge_records[spec.bridge_id] = BridgeLedgerSeries(
                bridge_id=spec.bridge_id,
                category=spec.category,
                channel_1=ch1,
                channel_2=ch2,
                weights=zeros,
                mismatches=zeros,
                is_alert=np.zeros(n_samples, dtype=bool),
            )

    return BridgeLedgerTimeline(timestamps=ts, bridges=bridge_records)


# Alias
compute_bridge_ledgers_vectorized = compute_bridge_ledgers
