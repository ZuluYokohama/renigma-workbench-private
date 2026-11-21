"""Layer 2: Causal state-space lifting, zero-leakage calibration standardization, and SVD modes."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from network_engine.core.checks import Check, assert_all_passed
from .ingest import AlignedFrame, AlignedNode, MIN_ROWS


@dataclass(frozen=True)
class ConfiguredNode:
    id: str
    role: str
    lift: str
    state: np.ndarray          # shape (N_eff, d_lifted), standardized on calibration prefix
    mode: np.ndarray           # shape (N_eff,), dominant calibration-fitted 1D projection
    landmarks: np.ndarray      # shape (M_lm, d_lifted), state restricted to landmark rows
    native_dim: int
    lifted_dim: int
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @property
    def data(self) -> np.ndarray:
        """Alias for .state (N_eff x d_lifted array)."""
        return self.state

    @property
    def mode_1d(self) -> np.ndarray:
        """Alias for .mode (dominant 1D SVD projection)."""
        return self.mode


def _lift_matrix(node: AlignedNode) -> tuple[np.ndarray, int]:
    x = node.values
    if node.lift == "raw":
        return x.copy(), 0
    if node.lift == "jet":
        dx = np.diff(x, axis=0)
        d2x = np.diff(dx, axis=0)
        return np.hstack([x[2:], dx[1:], d2x]), 2
    if node.lift == "delay":
        m, tau = node.delay_steps, node.delay_tau
        trim = (m - 1) * tau
        if trim >= len(x):
            raise ValueError(f"{node.id}: delay warmup {trim} exceeds frame length {len(x)}")
        blocks = [x[trim - step * tau : len(x) - step * tau if step > 0 else len(x)] for step in range(m)]
        return np.hstack(blocks), trim
    raise ValueError(f"{node.id}: unsupported lift {node.lift!r}")


def lift(
    frame: AlignedFrame,
    *,
    calibration_frac: float = 0.70,
    max_landmarks: int = 72,
    min_rows: int = MIN_ROWS,
    _allow_full_calibration: bool = False,
) -> tuple[tuple[ConfiguredNode, ...], np.ndarray, np.ndarray, np.ndarray, tuple[Check, ...]]:
    """Causal state-space lift, calibration prefix standardization, and dominant mode SVD."""
    if not _allow_full_calibration and not (0.4 <= calibration_frac <= 0.9):
        raise ValueError("calibration_frac must lie in [0.4, 0.9]")
    if type(max_landmarks) is not int or not (12 <= max_landmarks <= 160):
        raise ValueError("max_landmarks must be an int in [12, 160]")

    raw_lifts = [(_lift_matrix(node), node) for node in frame.nodes]
    max_trim = max(trim for (_, trim), _ in raw_lifts)
    eff_len = len(frame.frame_index) - max_trim
    if eff_len < min_rows:
        raise ValueError(f"after causal lift warmup ({max_trim} rows), {eff_len} rows remain; need >= {min_rows}")

    n_cal = eff_len if _allow_full_calibration else int(calibration_frac * eff_len)
    if n_cal < 16 or (not _allow_full_calibration and eff_len - n_cal < 12):
        raise ValueError(f"insufficient split sizes: {n_cal} calibration, {eff_len - n_cal} holdout")

    cal_mask = np.zeros(eff_len, dtype=bool)
    cal_mask[:n_cal] = True

    n_lm = min(max_landmarks, n_cal)
    lm_rows = np.unique(np.linspace(0, n_cal - 1, n_lm, dtype=int))

    configured: list[ConfiguredNode] = []
    min_sd = np.inf
    finite_ok = True
    for (lifted, trim), node in raw_lifts:
        aligned_lifted = lifted[max_trim - trim :]
        cal_slice = aligned_lifted[cal_mask]
        mu = cal_slice.mean(axis=0)
        sd = cal_slice.std(axis=0)
        min_sd = min(min_sd, float(sd.min()))
        if np.any(sd <= 0) or not np.isfinite(aligned_lifted).all():
            finite_ok = False
            raise ValueError(f"{node.id}: non-finite or constant channel in calibration prefix (min std={sd.min():.3e})")
        z = (aligned_lifted - mu) / sd

        # SVD Dominant 1D Mode with Sign Anchoring
        if z.shape[1] == 1:
            mode = z[:, 0].copy()
        else:
            _, _, vt = np.linalg.svd(z[cal_mask], full_matrices=False)
            v0 = vt[0]
            anchor = int(np.argmax(np.abs(v0)))
            if v0[anchor] < 0:
                v0 = -v0
            mode = (z @ v0) / max(float(np.std(z[cal_mask] @ v0)), 1e-12)

        configured.append(
            ConfiguredNode(
                id=node.id,
                role=node.role,
                lift=node.lift,
                state=z,
                mode=mode,
                landmarks=z[lm_rows],
                native_dim=node.native_dim,
                lifted_dim=int(z.shape[1]),
                mean=tuple(float(v) for v in mu),
                std=tuple(float(v) for v in sd),
            )
        )

    checks = (
        Check("nonconstant_calibration_channels", min_sd > 0, f"min calibration std {min_sd:.3e}"),
        Check("finite_lifted_states", finite_ok, f"{eff_len} effective rows across {len(configured)} nodes"),
        Check(
            "causal_prefix_standardisation",
            all(np.allclose(n.state[cal_mask].mean(axis=0), 0.0, atol=1e-11) for n in configured),
            f"calibrated on first {n_cal}/{eff_len} rows",
            category="causal",
        ),
        Check(
            "landmark_budget_bounded",
            12 <= len(lm_rows) <= max_landmarks and bool(np.all(lm_rows < n_cal)),
            f"{len(lm_rows)} calibration landmarks <= cap {max_landmarks}",
        ),
    )
    assert_all_passed(checks, context="Layer-2 Lift")
    return tuple(configured), frame.frame_index[max_trim:], cal_mask, lm_rows, checks
