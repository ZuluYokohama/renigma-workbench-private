"""Layer 1: Ingest and causal alignment of heterogeneous multi-channel sources."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

from network_engine.core.checks import Check, assert_all_passed

MIN_SUBSYSTEMS = 3
MIN_ROWS = 48
VALID_ALIGN = ("hold", "intersect")
VALID_LIFT = ("raw", "jet", "delay")


@dataclass(frozen=True)
class RawSpec:
    values: Any
    index: Any | None = None
    lift: str = "raw"
    delay_steps: int = 3
    delay_tau: int = 1
    role: str = "subsystem"


@dataclass(frozen=True)
class AlignedNode:
    id: str
    values: np.ndarray  # shape (N, d_i)
    lift: str
    delay_steps: int
    delay_tau: int
    role: str
    native_rows: int
    native_dim: int


@dataclass(frozen=True)
class AlignedFrame:
    frame_index: np.ndarray
    nodes: tuple[AlignedNode, ...]
    alignment: str
    checks: tuple[Check, ...]


def _coerce_2d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"{name}: values must be a 1D series or 2D (N x d) array")
    return arr


def _normalise_spec(name: str, raw: Any) -> RawSpec:
    if isinstance(raw, RawSpec):
        spec = raw
    elif isinstance(raw, tuple) and len(raw) == 2:
        spec = RawSpec(index=raw[0], values=raw[1])
    elif isinstance(raw, Mapping) and "values" in raw:
        unknown = set(raw) - {"values", "index", "lift", "delay_steps", "delay_tau", "role"}
        if unknown:
            raise ValueError(f"{name}: unknown inbound spec fields {sorted(unknown)}")
        spec = RawSpec(**raw)
    else:
        spec = RawSpec(values=raw)
    if spec.lift not in VALID_LIFT:
        raise ValueError(f"{name}: lift must be one of {VALID_LIFT}, got {spec.lift!r}")
    if type(spec.delay_steps) is not int or not (2 <= spec.delay_steps <= 8):
        raise ValueError(f"{name}: delay_steps must be an int in [2, 8]")
    if type(spec.delay_tau) is not int or not (1 <= spec.delay_tau <= 16):
        raise ValueError(f"{name}: delay_tau must be an int in [1, 16]")
    return spec


def ingest(
    sources: Mapping[str, Any],
    *,
    alignment: str = "hold",
    min_rows: int = MIN_ROWS,
    min_subsystems: int = MIN_SUBSYSTEMS,
) -> AlignedFrame:
    """Ingest and causally align raw heterogeneous subsystem streams."""
    if not isinstance(sources, Mapping) or len(sources) < min_subsystems:
        raise ValueError(f"need at least {min_subsystems} named inbound subsystems, got {len(sources) if isinstance(sources, Mapping) else 0}")
    if alignment not in VALID_ALIGN:
        raise ValueError(f"alignment must be one of {VALID_ALIGN}, got {alignment!r}")

    parsed: list[tuple[str, RawSpec, np.ndarray, np.ndarray]] = []
    index_checks_ok = True
    for name, raw in sources.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("subsystem names must be non-empty strings")
        spec = _normalise_spec(name, raw)
        mat = _coerce_2d(spec.values, name)
        if spec.index is None:
            idx = np.arange(len(mat), dtype=float)
        else:
            idx = np.asarray(spec.index, dtype=float).ravel()
            if len(idx) != len(mat):
                raise ValueError(f"{name}: index length {len(idx)} != values rows {len(mat)}")
        if not (np.isfinite(idx).all() and len(idx) > 0 and (len(idx) == 1 or np.all(np.diff(idx) > 0))):
            index_checks_ok = False
            raise ValueError(f"{name}: observation index must be finite and strictly increasing")
        parsed.append((name, spec, idx, mat))

    if alignment == "intersect":
        common = parsed[0][2]
        for _, _, idx, _ in parsed[1:]:
            common = np.intersect1d(common, idx)
        grid = common
    else:
        # Causal forward-hold: start at max(t0) so every source has a prior/present value.
        start = max(float(idx[0]) for _, _, idx, _ in parsed)
        end = min(float(idx[-1]) for _, _, idx, _ in parsed)
        union = np.unique(np.concatenate([idx for _, _, idx, _ in parsed]))
        grid = union[(union >= start) & (union <= end)]

    if len(grid) < min_rows:
        raise ValueError(f"aligned frame has {len(grid)} rows; need at least {min_rows}")

    aligned_nodes: list[AlignedNode] = []
    all_finite = True
    causal_ok = True
    for name, spec, idx, mat in parsed:
        if alignment == "intersect":
            pos = np.searchsorted(idx, grid)
            used_idx = idx[pos]
            if not np.array_equal(used_idx, grid):
                causal_ok = False
            vals = mat[pos]
        else:
            # searchsorted(side="right") - 1 selects latest observation with idx[pos] <= grid[t]
            pos = np.searchsorted(idx, grid, side="right") - 1
            if np.any(pos < 0) or np.any(idx[pos] > grid):
                causal_ok = False
            vals = mat[pos]
        if not np.isfinite(vals).all():
            all_finite = False
        aligned_nodes.append(
            AlignedNode(
                id=name,
                values=vals,
                lift=spec.lift,
                delay_steps=spec.delay_steps,
                delay_tau=spec.delay_tau,
                role=spec.role,
                native_rows=int(len(mat)),
                native_dim=int(mat.shape[1]),
            )
        )

    checks = (
        Check("min_subsystems", len(aligned_nodes) >= min_subsystems, f"{len(aligned_nodes)} subsystems >= {min_subsystems}"),
        Check("increasing_indices", index_checks_ok, "every source index is strictly increasing", category="causal"),
        Check("causal_frame_alignment", causal_ok, f"mode={alignment}, shared rows={len(grid)}", category="causal"),
        Check("finite_aligned_observations", all_finite, f"all {len(aligned_nodes)} aligned blocks finite"),
    )
    assert_all_passed(checks, context="Layer-1 Ingest")
    return AlignedFrame(frame_index=grid, nodes=tuple(aligned_nodes), alignment=alignment, checks=checks)
