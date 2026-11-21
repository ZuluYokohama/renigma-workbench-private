"""Change detection on a stream's slice: one public call for every stream type.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Parts: gaps (every stream), scale (value channel x when given), relation (y on x on the
shared index when y is given). Penalty beta = multiplier * p * log(n) per part, a count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .search import GaussCost, RelationCost, ScaleCost, min_segment, penalty, search
from .slice import (DETECTOR_LEVELS, FLOOR_Z, GapSlice, ValueSlice, gap_slice, haar_details, item_of_gap,
                    stored_levels, value_slice)

F64 = npt.NDArray[np.float64]

P_GAPS = 3
P_SCALE = len(DETECTOR_LEVELS) + 1
P_RELATION = 4


@dataclass(frozen=True)
class Multipliers:
    """Penalty multipliers m_part (the only tuned quantities)."""

    gaps: float = 3.0  # P2R practice tuning (plan/evidence/P2R/P2R_TUNE.json)
    scale: float = 2.0
    relation: float = 2.0


@dataclass
class StreamSlice:
    """A stream's slice and the changes found on each part (item indices)."""

    n: int
    m0: int
    gaps: GapSlice
    x: ValueSlice | None = None
    y: ValueSlice | None = None
    levels: list[int] = field(default_factory=list)
    details: dict[int, F64] = field(default_factory=dict)
    changes: dict[str, list[int]] = field(default_factory=dict)


def detect(t: F64, x: F64 | None = None, y: F64 | None = None, mult: Multipliers | None = None) -> StreamSlice:
    """Slice a stream (clock t, optional value x, optional related value y) and find its changes."""
    m = mult if mult is not None else Multipliers()
    gs = gap_slice(t)
    n = gs.n_items
    m0 = min_segment(n, P_RELATION)
    out = StreamSlice(n, m0, gs)
    ng = int(gs.lg.size)
    gcost = GaussCost(gs.lg, gs.floor)
    out.changes["gaps"] = item_of_gap(gs, search(gcost, penalty(m.gaps, P_GAPS, ng), min_segment(ng, P_RELATION)))
    if x is None:
        return out
    out.x = value_slice(x)
    if out.x.z.size != n:
        raise ValueError("value channel length must equal the clock length")
    out.levels = stored_levels(n, m0)
    out.details = {j: haar_details(out.x.z, j) for j in out.levels}
    out.changes["scale"] = _scale_changes(out.x, n, m0, m.scale)
    if y is None:
        return out
    out.y = value_slice(y)
    if out.y.z.size != n:
        raise ValueError("related channel length must equal the clock length")
    out.changes["relation"] = relation_changes(out.x, out.y, m0, m.relation)
    return out


def _scale_changes(xs: ValueSlice, n: int, m0: int, mult: float) -> list[int]:
    if xs.constant:
        return []
    cost = ScaleCost(xs.z, [1 << j for j in DETECTOR_LEVELS], FLOOR_Z)
    return search(cost, penalty(mult, P_SCALE, n), m0)


def relation_changes(xs: ValueSlice, ys: ValueSlice, m0: int, mult: float) -> list[int]:
    """Changes of the regression of zy on zx (empty when either channel is constant)."""
    if xs.constant or ys.constant:
        return []
    cost = RelationCost(xs.z, ys.z, FLOOR_Z)
    return search(cost, penalty(mult, P_RELATION, cost.n), m0)
