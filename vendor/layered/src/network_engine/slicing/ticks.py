"""Event tick at a stream's own time resolution (P2R), kept outside the frozen core.

The core event functions (network_engine.intervals) keep their locked default tick so the
reproduced references (K2) and the core-untouched check (K9) are unchanged. Callers that want the
stream's own resolution pass ``own_tick(stream)`` as ``tick_s``; ``retick`` moves an event set onto
a finer common tick before relating sets that were built on different ticks.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..intervals import EventSet, to_ticks
from ..stream import Stream


def own_tick(stream: Stream, tick: Optional[float] = None) -> float:
    """The given tick, else the stream's own time resolution (declared floor or float64 spacing)."""
    return float(tick) if tick is not None else float(stream.effective_time_resolution_s())


def retick(E: EventSet, tick: float) -> EventSet:
    """The same events on another tick (rint of the times); E itself when the tick already matches."""
    if E.tick_s == tick:
        return E
    t = np.asarray(E.ticks, dtype=np.float64) * E.tick_s
    return EventSet(E.source, E.clock, to_ticks(t, tick), tick, dict(E.marks), dict(E.mark_scales))


def common_tick(sets: list[EventSet]) -> list[EventSet]:
    """All sets on the finest tick among them (no change when they already share one)."""
    if not sets:
        return []
    fine = min(s.tick_s for s in sets)
    return [retick(s, fine) for s in sets]