"""Promoting a measured channel to an alternate index.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import SchemaError
from .stream import Stream

INC, FLAT, DEC = 1, 0, -1
KIND = {INC: "increasing", FLAT: "flat", DEC: "decreasing"}


@dataclass(frozen=True)
class Span:
    id: int
    i0: int            # first sample index
    i1: int            # last sample index (inclusive); intervals i0..i1-1
    kind: str          # increasing | flat | decreasing
    valid: bool        # kind matches the declared primary direction
    reason: str        # "" | "flat" | "reversal"
    revisit: bool      # monotone in primary direction but starts below the running extreme
    s_range: tuple     # (min s, max s) over the span
    t_range: tuple

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "i0", "i1", "kind", "valid", "reason", "revisit")} | {
            "s_range": list(map(float, self.s_range)), "t_range": list(map(float, self.t_range))}


@dataclass
class SelectedIndex:
    stream: Stream
    channel: str
    direction: int = INC     # declared primary direction: +1 or -1
    flat_tol: float = 0.0    # |ds| <= flat_tol counts as flat (in the channel's unit)

    def __post_init__(self):
        spec = self.stream.spec(self.channel)
        if spec.shape != () or spec.is_complex or spec.manifold.kind != "euclidean":
            raise SchemaError("selected index must be a real scalar Euclidean channel")
        if self.direction not in (INC, DEC):
            raise SchemaError("direction must be +1 or -1")
        self.s = np.asarray(self.stream.data[self.channel], float)
        self.t = self.stream.t

    def interval_classes(self) -> np.ndarray:
        ds = np.diff(self.s)
        c = np.zeros(len(ds), int)
        c[ds > self.flat_tol] = INC
        c[ds < -self.flat_tol] = DEC
        return c

    def segment(self) -> list:
        c = self.interval_classes()
        spans, start = [], 0
        running = self.s[0]
        for k in range(1, len(c) + 1):
            if k == len(c) or c[k] != c[start]:
                i0, i1 = start, k
                seg = self.s[i0:i1 + 1]
                kind = int(c[start])
                valid = kind == self.direction
                reason = "" if valid else ("flat" if kind == FLAT else "reversal")
                revisit = valid and (self.direction * (seg[0] - running) < 0)
                spans.append(Span(len(spans), i0, i1, KIND[kind], valid, reason, bool(revisit),
                                  (float(seg.min()), float(seg.max())), (float(self.t[i0]), float(self.t[i1]))))
                running = max(running, seg.max()) if self.direction == INC else min(running, seg.min())
                start = k
        return spans

    def flagged_mask(self) -> np.ndarray:
        """Per-interval boolean: interval lies in a flagged (non-primary) span."""
        m = np.zeros(len(self.s) - 1, bool)
        for sp in self.segment():
            if not sp.valid:
                m[sp.i0:sp.i1] = True
        return m

    def invert(self, s_query, include_reversals: bool = False) -> list:
        """All (span_id, t) solutions of s(t) = s_q on strictly monotone spans.
        Flat spans are never inverted (s^-1 is not a function there). Reversal spans
        are inverted only if include_reversals; their results carry valid=False."""
        s_query = np.atleast_1d(np.asarray(s_query, float))
        out = []
        for sp in self.segment():
            if sp.kind == "flat" or (not sp.valid and not include_reversals):
                continue
            ss, tt = self.s[sp.i0:sp.i1 + 1], self.t[sp.i0:sp.i1 + 1]
            if sp.kind == "decreasing":
                ss, tt = ss[::-1], tt[::-1]
            inside = (s_query >= ss[0]) & (s_query <= ss[-1])
            if inside.any():
                out.append({"span": sp.id, "valid": sp.valid, "revisit": sp.revisit, "query_mask": inside,
                            "s": s_query[inside], "t": np.interp(s_query[inside], ss, tt)})
        return out

    def reindex(self, s_grid, channels=None, include_reversals: bool = False) -> list:
        """Pull channels back onto an s-grid along each invertible span.
        Each result row keeps t(s), so the time axis is never lost."""
        names = channels or [c.name for c in self.stream.channels if c.name != self.channel]
        res = []
        tsrc = self.t
        for sol in self.invert(s_grid, include_reversals):
            vals = {}
            for nme in names:
                spec = self.stream.spec(nme)
                x = self.stream.data[nme]
                if spec.manifold.kind != "euclidean":
                    vals[nme] = spec.manifold.interpolate(tsrc, x, sol["t"])
                else:
                    flat = x.reshape(len(tsrc), -1).astype(float)
                    vals[nme] = np.stack([np.interp(sol["t"], tsrc, flat[:, j]) for j in range(flat.shape[1])], 1
                                         ).reshape((len(sol["t"]),) + tuple(spec.shape))
            res.append(sol | {"values": vals})
        return res

    def s_at(self, t) -> np.ndarray:
        return np.interp(t, self.t, self.s)
