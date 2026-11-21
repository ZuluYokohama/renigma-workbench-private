"""Slice-mode operator body: window-free change detection per stream channel and per relation.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Runs only when mode['detector'] == 'slice'; the windowed operators and their outputs are untouched.
Every count is in items; no parameter is in time units.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from ..slicing import rebuild as rb
from ..slicing.blocks import relation_id, stream_id
from ..slicing.detect import Multipliers, detect

F64 = npt.NDArray[np.float64]
MIN_ITEMS = 4


def _scalar(r: Any, c: str) -> bool:
    return tuple(r.specs[c].shape) == () and not np.iscomplexobj(r.data[c])


def _node(rn: str, c: str, st: Any, mult: Multipliers) -> dict[str, Any]:
    t = np.asarray(st.t, np.float64)
    x = np.asarray(st.data[c], np.float64)
    rec: dict[str, Any] = {"stream": rn, "channel": c, "core_stream": st.name, "n": int(t.size)}
    if t.size < MIN_ITEMS:
        rec["skipped"] = f"fewer than {MIN_ITEMS} items"
        return rec
    sl = detect(t, x, None, mult)
    rec.update({"stream_id": stream_id(t, x), "changes": sl.changes, "levels": sl.levels,
                "r_count": rb.r_count(t, sl.changes["gaps"]),
                "r_scale": rb.r_scale(sl.details, sl.n, sl.changes.get("scale", []))})
    return rec


def _relation(i: int, rn: str, rd: dict[str, Any], st: Any, mult: Multipliers) -> dict[str, Any]:
    t = np.asarray(st.t, np.float64)
    x = np.asarray(st.data[rd["src"]], np.float64)
    y = np.asarray(st.data[rd["dst"]], np.float64)
    rec: dict[str, Any] = {"spec_relation": i, "stream": rn, "src": rd["src"], "dst": rd["dst"],
                           "core_stream": st.name, "n": int(t.size)}
    if t.size < MIN_ITEMS:
        rec["skipped"] = f"fewer than {MIN_ITEMS} items"
        return rec
    sl = detect(t, x, y, mult)
    if sl.x is None or sl.y is None:
        return rec
    ch = sl.changes["relation"]
    rs = rb.relation_segments(sl.x.z, sl.y.z, ch, (sl.x.scale, sl.y.scale))
    fit = rb.relation_fit(rs)
    src, dst = stream_id(t, x), stream_id(t, y)
    rec.update({"relation_id": relation_id(src, dst), "src_id": src, "dst_id": dst, "changes": ch,
                "segments": [{"start": int(a), "g": float(g), "weight": float(w)}
                             for a, g, w in zip(rs.starts.tolist(), fit["g"].tolist(), fit["weight"].tolist(), strict=True)]})
    return rec


def run_slices(S: Any, mode: Any, resolve: Callable[[Any, str | None], list[str]]) -> None:
    """Slices of every real scalar channel of every analysed stream, and of every dynamic_linear relation
    (written to S.slices)."""
    mult = Multipliers(**dict(mode.d.get("multipliers", {})))
    nodes: list[dict[str, Any]] = []
    for rn in list(S.analysis):
        r = S.all_raw[rn]
        for c in [c for c in r.channels if _scalar(r, c)]:
            nodes.extend(_node(rn, c, st, mult) for st, _ in S.core_streams(rn, [c]))
    rels: list[dict[str, Any]] = []
    for i, rd in enumerate(S.spec.get("relations", [])):
        if rd.get("type") != "dynamic_linear":
            continue
        for rn in resolve(S, rd.get("stream")):
            rels.extend(_relation(i, rn, rd, st, mult) for st, _ in S.core_streams(rn, [rd["src"], rd["dst"]]))
    S.slices = {"detector": "slice", "multipliers": vars(mult), "nodes": nodes, "relations": rels}
