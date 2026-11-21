"""Block files: one block per network element (node = stream, relation = related pair).

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Layout (little-endian): 64-byte header, then blocks; every column buffer starts on a
64-byte boundary and is zero-padded to a multiple of 64. A JSON footer indexes every block
(id, kind, byte range, columns) and a fixed 16-byte trailer (footer length, magic) ends the
file, so one block is loaded by reading the trailer, the footer and that block's range only.
Ids are content-derived (sha256 of the arrays), never from names, paths or input order.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

from .detect import StreamSlice
from .rebuild import RelationSegments, relation_fit

ALIGN = 64
HEADER = b"NEBLK001" + bytes(ALIGN - 8)
MAGIC = b"NEBFOOT1"
TRAILER = 16
FORMAT = 1
DTYPES = ("<i8", "<f8", "|u1")


@dataclass
class Block:
    """One network element: id, kind ('node' or 'relation'), named columns and JSON metadata."""

    block_id: str
    kind: str
    columns: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict)
    meta: dict[str, object] = field(default_factory=dict)


def _h(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.hexdigest()[:32]


def _le(a: npt.NDArray[np.generic]) -> bytes:
    return np.ascontiguousarray(a, a.dtype.newbyteorder("<")).tobytes()


def stream_id(t: npt.NDArray[np.float64], x: npt.NDArray[np.float64]) -> str:
    """Content id of a stream: its clock and value arrays (float64, little-endian)."""
    return "s" + _h(_le(np.asarray(t, np.float64)), _le(np.asarray(x, np.float64)))


def relation_id(src: str, dst: str, kind: str = "linear") -> str:
    """Id of the relation dst on src of a given kind (direction matters)."""
    return "r" + _h(src.encode(), dst.encode(), kind.encode())


def bits(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    """LSB-first packed validity bitmap."""
    return np.packbits(np.asarray(mask, np.bool_), bitorder="little")


def node_block(t: npt.NDArray[np.float64], x: npt.NDArray[np.float64] | None, sl: StreamSlice,
               label: str = "") -> Block:
    """Node block of one stream from its slice; event-only streams (x None) hold the gap slice only.

    'label' is a display name kept in meta; it never enters the content-derived id.
    """
    gs = sl.gaps
    tt = np.asarray(t, np.float64)
    cols: dict[str, npt.NDArray[np.generic]] = {
        "index": np.arange(sl.n, dtype=np.int64), "clock": tt,
        "cell_start": gs.cell_start, "counts": gs.counts, "g": gs.g, "lg": gs.lg, "tie": bits(gs.tie)}
    meta: dict[str, object] = {
        "kind": "node", "label": label, "n": sl.n, "m0": sl.m0, "u": gs.u, "quantum": gs.quantum,
        "floor": gs.floor, "levels": list(sl.levels),
        "changes": {k: list(v) for k, v in sorted(sl.changes.items())},
        "provenance": {"engine": "network_engine.slicing", "format": FORMAT}}
    xv = np.zeros(0, np.float64)
    if x is not None and sl.x is not None:
        xv = np.asarray(x, np.float64)
        cols["valid"] = bits(np.isfinite(xv))
        cols["z"] = sl.x.z
        for j in sl.levels:
            cols[f"haar_{j}"] = sl.details[j]
        meta.update({"center": sl.x.center, "scale": sl.x.scale, "constant": sl.x.constant})
    sid = stream_id(tt, xv)
    meta["stream_id"] = sid
    return Block(sid, "node", cols, meta)


def relation_block(src: str, dst: str, rs: RelationSegments, changes: list[int]) -> Block:
    """Relation block (dst on src): segment starts, sufficient statistics and fitted coefficients."""
    f = relation_fit(rs)
    cols: dict[str, npt.NDArray[np.generic]] = {"starts": rs.starts, "stats": rs.stats}
    for k in ("a", "b", "g", "resid_var", "weight"):
        cols[k] = f[k]
    rid = relation_id(src, dst)
    meta: dict[str, object] = {"kind": "relation", "relation_id": rid, "src": src, "dst": dst,
                               "sx_scale": rs.sx_scale, "sy_scale": rs.sy_scale, "changes": list(changes),
                               "provenance": {"engine": "network_engine.slicing", "format": FORMAT}}
    return Block(rid, "relation", cols, meta)


def segments_of(block: Block) -> RelationSegments:
    """RelationSegments rebuilt from a relation block alone."""
    s = block.meta
    return RelationSegments(np.asarray(block.columns["starts"], np.int64), np.asarray(block.columns["stats"], np.float64),
                            float(str(s["sx_scale"])), float(str(s["sy_scale"])))


def _pad(n: int) -> int:
    return (-n) % ALIGN


def _dump(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def _block_bytes(b: Block) -> tuple[bytes, list[dict[str, object]]]:
    out = bytearray()
    cols: list[dict[str, object]] = []
    items = [("__meta__", np.frombuffer(_dump(b.meta), np.uint8))] + sorted(b.columns.items())
    for name, arr in items:
        a = np.asarray(arr)
        dt = a.dtype.newbyteorder("<").str if a.dtype.itemsize > 1 else a.dtype.str
        if dt not in DTYPES:
            raise ValueError(f"column {name!r}: dtype {dt} not supported")
        raw = _le(a)
        cols.append({"name": name, "dtype": dt, "shape": list(a.shape), "offset": len(out), "nbytes": len(raw)})
        out += raw + bytes(_pad(len(raw)))
    return bytes(out), cols


def write(blocks: list[Block]) -> bytes:
    """Serialise blocks (sorted by id, so input order never matters) to one container."""
    body = bytearray(HEADER)
    index: list[dict[str, object]] = []
    for b in sorted(blocks, key=lambda v: v.block_id):
        raw, cols = _block_bytes(b)
        index.append({"id": b.block_id, "kind": b.kind, "offset": len(body), "length": len(raw), "columns": cols})
        body += raw
    footer = _dump({"format": FORMAT, "blocks": index})
    return bytes(body) + footer + len(footer).to_bytes(8, "little") + MAGIC


def read_index(f: BinaryIO) -> dict[str, dict[str, object]]:
    """Footer index by block id (reads the trailer and the footer only)."""
    end = f.seek(0, 2)
    f.seek(end - TRAILER)
    tr = f.read(TRAILER)
    if len(tr) != TRAILER or tr[8:] != MAGIC:
        raise ValueError("not a block container")
    flen = int.from_bytes(tr[:8], "little")
    f.seek(end - TRAILER - flen)
    doc = json.loads(f.read(flen).decode())
    return {str(e["id"]): e for e in doc["blocks"]}


def load_block(f: BinaryIO, block_id: str, index: dict[str, dict[str, object]] | None = None) -> Block:
    """Load one block by id, reading only its own byte range (plus the footer when no index is given)."""
    idx = read_index(f) if index is None else index
    e = idx[block_id]
    f.seek(int(str(e["offset"])))
    raw = f.read(int(str(e["length"])))
    cols: dict[str, npt.NDArray[np.generic]] = {}
    meta: dict[str, object] = {}
    for c in e["columns"]:  # type: ignore[attr-defined]
        off, nb = int(c["offset"]), int(c["nbytes"])
        a = np.frombuffer(raw, np.dtype(c["dtype"]), count=nb // np.dtype(c["dtype"]).itemsize, offset=off)
        if c["name"] == "__meta__":
            meta = json.loads(a.tobytes().decode())
        else:
            cols[str(c["name"])] = a.reshape(c["shape"]).copy()
    return Block(block_id, str(e["kind"]), cols, meta)
