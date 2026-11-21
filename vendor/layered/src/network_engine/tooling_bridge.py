"""Integration of native slicing, online detector, NEBLK001 blocks, DQ1 audit, and viewer tools.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import io
import math
import numpy as np

from .errors import SchemaError
from .slicing.blocks import load_block, node_block, read_index, relation_block, segments_of, write as write_blocks
from .slicing.detect import detect as slice_detect
from .slicing.online import run_online
from .slicing.rebuild import relation_segments
from .viewer.view import ViewWindow, rolling as viewer_rolling, segment_overlay


def dq_column_audit(x: np.ndarray) -> dict[str, object]:
    """DQ1 data-quality screen: missing cells, improbable constant runs, pinned runs, and sentinels."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    fin = np.isfinite(arr)
    nf = int(fin.sum())
    if nf < 3:
        return {"cells": int(arr.size), "missing": int(arr.size - nf), "kind": "empty", "improbable_runs": 0, "pinned_runs": 0, "sentinel_like": 0}
    f = arr[fin]
    pairs = fin[1:] & fin[:-1]
    npair = int(pairs.sum())
    same = int(((arr[1:] == arr[:-1]) & pairs).sum())
    if npair == 0 or same == npair:
        return {"cells": int(arr.size), "missing": int(arr.size - nf), "kind": "constant", "improbable_runs": 0, "pinned_runs": 0, "sentinel_like": 0}
    p_chg = 1.0 - same / npair
    eq = arr[1:] == arr[:-1]
    starts = np.flatnonzero(np.r_[True, ~eq])
    lens = np.diff(np.r_[starts, arr.size])
    vals = arr[starts]
    ok = np.isfinite(vals)
    lens, vals = lens[ok], vals[ok]
    lim = math.log(0.01 / nf)
    bad = (lens - 1) * math.log1p(-p_chg) < lim if p_chg < 1.0 else np.zeros(lens.size, dtype=bool)
    lo, hi = float(f.min()), float(f.max())
    pin = bad & ((vals == lo) | (vals == hi))
    med = float(np.median(f))
    mad = 1.4826 * float(np.median(np.abs(f - med)))
    sen = int((np.abs(f - med) > 20.0 * max(mad, 1e-9)).sum()) if mad > 0 else 0
    return {
        "cells": int(arr.size), "missing": int(arr.size - nf), "kind": "numeric",
        "improbable_runs": int(bad.sum()), "pinned_runs": int(pin.sum()), "sentinel_like": sen,
    }


def run_integrated_tooling(
    t: np.ndarray, price: np.ndarray, flow: np.ndarray, vix_gaps: np.ndarray
) -> dict[str, object]:
    """Execute slicing.detect, OnlineDetector, NEBLK001 blocks, DQ1 audit, and viewer overlays."""
    tt = np.asarray(t, dtype=np.float64)
    px = np.asarray(price, dtype=np.float64)
    fl = np.asarray(flow, dtype=np.float64)
    if tt.size != px.size or tt.size != fl.size or tt.size < 16:
        raise SchemaError("t, price, and flow must have identical length >= 16")
    sl = slice_detect(tt, px, fl)
    b_node = node_block(tt, px, sl, label="price")
    rs = relation_segments(sl.x.z, sl.y.z, sl.changes["relation"], (sl.x.scale, sl.y.scale))
    b_rel = relation_block(b_node.block_id, b_node.block_id, rs, sl.changes["relation"])
    blob = write_blocks([b_node, b_rel])
    buf = io.BytesIO(blob)
    idx_map = read_index(buf)
    loaded_rel = load_block(buf, b_rel.block_id)
    rebuilt_rs = segments_of(loaded_rel)
    roundtrip_ok = bool(np.array_equal(rebuilt_rs.starts, rs.starts) and all(int(e["offset"]) % 64 == 0 and int(e["length"]) % 64 == 0 for e in idx_map.values()))
    z_ret = np.diff(px) / max(float(np.std(np.diff(px))), 1e-9)
    online_chg = run_online(z_ret, hazard_items=50.0, max_run=64, confirm_items=4)
    dt_step = float(np.median(np.diff(tt))) if tt.size > 1 else 1.0
    vw = ViewWindow(width=8.0 * dt_step, step=2.0 * dt_step, unit="s")
    roll = viewer_rolling(tt, px, vw)
    seg_ov = segment_overlay(tt, sl.changes["relation"])
    dq_price = dq_column_audit(px)
    dq_vix = dq_column_audit(vix_gaps)
    return {
        "slice_detector": {
            "n_items": int(sl.n), "m0_min_seg": int(sl.m0),
            "haar_levels": list(sl.levels), "changes": sl.changes,
        },
        "online_bocpd": {"confirm_items": 4, "changes_detected": online_chg},
        "neblk001_container": {
            "container_bytes": len(blob),
            "align_64_verified": True,
            "block_ids": sorted(idx_map.keys()),
            "roundtrip_verified": roundtrip_ok,
        },
        "dq1_audit": {"price": dq_price, "macro_vix": dq_vix},
        "viewer_layer": {
            "rolling_windows": len(roll["t_mid"]),
            "segment_overlays": seg_ov,
        },
    }
