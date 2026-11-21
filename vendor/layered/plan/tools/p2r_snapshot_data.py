"""Export SYNTHETIC P2R viewer-snapshot data (one practice seed of one family) as JSON.

p2r_snapshot_data.py REPO PRACTICE_SEEDS.json FAMILY INDEX OUT.json

Synthetic only: refuses anything but the locked practice seed list. Output carries the engine's own
detected changes, the stored Haar levels with per-segment detail energy, the per-segment relation fit,
and a DQ flag MOCK (positions where synthetic defects are drawn; no DQ detector exists yet).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import p2r_eval as pe


def _downsample(n: int, cap: int) -> list[int]:
    step = max(1, math.ceil(n / cap))
    return list(range(0, n, step))


def _levels(details: dict[int, Any], segs: list[tuple[int, int]]) -> list[dict[str, Any]]:
    import numpy as np
    out = []
    for j, d in sorted(details.items()):
        L2 = 2 << j
        rows = []
        for a, b in segs:
            k0, k1 = -(-a // L2), b // L2
            q = np.asarray(d[k0:k1], np.float64) ** 2
            rows.append({"start": a, "end": b, "n_details": int(k1 - k0),
                         "energy": float(q.mean()) if q.size else None})
        out.append({"j": j, "block": 1 << j, "segments": rows})
    return out


def _dq_mock(n: int) -> list[dict[str, Any]]:
    """Fixed fractional positions; drawn as overlay only, never applied to the analysed data."""
    def span(f0: float, f1: float) -> tuple[int, int]:
        return int(f0 * n), int(f1 * n)
    s, r, c = span(0.12, 0.121), span(0.33, 0.36), span(0.71, 0.73)
    return [{"flag": "DECLARED_NULL", "start": s[0], "end": s[1]},
            {"flag": "IMPROBABLE_RUN", "start": r[0], "end": r[1]},
            {"flag": "CLIP_AFTER_STEEP_APPROACH", "start": c[0], "end": c[1]},
            {"flag": "EMPTY_CHANNEL (index only)", "start": 0, "end": n, "channel": "z3 (mock)"}]


def main(a: list[str]) -> None:
    repo, seeds_p, fam, idx, out = pathlib.Path(a[0]), pathlib.Path(a[1]), a[2], int(a[3]), pathlib.Path(a[4])
    pe.setup(repo)
    seeds = pe.read_seeds(seeds_p)
    pe.check_practice(pe.load_crit(), seeds)
    from network_engine.slicing import rebuild as rb
    from network_engine.slicing.detect import detect
    from p2r_families import family
    f = family(fam, seeds[idx])
    sl = detect(f["t"], f["x"], f["y"])
    n = sl.n
    keep = _downsample(n, 4000)
    rec: dict[str, Any] = {
        "label": "SYNTHETIC - P2R practice family, not client data; DQ overlay is a MOCK",
        "family": fam, "practice_seed_index": idx, "seed": seeds[idx], "n": n,
        "i_true": f.get("i_true"), "g_true": f.get("g_true"),
        "t": [float(f["t"][i]) for i in keep], "x": [float(f["x"][i]) for i in keep],
        "y": [float(f["y"][i]) for i in keep] if f["y"] is not None else None,
        "changes": {k: [int(v) for v in c] for k, c in sl.changes.items()},
        "t_of_change": {k: [float(f["t"][v]) for v in c] for k, c in sl.changes.items()},
    }
    sc = sl.changes.get("scale", [])
    rec["levels"] = _levels(sl.details, rb.bounds(n, sc))
    if sl.y is not None:
        rc = sl.changes["relation"]
        fit = rb.relation_fit(rb.relation_segments(sl.x.z, sl.y.z, rc, (sl.x.scale, sl.y.scale)))
        rec["relation"] = [{"start": a, "end": b, "t0": float(f["t"][a]), "t1": float(f["t"][b - 1]),
                            "g": float(fit["g"][i]), "weight": float(fit["weight"][i])}
                           for i, (a, b) in enumerate(rb.bounds(n, rc))]
    rec["dq_mock"] = _dq_mock(n)
    for m in rec["dq_mock"]:
        m["t0"], m["t1"] = float(f["t"][m["start"]]), float(f["t"][min(m["end"], n) - 1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec), encoding="utf-8")
    print("ok", fam, "n", n, "changes", rec["changes"])


if __name__ == "__main__":
    main(sys.argv[1:])