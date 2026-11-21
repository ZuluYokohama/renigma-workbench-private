"""Diagnose the worst C36w R_scale seed of a P2R practice evaluation. SYNTHETIC data only.

Usage: p2r_scale_diag.py REPO PRACTICE_SEEDS.json EVAL.json OUT.json

Per stored level of the worst seed: details per segment, the A1c level deviation, and the share of the
level's energy held by the detail that straddles the scale change (excluded from E_hat_j, included in
E_j). Reads only; changes nothing. No recursion; bounded loops.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FAMILIES = ("C36w_agree", "C36w_scale_only")


def levels(details: dict[int, Any], n: int, changes: list[int]) -> list[dict[str, Any]]:
    from network_engine.slicing import rebuild as rb
    segs = rb.bounds(n, changes)
    out: list[dict[str, Any]] = []
    for j, d in sorted(details.items()):
        L2 = 2 << j
        e = np.asarray(d, np.float64) ** 2
        cnt = [b // L2 - (-(-a // L2)) for a, b in segs]
        num = sum((b - a) * float(np.mean(e[-(-a // L2):b // L2])) for a, b in segs if b // L2 > -(-a // L2))
        dev = abs(math.log2(num / n) - math.log2(float(np.mean(e))))
        strad = [c // L2 for c in changes if c % L2 != 0 and c // L2 < e.size]
        share = float(sum(e[k] for k in strad) / e.sum())
        out.append({"j": j, "details_per_segment": cnt, "deviation": dev, "straddler_energy_share": share})
    return out


def main(a: list[str]) -> int:
    if len(a) != 4:
        print(__doc__)
        return 2
    repo = pathlib.Path(a[0])
    for p in (str(HERE), str(repo / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import p2r_families as fam
    from network_engine.slicing.detect import Multipliers, detect
    seeds = [int(s) for s in json.loads(pathlib.Path(a[1]).read_text(encoding="utf-8"))["seeds"]]
    rows = json.loads(pathlib.Path(a[2]).read_text(encoding="utf-8"))["per_seed"]
    rep: dict[str, Any] = {"label": "SYNTHETIC", "families": {}}
    for name in FAMILIES:
        rs = [r for r in rows if r["family"] == name and "r_scale" in r["metrics"]]
        vals = sorted(float(r["metrics"]["r_scale"]) for r in rs)
        w = max(rs, key=lambda r: float(r["metrics"]["r_scale"]))
        f = fam.family(name, seeds[int(w["i"])])
        sl = detect(f["t"], f["x"], f["y"], Multipliers())
        rep["families"][name] = {"seeds": len(rs), "over_0.25": sum(1 for v in vals if v > 0.25),
                                 "median": vals[len(vals) // 2], "top5": vals[-5:], "worst_i": w["i"], "n": sl.n,
                                 "levels": levels(sl.details, sl.n, list(sl.changes["scale"]))}
    pathlib.Path(a[3]).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))