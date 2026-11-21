"""P2R evaluation harness for criteria/P2R/P2R_CRITERIA.json (locked P2R-v1) with amendment A1
(criteria/P2R/P2R_CRITERIA_A1.json, locked; A1a tolerance, A1b r_count time-rounding limit, A1c R_scale
levels with >= K_MIN details per segment) and amendment A2 (criteria/P2R/P2R_CRITERIA_A2.json, locked;
A2a r_count * sqrt(n) <= c(m), Kolmogorov law at 1% family-wise, replaces A1d; A2b R_scale with the
change-straddling details out of both E_j and E_hat_j). SYNTHETIC data only.

  p2r_eval.py tune     REPO PRACTICE.json OUT.json            every grid trial, practice seeds only
  p2r_eval.py evaluate REPO PRACTICE.json OUT.json            engine defaults, all criteria, practice seeds
  p2r_eval.py freeze   REPO OUT_FREEZE.json                   detector module hashes + engine multipliers
  p2r_eval.py heldout  REPO SEALED.json FREEZE.json OUT.json  the single held-out look
  p2r_eval.py containers REPO PRACTICE.json OUT_DIR           block containers of the first 3 seeds per family

Families come from tools/p2r_families.py (hash checked against the lock). 'tune', 'evaluate' and
'containers' refuse anything but the locked practice list; 'heldout' needs the sealed list, checks the
FREEZE hashes, refuses to run twice and never writes or prints a seed (rows carry an index only).
Bounded loops, no recursion. Workers: env P2R_WORKERS (default 8), CPU only.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import pathlib
import statistics
import sys
from typing import Any, BinaryIO

HERE = pathlib.Path(__file__).resolve().parent
PLAN = HERE.parent
CRIT_REL = "criteria/P2R/P2R_CRITERIA.json"
LOCK_REL = "criteria/P2R/P2R_CRITERIA_LOCK.txt"
AMEND_REL = "criteria/P2R/P2R_CRITERIA_A1.json"
AMEND_LOCK_REL = "criteria/P2R/P2R_CRITERIA_A1_LOCK.txt"
AMEND2_REL = "criteria/P2R/P2R_CRITERIA_A2.json"
AMEND2_LOCK_REL = "criteria/P2R/P2R_CRITERIA_A2_LOCK.txt"
K_MIN = 8  # A1c (kept by A2b), checked against the locked amendment in load_crit
FWER = 0.01  # A2a family-wise false-fail rate, checked against the locked amendment in load_crit
ROUNDING_TRANSFORM = "t*0.001+1e+06u"  # A1b applies to this transform only
GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
PARTS = ("gaps", "scale", "relation")
DETECTOR_MODULES = ("__init__.py", "search.py", "slice.py", "detect.py", "rebuild.py", "online.py", "blocks.py")
LOC_SEED, LOC_MEDIAN, DET_RATE, FA_RATE = 0.01, 0.005, 0.95, 0.05
R_COUNT, R_SCALE, R_VALUE, R_RELATION = 0.02, 0.25, 0.10, 0.10
INV_REL, INV_ABS, DRIFT_MIN, ALIGN_FRAC = 1e-9, 1e-12, 10.0, 0.01
TIME_A, TIME_B_U = (1e-3, 1.0, 60.0, 3600.0), (0.0, 1e6)
VALUE_C, VALUE_D_S = (1e-3, 2.54, 1e3), (0.0, 10.0)
METRIC_KEYS = ("r_count", "r_scale", "r_value", "r_relation")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha(p: pathlib.Path) -> str:
    return sha_bytes(p.read_bytes())


def seed_list_sha(seeds: list[int]) -> str:
    return sha_bytes(json.dumps(seeds, separators=(",", ":")).encode())


def setup(repo: pathlib.Path) -> None:
    """Import paths for the engine under test and the plan tools."""
    for p in (str(HERE), str(repo / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_crit(check_lock: bool = True) -> dict[str, Any]:
    if check_lock:
        sys.path.insert(0, str(HERE))
        import lock_criteria
        cwd = os.getcwd()
        os.chdir(PLAN)
        try:
            bad = (lock_criteria.verify(LOCK_REL) + lock_criteria.verify(AMEND_LOCK_REL)
                   + lock_criteria.verify(AMEND2_LOCK_REL))
        finally:
            os.chdir(cwd)
        if bad:
            raise SystemExit(f"P2R criteria lock mismatch: {bad}")
    crit = dict(json.loads((PLAN / CRIT_REL).read_text(encoding="utf-8")))
    a1 = json.loads((PLAN / AMEND_REL).read_text(encoding="utf-8"))
    if int(a1["amendments"]["A1c_P2R.4_R_scale_levels"]["K_MIN"]) != K_MIN:
        raise SystemExit("harness K_MIN differs from the locked amendment A1")
    a2 = json.loads((PLAN / AMEND2_REL).read_text(encoding="utf-8"))["amendments"]["A2a_P2R.4_r_count_limit"]["values"]
    if float(a2["family_wise_false_fail_rate"]) != FWER or abs(c_of_m(60) / float(a2["c_60"]) - 1.0) > 1e-12:
        raise SystemExit("harness FWER or c(60) differs from the locked amendment A2")
    fam = crit["protocol"]["families_module"]
    if sha(HERE / "p2r_families.py") != fam["sha256"]:
        raise SystemExit("p2r_families.py differs from the locked families module")
    return crit


def read_seeds(p: pathlib.Path) -> list[int]:
    return [int(s) for s in json.loads(p.read_text(encoding="utf-8"))["seeds"]]


# ---------------------------------------------------------------- per seed
def _rel_metrics(f: dict[str, Any], sl: Any, m: dict[str, Any]) -> None:
    from network_engine.slicing import rebuild as rb
    ch = sl.changes["relation"]
    rs = rb.relation_segments(sl.x.z, sl.y.z, ch, (sl.x.scale, sl.y.scale))
    fit = rb.relation_fit(rs)
    m["presence"] = [float(v) for v in fit["presence"].tolist()]
    m["g_hat"] = [float(v) for v in fit["g"].tolist()]
    if len(ch) == f["expect"]["relation"]:
        m["r_relation"] = [v for v in rb.r_relation(rs, list(f["g_true"])) if v is not None]
    if len(ch) == 1:
        m["energy_drift"] = rb.energy_drift(rs)


def metrics(f: dict[str, Any], sl: Any) -> dict[str, Any]:
    """Reconstruction metrics from the slice (design 2.3); r_relation only when the count matches."""
    from network_engine.slicing import rebuild as rb
    m: dict[str, Any] = {"r_count": rb.r_count(f["t"], sl.changes["gaps"]), "n_t": len(f["t"])}
    if sl.x is not None:
        m["r_scale_v1"] = rb.r_scale(sl.details, sl.n, sl.changes["scale"])  # P2R-v1 value, reported only
        m["r_scale_a1"] = r_scale_a1(sl.details, sl.n, sl.changes["scale"])  # A1 value, reported only
        rs = r_scale_a2(sl.details, sl.n, sl.changes["scale"])
        if rs is None:
            m["r_scale_no_level"] = True
        else:
            m["r_scale"] = rs
        if "value_ratio_true" in f:
            m["r_value"] = rb.r_value(sl.x.z, sl.changes["scale"]) / float(f["value_ratio_true"])
    if sl.y is not None:
        _rel_metrics(f, sl, m)
    return m


def r_scale_a1(details: dict[int, Any], n: int, changes: list[int]) -> float | None:
    """A1c: max_j |log2 E_hat_j - log2 E_j| over levels where every segment holds >= K_MIN details.

    E_j and E_hat_j as in rebuild.r_scale (P2R-v1). None when no stored level is scored (a FAIL).
    """
    import numpy as np
    from network_engine.slicing import rebuild as rb
    worst: float | None = None
    segs = rb.bounds(n, changes)
    for j, d in sorted(details.items()):
        L2 = 2 << j
        cnt = [b // L2 - (-(-a // L2)) for a, b in segs]
        e_all = float(np.mean(d * d)) if d.size else 0.0
        if min(cnt) < K_MIN or not e_all > 0.0:
            continue
        num = sum((b - a) * float(np.mean(d[-(-a // L2):b // L2] ** 2)) for a, b in segs)
        den = float(sum(b - a for a, b in segs))
        if num > 0.0:
            v = abs(math.log2(num / den) - math.log2(e_all))
            worst = v if worst is None else max(worst, v)
    return worst


def r_scale_a2(details: dict[int, Any], n: int, changes: list[int]) -> float | None:
    """A2b: as A1c, but E_j is the mean squared detail over the union of the per-segment sets.

    C_s = details fully inside segment s; a change-straddling detail is in no C_s and so in neither
    E_j nor E_hat_j. Levels scored iff every |C_s| >= K_MIN and E_j > 0. None when no level is scored.
    """
    import numpy as np
    from network_engine.slicing import rebuild as rb
    worst: float | None = None
    segs = rb.bounds(n, changes)
    for j, d in sorted(details.items()):
        L2 = 2 << j
        idx = [(-(-a // L2), b // L2) for a, b in segs]
        if min(k1 - k0 for k0, k1 in idx) < K_MIN:
            continue
        sq = [np.asarray(d[k0:k1], np.float64) ** 2 for k0, k1 in idx]
        e_same = float(np.mean(np.concatenate(sq)))
        if not e_same > 0.0:
            continue
        num = sum((b - a) * float(np.mean(q)) for (a, b), q in zip(segs, sq, strict=True))
        den = float(sum(b - a for a, b in segs))
        if num > 0.0:
            v = abs(math.log2(num / den) - math.log2(e_same))
            worst = v if worst is None else max(worst, v)
    return worst


def c_of_m(m: int) -> float:
    """A2a: Kolmogorov quantile with P(any of m null seeds fails) = FWER (Sidak, asymptotic law)."""
    from scipy.stats import kstwobign  # type: ignore[import-untyped]  # no stubs installed
    return float(kstwobign.isf(1.0 - (1.0 - FWER) ** (1.0 / m)))


def r_count_a2(rs: list[dict[str, Any]]) -> dict[str, Any]:
    """A2a judgement for one family: every seed needs r_count * sqrt(n) <= c(m), m = seeds in the run."""
    m = len(rs)
    c = c_of_m(m)
    k = [float(r["metrics"]["r_count"]) * math.sqrt(int(r["metrics"]["n_t"])) for r in rs]
    fails = sum(1 for v in k if v > c)
    return {"worst": max(float(r["metrics"]["r_count"]) for r in rs), "worst_k": max(k), "c": c, "m": m,
            "seeds_failing": fails, "pass": fails == 0}


def run_one(f: dict[str, Any], mult: Any) -> dict[str, Any]:
    """Detection, localisation and metrics for one family instance."""
    from network_engine.slicing.detect import detect
    sl = detect(f["t"], f["x"], f["y"], mult)
    n = sl.n
    loc: dict[str, list[float] | None] = {}
    for part, e in f["expect"].items():
        c = sl.changes[part]
        loc[part] = [abs(i - int(f["i_true"])) / n for i in c] if e > 0 and len(c) == e else None
    return {"family": f["family"], "n": n, "changes": {k: list(v) for k, v in sl.changes.items()},
            "loc": loc, "metrics": metrics(f, sl)}


def mad_scale(v: Any) -> float:
    import numpy as np
    a = np.asarray(v, np.float64)
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def transforms(f: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The P2R.5 transforms of one family instance (identity excluded); u and s from the original."""
    import numpy as np
    t = np.asarray(f["t"], np.float64)
    d = np.diff(t)
    u = float(np.median(d[d > 0]))
    out: list[tuple[str, dict[str, Any]]] = []
    for a in TIME_A:
        for bu in TIME_B_U:
            if a == 1.0 and bu == 0.0:
                continue
            out.append((f"t*{a:g}+{bu:g}u", dict(f) | {"t": a * t + bu * u}))
    if f["x"] is None:
        return out
    for c in VALUE_C:
        for ds in VALUE_D_S:
            g = dict(f)
            for k in ("x", "y"):
                if f[k] is not None:
                    g[k] = c * np.asarray(f[k], np.float64) + ds * mad_scale(f[k])
            out.append((f"v*{c:g}+{ds:g}s", g))
    return out


def _close(a: Any, b: Any, extra: float = 0.0) -> bool:
    """A1a: |b - a| <= max(INV_REL |a|, INV_ABS) (+ the A1b rounding allowance where it applies)."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    if a is None or b is None:
        return a is None and b is None
    fa, fb = float(a), float(b)
    return abs(fb - fa) <= max(INV_REL * abs(fa), INV_ABS) + extra


def rho(t: Any, changes: list[int]) -> float:
    """A1b: ulp(max|t|) * max over gap segments of (k - 1) / S, divided by n."""
    import numpy as np
    from network_engine.slicing import rebuild as rb
    tt = np.asarray(t, np.float64)
    n = int(tt.size)
    best = 0.0
    for a, b in rb.bounds(n, changes):
        span = float(tt[b - 1] - tt[a]) if b - a >= 2 else 0.0
        if span > 0.0:
            best = max(best, (b - 1 - a) / span)
    return float(np.spacing(np.max(np.abs(tt)))) * best / n if n else 0.0


def count_allowance(name: str, f: dict[str, Any], g: dict[str, Any], changes: list[int]) -> float:
    """A1b: 2 rho(t') + TIE_ULPS max(rho(t), rho(t')) for the time-rounding transform, else 0."""
    from network_engine.slicing.slice import TIE_ULPS
    if name != ROUNDING_TRANSFORM:
        return 0.0
    r0, r1 = rho(f["t"], changes), rho(g["t"], changes)
    return 2.0 * r1 + TIE_ULPS * max(r0, r1)


def invariance(f: dict[str, Any], base: dict[str, Any], mult: Any) -> dict[str, Any]:
    """P2R.5 for one instance (A1): indices exact, metrics to max(1e-9 |ref|, 1e-12), A1b for r_count."""
    fails: list[dict[str, Any]] = []
    worst = 0.0
    for name, g in transforms(f):
        r = run_one(g, mult)
        idx_ok = r["changes"] == base["changes"]
        extra = count_allowance(name, f, g, list(base["changes"]["gaps"]))
        bad = [k for k in METRIC_KEYS if (k in base["metrics"]) != (k in r["metrics"])
               or (k in base["metrics"] and not _close(base["metrics"][k], r["metrics"][k],
                                                      extra if k == "r_count" else 0.0))]
        for k in METRIC_KEYS:
            if k in base["metrics"] and k in r["metrics"] and not isinstance(base["metrics"][k], list):
                ref = float(base["metrics"][k])
                dv = abs(float(r["metrics"][k]) - ref)
                worst = max(worst, dv / abs(ref) if ref != 0.0 else dv)
        if not idx_ok or bad:
            fails.append({"transform": name, "indices_equal": idx_ok, "metrics_differ": bad})
    return {"n_transforms": len(transforms(f)), "fails": fails, "worst_rel_scalar": worst}


# ---------------------------------------------------------------- blocks (P2R.11-13)
class Tracked(io.BytesIO):
    """Read-tracking file: records every (start, end) byte range read."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.ranges: list[tuple[int, int]] = []

    def read(self, size: int | None = -1, /) -> bytes:
        start = self.tell()
        out = super().read(size)
        self.ranges.append((start, start + len(out)))
        return out


def build_blocks(f: dict[str, Any], mult: Any, labels: tuple[str, str] = ("x", "y")) -> dict[str, Any]:
    """Node blocks (x, and y when present) and relations y on x and x on y, with in-memory rebuilds."""
    from network_engine.slicing import blocks as bk
    from network_engine.slicing import rebuild as rb
    from network_engine.slicing.detect import detect
    t, x, y = f["t"], f["x"], f["y"]
    slx = detect(t, x, y, mult)
    nodes = [bk.node_block(t, x, slx, labels[0])]
    rels: list[tuple[Any, Any]] = []
    if y is not None and slx.x is not None and slx.y is not None:
        sly = detect(t, y, x, mult)
        nodes.append(bk.node_block(t, y, sly, labels[1]))
        sx, sy = nodes[0].block_id, nodes[1].block_id
        for sl, src, dst in ((slx, sx, sy), (sly, sy, sx)):
            if sl.x is None or sl.y is None:
                continue
            ch = sl.changes["relation"]
            rs = rb.relation_segments(sl.x.z, sl.y.z, ch, (sl.x.scale, sl.y.scale))
            rels.append((bk.relation_block(src, dst, rs, ch), rs))
    return {"nodes": nodes, "rels": rels}


def rebuild_of(rs: Any, g_true: list[float] | None) -> dict[str, Any]:
    from network_engine.slicing import rebuild as rb
    fit = rb.relation_fit(rs)
    out: dict[str, Any] = {k: v.tobytes() for k, v in sorted(fit.items())}
    out["starts"] = rs.starts.tobytes()
    out["drift"] = repr(rb.energy_drift(rs))
    if g_true is not None and len(g_true) == rs.starts.size:
        out["r_relation"] = repr(rb.r_relation(rs, g_true))
    return out


def _same_block(a: Any, b: Any) -> bool:
    if a.block_id != b.block_id or a.kind != b.kind or a.meta != json.loads(json.dumps(b.meta)):
        return False
    if sorted(a.columns) != sorted(b.columns):
        return False
    return all(a.columns[k].dtype == b.columns[k].dtype and a.columns[k].shape == b.columns[k].shape
               and a.columns[k].tobytes() == b.columns[k].tobytes() for k in a.columns)


def _aligned(index: dict[str, dict[str, Any]]) -> bool:
    from network_engine.slicing.blocks import ALIGN
    return all((int(e["offset"]) + int(c["offset"])) % ALIGN == 0 for e in index.values() for c in e["columns"])


def roundtrip(f: dict[str, Any], mult: Any) -> dict[str, Any]:
    """P2R.11 (every block), P2R.12 (single relation load, pairs) and P2R.13 (stable ids)."""
    from network_engine.slicing import blocks as bk
    bl = build_blocks(f, mult)
    allb = bl["nodes"] + [b for b, _ in bl["rels"]]
    data = bk.write(allb)
    fh = io.BytesIO(data)
    index = bk.read_index(fh)
    ok11 = _aligned(index) and all(_same_block(bk.load_block(fh, b.block_id, index), b) for b in allb)
    g_true = list(f["g_true"]) if f["y"] is not None else None
    for i, (b, rs) in enumerate(bl["rels"]):
        loaded = bk.segments_of(bk.load_block(io.BytesIO(data), b.block_id))
        ok11 = ok11 and rebuild_of(loaded, g_true if i == 0 else None) == rebuild_of(rs, g_true if i == 0 else None)
    out: dict[str, Any] = {"p11": ok11, "n_blocks": len(allb), "container_sha256": sha_bytes(data)}
    if bl["rels"]:
        out["p12"] = single_load(data, index, bl["rels"][0][0], bl["rels"][0][1], g_true)
    out["p13"] = stable_ids(f, mult, data, allb)
    return out


def single_load(data: bytes, index: dict[str, dict[str, Any]], rel: Any, rs: Any, g_true: list[float] | None) -> dict[str, Any]:
    from network_engine.slicing import blocks as bk
    tf = Tracked(data)
    got = bk.load_block(tf, rel.block_id)
    e = index[rel.block_id]
    lo, hi = int(e["offset"]), int(e["offset"]) + int(e["length"])
    flen = int.from_bytes(data[-bk.TRAILER:-8], "little") + bk.TRAILER
    foot = (len(data) - flen, len(data))
    nread = sum(b - a for a, b in tf.ranges)
    inside = all((lo <= a and b <= hi) or (foot[0] <= a and b <= foot[1]) for a, b in tf.ranges)
    same = _same_block(got, rel) and rebuild_of(bk.segments_of(got), g_true) == rebuild_of(rs, g_true)
    return {"ok": nread <= (hi - lo) + flen and inside and same, "bytes_read": nread, "block_len": hi - lo, "footer_len": flen}


def stable_ids(f: dict[str, Any], mult: Any, data: bytes, allb: list[Any]) -> dict[str, Any]:
    from network_engine.slicing import blocks as bk
    again = bk.write(build_blocks(f, mult)["nodes"] + [b for b, _ in build_blocks(f, mult)["rels"]])
    ren = build_blocks(f, mult, ("renamed_b", "renamed_a"))
    ren_list = list(reversed(ren["nodes"] + [b for b, _ in ren["rels"]]))
    ids = sorted(b.block_id for b in allb)
    ok = again == data and sorted(b.block_id for b in ren_list) == ids
    ok = ok and sorted(bk.read_index(io.BytesIO(bk.write(ren_list)))) == ids
    return {"ok": ok, "rebuild_byte_identical": again == data}


# ---------------------------------------------------------------- jobs
def _job_tune(arg: tuple[str, str, int, int]) -> dict[str, Any]:
    repo, name, i, seed = arg
    setup(pathlib.Path(repo))
    import p2r_families as fam
    from network_engine.slicing.detect import Multipliers
    f = fam.family(name, seed)
    rows = {}
    for m in GRID:
        r = run_one(f, Multipliers(m, m, m))
        rows[repr(m)] = {"changes": r["changes"], "loc": r["loc"]}
    return {"family": name, "i": i, "expect": f["expect"], "trials": rows}


def _job_eval(arg: tuple[str, str, int, int]) -> dict[str, Any]:
    repo, name, i, seed = arg
    setup(pathlib.Path(repo))
    import p2r_families as fam
    from network_engine.slicing.detect import Multipliers
    f = fam.family(name, seed)
    mult = Multipliers()
    r = run_one(f, mult)
    r["i"] = i
    r["expect"] = f["expect"]
    r["invariance"] = invariance(f, r, mult)
    r["blocks"] = roundtrip(f, mult)
    return r


def pool_map(fn: Any, args: list[tuple[str, str, int, int]]) -> list[dict[str, Any]]:
    w = int(os.environ.get("P2R_WORKERS", "8"))
    if w <= 1:
        return [fn(a) for a in args]
    with mp.get_context("spawn").Pool(w) as p:
        return list(p.map(fn, args, chunksize=1))


def jobs(repo: pathlib.Path, seeds: list[int]) -> list[tuple[str, str, int, int]]:
    setup(repo)
    import p2r_families as fam
    return [(str(repo), name, i, s) for name in fam.ALL for i, s in enumerate(seeds)]


# ---------------------------------------------------------------- judgement
def part_table(rows: list[dict[str, Any]], part: str, key: str) -> dict[str, Any]:
    """Per family where 'part' is judged: rate and median localisation for one trial key."""
    fams: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if part in r["expect"]:
            fams.setdefault(r["family"], []).append(r)
    out: dict[str, Any] = {}
    for name, rs in sorted(fams.items()):
        e = int(rs[0]["expect"][part])
        tr = [r["trials"][key] if key else r for r in rs]
        if e == 0:
            fa = sum(1 for x in tr if len(x["changes"][part]) > 0) / len(tr)
            out[name] = {"expect": 0, "false_alarm": fa, "pass": fa <= FA_RATE}
            continue
        locs = [v for x in tr for v in (x["loc"][part] or [])]
        det = sum(1 for x in tr if x["loc"][part] is not None and max(x["loc"][part]) <= LOC_SEED) / len(tr)
        med = statistics.median(locs) if locs else math.inf
        out[name] = {"expect": e, "detection": det, "median_loc": med,
                     "pass": det >= DET_RATE and med <= LOC_MEDIAN}
    return out


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tuning selection: per part, the lower median of the passing grid values."""
    out: dict[str, Any] = {}
    for part in PARTS:
        trials = {repr(m): part_table(rows, part, repr(m)) for m in GRID}
        passing = [m for m in GRID if all(v["pass"] for v in trials[repr(m)].values())]
        chosen = passing[(len(passing) - 1) // 2] if passing else None
        out[part] = {"trials": trials, "passing": passing, "chosen": chosen}
    return out


def _fam_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["family"], []).append(r)
    return out


def detection_judgement(rows: list[dict[str, Any]], change: tuple[str, ...]) -> dict[str, Any]:
    """P2R.1-P2R.3 on whole seeds (every run part)."""
    out: dict[str, Any] = {}
    for name, rs in sorted(_fam_rows(rows).items()):
        if name in change:
            ok = [all(len(r["changes"][p]) == e and (e == 0 or max(r["loc"][p] or [math.inf]) <= LOC_SEED)
                      for p, e in r["expect"].items()) for r in rs]
            locs = [v for r in rs for p, e in r["expect"].items() if e > 0 for v in (r["loc"][p] or [])]
            med = statistics.median(locs) if locs else math.inf
            rate = sum(ok) / len(ok)
            out[name] = {"P2R.1_detection": rate, "P2R.3_median_loc": med,
                         "P2R.3_max_loc": max(locs) if locs else None,
                         "pass": rate >= DET_RATE and med <= LOC_MEDIAN}
        else:
            fa = sum(1 for r in rs if any(len(r["changes"][p]) > 0 for p in r["expect"])) / len(rs)
            out[name] = {"P2R.2_false_alarm": fa, "pass": fa <= FA_RATE}
    return out


def _worst(rs: list[dict[str, Any]], key: str) -> float | None:
    vals: list[float] = []
    for r in rs:
        v = r["metrics"].get(key)
        if isinstance(v, list):
            vals.extend(float(x) for x in v)
        elif v is not None:
            vals.append(abs(float(v) - 1.0) if key == "r_value" else float(v))
    return max(vals) if vals else None


def reconstruction_judgement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lim = {"r_scale": R_SCALE, "r_value": R_VALUE, "r_relation": R_RELATION}
    out: dict[str, Any] = {}
    for name, rs in sorted(_fam_rows(rows).items()):
        fam: dict[str, Any] = {"r_count": r_count_a2(rs)}
        info: dict[str, Any] = {"r_count_vs_0.02": _worst(rs, "r_count")}
        for k in ("r_scale_v1", "r_scale_a1"):
            w = _worst(rs, k)
            if w is not None:
                info[k] = w
        fam["reported_not_judged"] = info
        for k, b in lim.items():
            w = _worst(rs, k)
            if w is not None:
                fam[k] = {"worst": w, "pass": w <= b}
        rel = [r for r in rs if "relation" in r["expect"]]
        fam["r_relation_judged_seeds"] = sum(1 for r in rel if "r_relation" in r["metrics"])
        nolev = sum(1 for r in rs if r["metrics"].get("r_scale_no_level"))
        if nolev:
            fam["r_scale_no_level"] = {"seeds": nolev, "pass": False}
        out[name] = fam
    return out


def extras_judgement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """C30w presence/drift and C36w alignment rates (reported; judged at the P2R.1 rate)."""
    fr = _fam_rows(rows)
    c30 = fr.get("C30w_relation_abrupt", [])
    ok30 = [len(r["metrics"]["presence"]) == 2 and r["metrics"]["presence"][0] > 0 >= r["metrics"]["presence"][1]
            and r["metrics"].get("energy_drift", 0.0) > DRIFT_MIN for r in c30]
    out: dict[str, Any] = {"C30w_presence_drift_rate": sum(ok30) / max(len(ok30), 1)}
    want = {"C36w_agree": (True, "relation"), "C36w_relation_only": (False, "relation"), "C36w_scale_only": (False, "scale")}
    for name, (aligned, need) in want.items():
        rs = fr.get(name, [])
        ok = [aligned_of(r) == aligned and len(r["changes"][need]) > 0 for r in rs]
        out[name + "_rate"] = sum(ok) / max(len(ok), 1)
    out["pass"] = all(v >= DET_RATE for k, v in out.items() if k.endswith("rate"))
    return out


def aligned_of(r: dict[str, Any]) -> bool:
    tol = ALIGN_FRAC * r["n"]
    return any(abs(a - b) <= tol for a in r["changes"]["scale"] for b in r["changes"]["relation"])


def summary(rows: list[dict[str, Any]], change: tuple[str, ...]) -> dict[str, Any]:
    det = detection_judgement(rows, change)
    rec = reconstruction_judgement(rows)
    ext = extras_judgement(rows)
    inv_fail = [{"family": r["family"], "i": r["i"], "fails": r["invariance"]["fails"]} for r in rows if r["invariance"]["fails"]]
    p11 = all(r["blocks"]["p11"] for r in rows)
    p12 = [r["blocks"]["p12"]["ok"] for r in rows if "p12" in r["blocks"]]
    p13 = all(r["blocks"]["p13"]["ok"] for r in rows)
    res: dict[str, Any] = {"P2R.1-3": det, "P2R.4": rec, "extras": ext,
           "P2R.5": {"seeds_failing": len(inv_fail), "seeds": len(rows), "pass": not inv_fail,
                     "worst_rel_scalar": max(r["invariance"]["worst_rel_scalar"] for r in rows),
                     "fail_transforms": sorted({x["transform"] for f in inv_fail for x in f["fails"]})},
           "P2R.11": {"pass": p11}, "P2R.12": {"pass": bool(p12) and all(p12), "n": len(p12)}, "P2R.13": {"pass": p13}}
    res["pass_1_3"] = all(v["pass"] for v in det.values())
    res["pass_4"] = all(m["pass"] for f in rec.values() for m in f.values() if isinstance(m, dict) and "pass" in m)
    return res


# ---------------------------------------------------------------- commands
def check_practice(crit: dict[str, Any], seeds: list[int]) -> None:
    if seed_list_sha(seeds) != crit["practice"]["seed_list_sha256"]:
        raise SystemExit("this command uses the locked practice seeds only")


def cmd_tune(repo: pathlib.Path, seeds_p: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    crit = load_crit()
    seeds = read_seeds(seeds_p)
    check_practice(crit, seeds)
    rows = pool_map(_job_tune, jobs(repo, seeds))
    sel = select(rows)
    rep = {"label": "SYNTHETIC test data only", "mode": "tune", "grid": list(GRID), "n_seeds": len(seeds),
           "seed_list_sha256": seed_list_sha(seeds), "selection": sel, "per_seed": rows,
           "detector_sha256": detector_hashes(repo), "harness_sha256": sha(pathlib.Path(__file__))}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    return {p: {"passing": sel[p]["passing"], "chosen": sel[p]["chosen"]} for p in PARTS}


def evaluate(repo: pathlib.Path, seeds: list[int], mode: str) -> dict[str, Any]:
    setup(repo)
    import p2r_families as fam
    from network_engine.slicing.detect import Multipliers
    rows = pool_map(_job_eval, jobs(repo, seeds))
    return {"label": "SYNTHETIC test data only", "mode": mode, "n_seeds": len(seeds),
            "seed_list_sha256": seed_list_sha(seeds), "multipliers": vars(Multipliers()),
            "detector_sha256": detector_hashes(repo), "harness_sha256": sha(pathlib.Path(__file__)),
            "criteria_sha256": criteria_hashes(), "summary": summary(rows, tuple(fam.CHANGE)), "per_seed": rows}


def criteria_hashes() -> dict[str, str]:
    return {CRIT_REL: sha(PLAN / CRIT_REL), AMEND_REL: sha(PLAN / AMEND_REL), AMEND2_REL: sha(PLAN / AMEND2_REL)}


def detector_hashes(repo: pathlib.Path) -> dict[str, str]:
    d = repo / "src" / "network_engine" / "slicing"
    return {m: sha(d / m) for m in DETECTOR_MODULES}


def cmd_freeze(repo: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    setup(repo)
    from network_engine.slicing.detect import Multipliers
    fz = {"label": "P2R FREEZE (written before the held-out look)", "multipliers": vars(Multipliers()),
          "detector_sha256": detector_hashes(repo), "harness_sha256": sha(pathlib.Path(__file__)),
          "families_sha256": sha(HERE / "p2r_families.py"), "criteria_sha256": criteria_hashes()}
    out.write_text(json.dumps(fz, indent=1, sort_keys=True), encoding="utf-8")
    return fz


def cmd_heldout(repo: pathlib.Path, sealed: pathlib.Path, freeze: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    if out.exists() or out.with_suffix(".started").exists():
        raise SystemExit("the held-out look has already been run; it is never re-run")
    crit = load_crit()
    setup(repo)
    from network_engine.slicing.detect import Multipliers
    fz = json.loads(freeze.read_text(encoding="utf-8"))
    if fz["detector_sha256"] != detector_hashes(repo) or fz["multipliers"] != vars(Multipliers()):
        raise SystemExit("detector modules or multipliers differ from FREEZE")
    if fz["criteria_sha256"] != criteria_hashes():
        raise SystemExit("criteria or amendment differ from FREEZE")
    if fz["harness_sha256"] != sha(pathlib.Path(__file__)) or fz["families_sha256"] != sha(HERE / "p2r_families.py"):
        raise SystemExit("harness or families module differs from FREEZE")
    if sha(sealed) != crit["held_out"]["file_sha256"]:
        raise SystemExit("sealed seed file hash differs from the lock")
    seeds = read_seeds(sealed)
    if seed_list_sha(seeds) != crit["held_out"]["seed_list_sha256"]:
        raise SystemExit("sealed seed list hash differs from the lock")
    out.with_suffix(".started").write_text("started\n", encoding="utf-8")
    rep = evaluate(repo, seeds, "heldout")
    rep["freeze_sha256"] = sha(freeze)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    return dict(rep["summary"])


def cmd_containers(repo: pathlib.Path, seeds_p: pathlib.Path, out_dir: pathlib.Path) -> dict[str, str]:
    check_practice(load_crit(), read_seeds(seeds_p))
    setup(repo)
    import p2r_families as fam
    from network_engine.slicing import blocks as bk
    from network_engine.slicing.detect import Multipliers
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in fam.ALL:
        for i, s in enumerate(read_seeds(seeds_p)[:3]):
            bl = build_blocks(fam.family(name, s), Multipliers())
            data = bk.write(bl["nodes"] + [b for b, _ in bl["rels"]])
            (out_dir / f"{name}_{i}.neblk").write_bytes(data)
            hashes[f"{name}_{i}"] = sha_bytes(data)
    return hashes


def write_eval(rep: dict[str, Any], out: pathlib.Path) -> None:
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")


def main(a: list[str]) -> int:
    if len(a) == 4 and a[0] == "tune":
        res: Any = cmd_tune(pathlib.Path(a[1]), pathlib.Path(a[2]), pathlib.Path(a[3]))
    elif len(a) == 4 and a[0] == "evaluate":
        crit = load_crit()
        seeds = read_seeds(pathlib.Path(a[2]))
        check_practice(crit, seeds)
        rep = evaluate(pathlib.Path(a[1]), seeds, "practice")
        write_eval(rep, pathlib.Path(a[3]))
        res = rep["summary"]
    elif len(a) == 3 and a[0] == "freeze":
        res = cmd_freeze(pathlib.Path(a[1]), pathlib.Path(a[2]))
    elif len(a) == 5 and a[0] == "heldout":
        res = cmd_heldout(pathlib.Path(a[1]), pathlib.Path(a[2]), pathlib.Path(a[3]), pathlib.Path(a[4]))
    elif len(a) == 4 and a[0] == "containers":
        res = cmd_containers(pathlib.Path(a[1]), pathlib.Path(a[2]), pathlib.Path(a[3]))
    else:
        print(__doc__)
        return 2
    print(json.dumps(res, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
