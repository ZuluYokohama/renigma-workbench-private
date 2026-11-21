"""DQ1 audit (read only): how ingest treats declared nulls, and sentinel / run / clipping patterns in examples.

  dq_audit_scan.py REPO EXAMPLES_DIR OUT.json

Parses every LAS, delimited text (csv/tsv/txt/dat) and SQL dump under EXAMPLES_DIR with the viewer
ingest as it is today (no change to ingest) and writes per-format COUNTS ONLY: no file names, no
column names, no stream values. The only values written are declared constants (LAS ~W NULL, SQL
column DEFAULT numbers) and run / count statistics. Every rule is data-derived or dimensionless:
  identical run improbable: n_f * (1 - p_change)^(L - 1) < 0.01 (p_change = column's own change rate)
  pinned run: an improbable run at the column's own min or max; steep approach: the step into it
    exceeds the 99th percentile of the column's own |steps|
  sentinel-like: a value repeated >= 3 times, equal to the column min or max, > 20 robust spreads
    (1.4826 MAD, else IQR / 1.349) from the median and > 10 spreads from every other value
Workers: env DQ_WORKERS (default 6), CPU only. Bounded loops, no recursion.
"""
from __future__ import annotations

import importlib
import json
import math
import multiprocessing as mp
import os
import pathlib
import re
import sys
from typing import Any

import numpy as np

TEXT_EXT = (".csv", ".tsv", ".txt", ".dat")
CLASSIC = (-999.25, -999.0, -9999.0, 9999.0, 99999.0, -99999.0, 999.25, -999.99)
RARE = 0.01
NULL_KEY = re.compile(r"null|missing|absent|no.?data|fill|invalid|dummy|sentinel", re.I)
SENTINEL_SHAPE = re.compile(r"^-?9{3,}(?:\.\d+)?$")  # -999, -9999.9, 99999 ...: reported by value; others only counted
DEFAULT = re.compile(r"\bDEFAULT\s+\(?\s*'?(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'?", re.I)


def ingest() -> Any:
    return importlib.import_module("network_engine.viewer.ingest")


def runs(x: Any) -> tuple[Any, Any, Any]:
    """Run starts, lengths and values of identical consecutive finite values (NaN breaks a run)."""
    eq = x[1:] == x[:-1]
    starts = np.flatnonzero(np.r_[True, ~eq])
    lens = np.diff(np.r_[starts, x.size])
    vals = x[starts]
    ok = np.isfinite(vals)
    return starts[ok], lens[ok], vals[ok]


def spread(f: Any) -> float:
    med = float(np.median(f))
    s = 1.4826 * float(np.median(np.abs(f - med)))
    if not s > 0.0:
        q1, q3 = np.percentile(f, [25.0, 75.0])
        s = float(q3 - q1) / 1.349
    return s


def sentinels(f: Any) -> list[float]:
    s = spread(f)
    if not s > 0.0:
        return []
    med, out = float(np.median(f)), []
    u, c = np.unique(f, return_counts=True)
    for v, k, i in ((float(u[0]), int(c[0]), 0), (float(u[-1]), int(c[-1]), u.size - 1)):
        if k < 3 or abs(v - med) <= 20.0 * s or u.size < 2:
            continue
        other = float(u[1]) if i == 0 else float(u[-2])
        if abs(v - other) > 10.0 * s:
            out.append(v)
    return out


def column_stats(x: Any) -> dict[str, Any]:
    """Counts for one numeric column (float array, NaN = missing)."""
    fin = np.isfinite(x)
    nf = int(fin.sum())
    r: dict[str, Any] = {"cells": int(x.size), "missing": int(x.size - nf)}
    if nf < 3:
        r["kind"] = "empty"
        return r
    f = x[fin]
    pairs = fin[1:] & fin[:-1]
    npair = int(pairs.sum())
    same = int(((x[1:] == x[:-1]) & pairs).sum())
    if npair == 0 or same == npair:
        r["kind"] = "constant"
        return r
    p = 1.0 - same / npair
    st, ln, vals = runs(x)
    lim = math.log(RARE / nf)
    bad = (ln - 1) * math.log1p(-p) < lim if p < 1.0 else np.zeros(ln.size, bool)
    lo, hi = float(f.min()), float(f.max())
    pin = bad & ((vals == lo) | (vals == hi))
    steps = np.abs(np.diff(x))[pairs]
    q99 = float(np.percentile(steps, 99.0)) if steps.size else 0.0
    steep = 0
    for s0 in st[pin][:10000]:
        if s0 > 0 and np.isfinite(x[s0 - 1]) and abs(float(x[s0]) - float(x[s0 - 1])) > q99:
            steep += 1
    sen = sentinels(f)
    r.update({"kind": "numeric", "improbable_runs": int(bad.sum()),
              "max_improbable_run": int(ln[bad].max()) if bad.any() else 0,
              "pinned_runs": int(pin.sum()), "pinned_steep": steep,
              "sentinel_like": len(sen), "sentinel_is_range_end": int(any(v in (lo, hi) for v in sen)),
              "classic": {str(c): int((f == c).sum()) for c in CLASSIC if (f == c).any()}})
    return r

def numeric(cols: dict[str, Any]) -> list[Any]:
    return [np.asarray(a, np.float64) for a in cols.values() if getattr(a, "dtype", object) != object]


def scan_las(path: str) -> dict[str, Any]:
    ing = ingest()
    meta, fh = ing._las_header(path)
    if fh is not None:
        fh.close()
    null = meta["null"]
    _, masked, _ = ing.read_las(path)
    out: dict[str, Any] = {"null": null, "columns": [], "masked": 0, "exact": 0, "near_miss": 0, "text_missing": 0}
    raw = masked
    if null is not None:
        orig = ing._las_header

        def no_null(p: str) -> Any:
            m, f = orig(p)
            m["null"] = None
            return m, f
        ing._las_header = no_null
        try:
            _, raw, _ = ing.read_las(path)
        finally:
            ing._las_header = orig
    for k, a in masked.items():
        if getattr(a, "dtype", object) == object:
            continue
        m, r = np.asarray(a, np.float64), np.asarray(raw[k], np.float64)
        if r.dtype == m.dtype and r.size == m.size and null is not None:
            mk = np.isnan(m) & ~np.isnan(r)
            out["masked"] += int(mk.sum())
            out["exact"] += int((r == null).sum())
            out["near_miss"] += int((mk & (r != null)).sum())
        out["text_missing"] += int(np.isnan(r).sum())
        out["columns"].append(column_stats(m))
    return out


def scan_text(path: str) -> dict[str, Any]:
    ing = ingest()
    if ing._is_binary(path):
        return {"skipped": "binary"}
    meta, cols, _ = ing.read_delimited(path)
    keys = [k for k in meta.get("header_keys", []) if NULL_KEY.search(k)]
    return {"null_keys": len(keys), "columns": [column_stats(a) for a in numeric(cols)]}


def sql_ddl(path: str) -> dict[str, Any]:
    ing = ingest()
    cols, notnull, inside = 0, 0, False
    defaults: dict[str, int] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not inside:
                inside = bool(ing._CREATE.match(line)) and not line.rstrip().endswith(";")
                continue
            if re.match(r"\s*\)", line):
                inside = False
                continue
            cols += 1
            notnull += int(bool(re.search(r"\bNOT\s+NULL\b", line, re.I)))
            m = DEFAULT.search(line)
            if m:
                key = m.group(1) if SENTINEL_SHAPE.match(m.group(1)) else "other (not sentinel-shaped)"
                defaults[key] = defaults.get(key, 0) + 1
    return {"ddl_column_lines": cols, "not_null": notnull, "default_numeric": defaults}


def scan_sql(path: str) -> dict[str, Any]:
    ing = ingest()
    tabs, _ = ing.read_sql_dump(path)
    out: dict[str, Any] = {"tables": len(tabs), "columns": [], **sql_ddl(path)}
    for t in sorted(tabs):
        if tabs[t]["rows"]:
            _, cols, _, _ = ing._sql_table(tabs[t])
            out["columns"] += [column_stats(a) for a in numeric(cols)]
    return out


def scan(path: str) -> tuple[str, dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()
    fmt = "text" if ext in TEXT_EXT else ext.lstrip(".")
    try:
        fn = {"las": scan_las, "text": scan_text, "sql": scan_sql}[fmt]
        return ext.lstrip("."), fn(path)
    except Exception as e:  # noqa: BLE001  # one odd file must not stop the audit; recorded as a count
        return ext.lstrip("."), {"error": type(e).__name__}

def add_columns(agg: dict[str, Any], cols: list[dict[str, Any]]) -> None:
    for c in cols:
        agg["cells"] += c["cells"]
        agg["missing_cells"] += c["missing"]
        agg["columns_" + c["kind"]] += 1
        if c["kind"] != "numeric":
            continue
        for key, src in (("with_improbable_run", "improbable_runs"), ("with_pinned_run", "pinned_runs"),
                         ("with_pinned_steep_approach", "pinned_steep"), ("with_sentinel_like", "sentinel_like"),
                         ("sentinel_at_range_end", "sentinel_is_range_end")):
            agg["columns_" + key] += int(c[src] > 0)
        agg["improbable_runs"] += c["improbable_runs"]
        agg["pinned_runs"] += c["pinned_runs"]
        agg["max_improbable_run"] = max(agg["max_improbable_run"], c["max_improbable_run"])
        for k, v in c["classic"].items():
            e = agg["classic_constants"].setdefault(k, {"columns": 0, "cells": 0})
            e["columns"] += 1
            e["cells"] += v


def new_agg() -> dict[str, Any]:
    keys = ("files", "files_parsed", "files_skipped_binary", "files_error", "cells", "missing_cells", "columns_numeric",
            "columns_constant", "columns_empty", "columns_with_improbable_run", "columns_with_pinned_run",
            "columns_with_pinned_steep_approach", "columns_with_sentinel_like", "columns_sentinel_at_range_end",
            "improbable_runs", "pinned_runs", "max_improbable_run")
    a: dict[str, Any] = dict.fromkeys(keys, 0)
    a["classic_constants"] = {}
    return a


def fold(agg: dict[str, Any], fmt: str, r: dict[str, Any]) -> None:
    a = agg.setdefault(fmt, new_agg())
    a["files"] += 1
    if "error" in r:
        a["files_error"] += 1
        return
    if r.get("skipped"):
        a["files_skipped_binary"] += 1
        return
    a["files_parsed"] += 1
    add_columns(a, r["columns"])
    if fmt == "las":
        a.setdefault("declared_null", {"files_declaring": 0, "values": {}, "cells_masked": 0, "cells_exact": 0,
                                       "cells_near_miss_masked": 0})
        d = a["declared_null"]
        if r["null"] is not None:
            d["files_declaring"] += 1
            d["values"][repr(r["null"])] = d["values"].get(repr(r["null"]), 0) + 1
            d["cells_masked"] += r["masked"]
            d["cells_exact"] += r["exact"]
            d["cells_near_miss_masked"] += r["near_miss"]
    elif fmt == "sql":
        for k in ("tables", "ddl_column_lines", "not_null"):
            a[k] = a.get(k, 0) + r[k]
        dd = a.setdefault("default_numeric_constants", {})
        for k, v in r["default_numeric"].items():
            dd[k] = dd.get(k, 0) + v
    else:
        a["files_with_null_header_key"] = a.get("files_with_null_header_key", 0) + int(r["null_keys"] > 0)


def main(argv: list[str]) -> int:
    repo, root, out = pathlib.Path(argv[1]), pathlib.Path(argv[2]), pathlib.Path(argv[3])
    sys.path.insert(0, str(repo / "src"))
    paths = sorted(str(p) for p in root.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".las", ".sql", *TEXT_EXT))
    agg: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(int(os.environ.get("DQ_WORKERS", "6")), initializer=sys.path.insert, initargs=(0, str(repo / "src")),
                  maxtasksperchild=4) as pool:
        for fmt, r in pool.imap(scan, paths, chunksize=1):
            fold(agg, fmt, r)
    rep = {"label": "DQ1 ingest-null audit: COUNTS ONLY (no file names, column names or stream values)",
           "rules": (__doc__ or "").split("\n\n", 1)[0], "files_scanned": len(paths), "per_format": agg}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("files", "files_parsed", "files_error")} for k, v in agg.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))