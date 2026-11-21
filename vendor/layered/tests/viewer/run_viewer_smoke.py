"""Viewer smoke checks (SYNTHETIC data only). PROPRIETARY (Blake Jones).
1. the extra involvement.json changes nothing in summary.json / mode.json / arrays.npz
2. involvement.json is strict JSON (no NaN) and every link points at a real item
3. the HTML is one self-contained file: no external scripts, styles or fetches
"""
from __future__ import annotations

import json, os, re, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
from network_engine.kernel import run  # noqa: E402
from network_engine.viewer import demo, build_html  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))
    if not ok:
        fails.append(name)


with tempfile.TemporaryDirectory() as tmp:
    for k, (label, data, spec, mode) in enumerate(demo.example_guide() + demo.example_nine_axis() + demo.example_gaps_and_switch(), 1):
        r = run(data, spec, mode)
        a, b = os.path.join(tmp, f"a{k}"), os.path.join(tmp, f"b{k}")
        r.save(a)
        r2 = run(data, spec, mode)
        os.makedirs(b)
        with open(os.path.join(b, "summary.json"), "w", encoding="utf-8") as fh:
            fh.write(r2.summary_json())
        same = open(os.path.join(a, "summary.json"), encoding="utf-8").read() == open(os.path.join(b, "summary.json"), encoding="utf-8").read()
        arr = r2.state.arrays
        with np.load(os.path.join(a, "arrays.npz")) as za:  # closed before cleanup (Windows file lock)
            same_arr = all(np.array_equal(za[n], np.asarray(v), equal_nan=True) for n, v in arr.items())
        check(f"run{k} numbers unchanged by viewer export", same and same_arr)
        txt = open(os.path.join(a, "involvement.json"), encoding="utf-8").read()
        doc = json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        ids = {e["id"] for e in doc["elements"]}
        dangling = [(e["id"], t) for e in doc["elements"] for t in e["links"] if t not in ids]
        check(f"run{k} involvement strict JSON, links resolve", not dangling, f"{len(ids)} items")
    html = build_html([os.path.join(tmp, "a4")], os.path.join(tmp, "v.html"), ["SYNTHETIC smoke"])
    h = open(html, encoding="utf-8").read()
    ext = re.findall(r'<(?:script|link|img|iframe)[^>]+(?:src|href)\s*=\s*["\']?(?:https?:)?//', h, re.I)
    check("viewer html self-contained (no external src/href)", not ext, f"{len(h) // 1024} KB")
    check("viewer html blocks network (connect-src none)", "connect-src 'none'" in h)

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
