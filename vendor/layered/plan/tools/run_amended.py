"""Run the pre-registered suite once and evaluate it under the original set and the active v2 set.

  run_amended.py REPO CRITERIA_V2 OUT.json

Runs tests/core/run_preregistered.py unchanged (runpy, output to a temp folder). Original-set results
are the suite's own pass flags. v2 re-evaluates only the amended checks (C23, C24, C31, with C31 split
into C31a = beta bounds and C31b = zero regime changes); every other check keeps its original result.
SYNTHETIC test data only. Reads engine code; changes nothing. No recursion, bounded loops.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import runpy
import sys
import tempfile
from typing import Any

B_EXACT = -0.0102451
LV_EXACT = 2.8823645


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_suite(repo: pathlib.Path) -> tuple[dict[str, Any], str]:
    tmp = tempfile.mkdtemp(prefix="v2run_")
    os.environ["NETWORK_ENGINE_TEST_OUT"] = tmp
    ns = runpy.run_path(str(repo / "tests" / "core" / "run_preregistered.py"), run_name="v2run")
    return ns, str(pathlib.Path(tmp) / "preregistered_results.json")


def c23_v2(d: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    p, q, a = d["poisson"], d["periodic"], d["alternating"]
    parts: dict[str, bool] = {
        "poisson": bool(abs(p["cv"] - 1) < 0.03 and abs(p["burstiness"]) < 0.02 and abs(p["lv"] - 1) < 0.05),
        "periodic": bool(q["cv"] < 1e-6 and abs(q["burstiness"] + 1) < 1e-6),
        "alternating": bool(abs(a["burstiness"] - B_EXACT) < 1e-6 and abs(a["lv"] - LV_EXACT) < 1e-6 and a["lv"] > 1.5),
    }
    return all(parts.values()), {"parts": parts, "alt_B_err": abs(a["burstiness"] - B_EXACT),
                                 "alt_LV_err": abs(a["lv"] - LV_EXACT)}


def c24_expected(ns: dict[str, Any]) -> int:
    """Same sampling as the C24 test (seed 24): count k with t_first < k/f < t_last."""
    np = ns["np"]
    rng = np.random.default_rng(24)
    f = 1.3
    t = np.r_[0.0, np.cumsum(rng.uniform(0.5e-3, 1.5e-3, 12000))]
    t = t[t <= 10.0]
    k = np.arange(0, int(t[-1] * f) + 2)
    return int(np.sum((k / f > t[0]) & (k / f < t[-1])))


def c24_v2(d: dict[str, Any], n_exp: int) -> tuple[bool, dict[str, Any]]:
    err = d["max_err_s"]
    ok = bool(d["n_up"] == n_exp and err is not None and err <= 1e-6)
    return ok, {"n_up": d["n_up"], "n_expected": n_exp, "max_err_s": err}


def c31_v2(ns: dict[str, Any]) -> dict[str, Any]:
    np = ns["np"]
    r = ns["C"].count_scaling(ns["scaling_events"](31, False), 30.0, 10.0)
    b = np.asarray(r["beta"], float)
    a = bool(np.all(np.abs(b - 1) <= 0.31)) and abs(float(b.mean()) - 1) <= 0.10 and r["beta_std"] <= 0.10
    nb = len(r["regime"]["changes"])
    return {"C31a": a, "C31b": nb == 0, "pass": a and nb == 0,
            "detail": {"max_abs_beta_minus_1": float(np.max(np.abs(b - 1))), "beta_mean": float(b.mean()),
                       "beta_std": r["beta_std"], "changes": r["regime"]["changes"]}}


def main(repo: pathlib.Path, crit: pathlib.Path, out: pathlib.Path) -> int:
    cset = json.loads(crit.read_text(encoding="utf-8"))
    if cset.get("status") != "active":
        raise SystemExit("criteria set is not active")
    ns, rpath = run_suite(repo)
    res = ns["RES"]
    orig = {k: v["pass"] for k, v in res.items()}
    ok23, d23 = c23_v2(res["C23_isi_controls"]["detail"])
    ok24, d24 = c24_v2(res["C24_crossings"]["detail"], c24_expected(ns))
    r31 = c31_v2(ns)
    v2 = dict(orig)
    v2.update({"C23_isi_controls": ok23, "C24_crossings": ok24, "C31_scaling_stable": r31["pass"]})

    def count(d: dict[str, Any]) -> dict[str, Any]:
        vals = [v for v in d.values() if v is not None]
        return {"pass": sum(1 for v in vals if v), "fail": sum(1 for v in vals if not v),
                "failing": sorted(k for k, v in d.items() if v is False)}

    rep: dict[str, Any] = {"label": "SYNTHETIC test data only", "criteria_v2": str(crit.name), "criteria_v2_sha256": sha(crit),
           "suite_file_sha256": sha(repo / "tests" / "core" / "run_preregistered.py"),
           "preregistered_results_sha256": sha(pathlib.Path(rpath)),
           "original_set": {"results": orig, "summary": count(orig)},
           "v2_set": {"results": v2, "summary": count(v2),
                      "amended_detail": {"C23_isi_controls": d23, "C24_crossings": d24,
                                         "C31a_beta_bounds": r31["C31a"], "C31b_zero_changes": r31["C31b"],
                                         "C31_detail": r31["detail"]}}}
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"original": rep["original_set"]["summary"], "v2": rep["v2_set"]["summary"],
                      "C31a": r31["C31a"], "C31b": r31["C31b"]}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])))
