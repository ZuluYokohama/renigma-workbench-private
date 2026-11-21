"""P2 evaluation harness (pre-registered measures for criteria/P2/P2_CRITERIA.json). SYNTHETIC data only.

  p2_eval.py tune    REPO SEEDS.json VARIANT OUT.json   practice seeds only; detector replaced by a variant
  p2_eval.py engine  REPO SEEDS.json OUT.json           practice seeds; engine detector as committed
  p2_eval.py heldout REPO SEALED.json FREEZE.json OUT.json   the single held-out look (engine detector)

Families use the generators of tests/core/run_preregistered.py (loaded with runpy, unchanged) with the
seed replaced. Bounds are read from P2_CRITERIA.json, whose lock is verified first. 'tune' and 'engine'
refuse the sealed file; 'heldout' refuses to run twice and checks the frozen detector hash.
No recursion; bounded loops.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pathlib
import runpy
import statistics
import sys
import tempfile
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
PLAN = HERE.parent
CRIT = PLAN / "criteria" / "P2" / "P2_CRITERIA.json"
LOCK = PLAN / "criteria" / "P2" / "P2_CRITERIA_LOCK.txt"
sys.path.insert(0, str(HERE))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seed_list_sha(seeds: list[int]) -> str:
    return hashlib.sha256(json.dumps(seeds, separators=(",", ":")).encode()).hexdigest()


def load_crit() -> dict[str, Any]:
    import lock_criteria
    bad = lock_criteria.verify("criteria/P2/P2_CRITERIA_LOCK.txt")
    if bad:
        raise SystemExit(f"P2 criteria lock mismatch: {bad}")
    return dict(json.loads(CRIT.read_text(encoding="utf-8")))


def load_suite(repo: pathlib.Path, variant: str | None) -> dict[str, Any]:
    sys.path.insert(0, str(repo / "src"))
    if variant is not None:
        import p2_variants
        det = p2_variants.make(variant)
        for name in ("network_engine", "network_engine.dynamics", "network_engine.multiscale"):
            mod: Any = importlib.import_module(name)
            mod.regime_changes = det
    os.environ["NETWORK_ENGINE_TEST_OUT"] = tempfile.mkdtemp(prefix="p2eval_")
    return runpy.run_path(str(repo / "tests" / "core" / "run_preregistered.py"), run_name="p2eval")


def times(reg: dict[str, Any]) -> list[float]:
    return [float(c["t_rel"]) for c in reg["changes"]]


def one_near(ts: list[float], t0: float, tol: float) -> bool:
    return len(ts) == 1 and abs(ts[0] - t0) <= tol


def err(ts: list[float], t0: float) -> float | None:
    return min((t - t0 for t in ts), key=abs) if ts else None


def dl_family(ns: dict[str, Any], s: int) -> dict[str, Any]:
    np, dl, ps = ns["np"], ns["DL"], ns["pair_stream"]
    ab = times(dl.run(ps(ns["abrupt_g"], seed=s)[0])["regime"])
    sm = times(dl.run(ps(ns["smooth_g"], seed=s)[0])["regime"])
    co = times(dl.run(ps(lambda t: np.full_like(t, 1.5), seed=s)[0])["regime"])
    return {"abrupt": ab, "smooth": sm, "const": co}


def scaling_family(ns: dict[str, Any], s: int) -> dict[str, Any]:
    cs, se = ns["C"].count_scaling, ns["scaling_events"]
    return {"poisson": times(cs(se(s, False), 30.0, 10.0)["regime"]),
            "regime32": times(cs(se(s, True), 30.0, 10.0)["regime"])}


def c36(ns: dict[str, Any], gfun: Any, walk: bool, s: int) -> dict[str, Any]:
    """Same as couple_case in the suite, with the seed replaced."""
    C = ns["C"]
    st, _ = ns["pair_stream"](gfun, seed=s, walk_after=150.0 if walk else None, T=300.0)
    F = C.DynamicLinearRelation("x", "y", 0.1, 30.0, 10.0).run(st)
    A = C.variance_scale_series(st, "x", 30.0, 10.0)
    cp = C.couple(A, F)
    return {"alpha": [float(v) for v in cp["scale_changes_t"]], "F": [float(v) for v in cp["relation_changes_t"]],
            "cls": cp["classification"]}


def per_seed(ns: dict[str, Any], s: int) -> dict[str, Any]:
    np = ns["np"]
    r = dl_family(ns, s) | scaling_family(ns, s)
    r["c36_agree"] = c36(ns, ns["step_g"], True, s)
    r["c36_rel"] = c36(ns, ns["step_g"], False, s)
    r["c36_scale"] = c36(ns, lambda t: np.ones_like(t), True, s)
    return r


def judge(r: dict[str, Any]) -> dict[str, bool]:
    a, rl, sc = r["c36_agree"], r["c36_rel"], r["c36_scale"]
    return {
        "abrupt_located": one_near(r["abrupt"], 100.0, 5.0),
        "smooth_no_false": not r["smooth"], "const_no_false": not r["const"], "poisson_no_false": not r["poisson"],
        "regime32_located": one_near(r["regime32"], 150.0, 30.0),
        "c36_agree_right_reason": one_near(a["alpha"], 150.0, 30.0) and one_near(a["F"], 150.0, 30.0) and a["cls"] == "aligned",
        "c36_rel_right_reason": not rl["alpha"] and one_near(rl["F"], 150.0, 30.0) and rl["cls"] == "not_aligned",
        "c36_scale_right_reason": not sc["F"] and one_near(sc["alpha"], 150.0, 30.0) and sc["cls"] == "not_aligned",
    }


def nulls(r: dict[str, Any]) -> list[bool]:
    """True = the null (no-change) series has at least one false change."""
    return [bool(r["smooth"]), bool(r["const"]), bool(r["poisson"]), bool(r["c36_rel"]["alpha"]), bool(r["c36_scale"]["F"])]


def delays(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"abrupt": [], "regime32": [], "c36": []}
    for r in rows:
        for key, t0, lst in (("abrupt", 100.0, r["abrupt"]), ("regime32", 150.0, r["regime32"]),
                             ("c36", 150.0, r["c36_agree"]["alpha"]), ("c36", 150.0, r["c36_agree"]["F"]),
                             ("c36", 150.0, r["c36_rel"]["F"]), ("c36", 150.0, r["c36_scale"]["alpha"])):
            e = err(lst, t0)
            if e is not None:
                out[key].append(e)
    return out


def bounds(rows: list[dict[str, Any]], b: dict[str, Any]) -> dict[str, Any]:
    j = [judge(r) for r in rows]
    n = len(rows)
    res: dict[str, Any] = {}
    for key, lim in b["min_rate"].items():
        rate = sum(1 for x in j if x[key]) / n
        res[key] = {"rate": rate, "bound": f">= {lim}", "pass": rate >= lim}
    fa = [v for r in rows for v in nulls(r)]
    rate = sum(fa) / len(fa)
    res["pooled_false_alarm"] = {"rate": rate, "n_series": len(fa), "bound": f"<= {b['pooled_false_alarm_max']}",
                                 "pass": rate <= b["pooled_false_alarm_max"]}
    d = delays(rows)
    for key, lim in b["median_abs_delay_max_s"].items():
        med = statistics.median(abs(e) for e in d[key]) if d[key] else None
        res[f"delay_{key}"] = {"median_abs_s": med, "bound": f"<= {lim}", "pass": med is not None and med <= lim}
    mb = b["abrupt_mean_signed_delay_max_s"]
    ms = statistics.fmean(d["abrupt"]) if d["abrupt"] else None
    res["delay_abrupt_mean_signed"] = {"mean_s": ms, "bound": f"|mean| <= {mb}", "pass": ms is not None and abs(ms) <= mb}
    return res


def original_seed_checks(ns: dict[str, Any]) -> dict[str, Any]:
    import run_amended
    R = ns["RES"]
    r31 = run_amended.c31_v2(ns)
    ok23 = run_amended.c23_v2(R["C23_isi_controls"]["detail"])[0]
    ok24 = run_amended.c24_v2(R["C24_crossings"]["detail"], run_amended.c24_expected(ns))[0]
    v2 = {k: v["pass"] for k, v in R.items()} | {"C23_isi_controls": ok23, "C24_crossings": ok24,
                                                 "C31_scaling_stable": r31["pass"]}
    rel, ag, sc = (R[k]["detail"] for k in ("C36_disagree_relation_only", "C36_agree", "C36_disagree_scale_only"))
    return {
        "P2.1_C30": bool(R["C30_abrupt"]["pass"]), "P2.2_C31b": bool(r31["C31b"]),
        "P2.3_C36_rel": bool(R["C36_disagree_relation_only"]["pass"]),
        "P2.3_C36_rel_right_reason": not rel["scale_changes_t"] and one_near(rel["relation_changes_t"], 150.0, 30.0),
        "C36_agree_right_reason": one_near(ag["scale_changes_t"], 150.0, 30.0) and one_near(ag["relation_changes_t"], 150.0, 30.0),
        "C36_scale_right_reason": not sc["relation_changes_t"] and one_near(sc["scale_changes_t"], 150.0, 30.0),
        "v2_failing": sorted(k for k, v in v2.items() if v is False),
        "C30_changes": R["C30_abrupt"]["detail"]["changes"], "C31_changes": r31["detail"]["changes"],
    }


def run(mode: str, repo: pathlib.Path, seeds_file: pathlib.Path, variant: str | None) -> dict[str, Any]:
    crit = load_crit()
    sd = json.loads(seeds_file.read_text(encoding="utf-8"))
    seeds = [int(s) for s in sd["seeds"]]
    sealed = crit["seeds"]["heldout"]
    if (mode == "heldout") != (seed_list_sha(seeds) == sealed["seed_list_sha256"]):
        raise SystemExit("held-out seeds are only for 'heldout' mode, and 'heldout' needs them")
    if mode != "heldout" and seed_list_sha(seeds) != crit["seeds"]["practice"]["seed_list_sha256"]:
        raise SystemExit("tuning runs use the locked practice seeds only")
    ns = load_suite(repo, variant)
    rows = [per_seed(ns, s) for s in seeds]
    return {"label": "SYNTHETIC test data only", "mode": mode, "variant": variant or "engine",
            "seed_list_sha256": seed_list_sha(seeds), "n_seeds": len(seeds),
            "dynamics_py_sha256": sha(repo / "src" / "network_engine" / "dynamics.py"),
            "harness_sha256": sha(pathlib.Path(__file__)), "criteria_sha256": sha(CRIT),
            "bounds": bounds(rows, crit["heldout_bounds"]), "original_seeds": original_seed_checks(ns),
            "per_seed": [{"i": i} | r for i, r in enumerate(rows)]}


def heldout(repo: pathlib.Path, sealed: pathlib.Path, freeze: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    fz = json.loads(freeze.read_text(encoding="utf-8"))
    if out.exists():
        raise SystemExit("the held-out look has already been written; it is never re-run")
    if sha(repo / "src" / "network_engine" / "dynamics.py") != fz["dynamics_py_sha256"]:
        raise SystemExit("dynamics.py differs from the frozen detector")
    if sha(sealed) != load_crit()["seeds"]["heldout"]["file_sha256"]:
        raise SystemExit("sealed seed file hash differs from the lock")
    return run("heldout", repo, sealed, None)


def main(a: list[str]) -> int:
    if len(a) == 5 and a[0] == "tune":
        rep, out = run("tune", pathlib.Path(a[1]), pathlib.Path(a[2]), a[3]), pathlib.Path(a[4])
    elif len(a) == 4 and a[0] == "engine":
        rep, out = run("engine", pathlib.Path(a[1]), pathlib.Path(a[2]), None), pathlib.Path(a[3])
    elif len(a) == 5 and a[0] == "heldout":
        out = pathlib.Path(a[4])
        rep = heldout(pathlib.Path(a[1]), pathlib.Path(a[2]), pathlib.Path(a[3]), out)
    else:
        print(__doc__)
        return 2
    rep["all_bounds_pass"] = all(v["pass"] for v in rep["bounds"].values())
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"variant": rep["variant"], "all_bounds_pass": rep["all_bounds_pass"],
                      "bounds": {k: [v.get("rate", v.get("median_abs_s", v.get("mean_s"))), v["pass"]] for k, v in rep["bounds"].items()},
                      "original": {k: v for k, v in rep["original_seeds"].items() if not k.endswith("changes")}}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
