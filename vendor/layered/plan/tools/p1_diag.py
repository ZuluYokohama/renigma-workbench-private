"""P1 failure diagnostics (no tuning, no new random seeds). SYNTHETIC test data only.

  p1_diag.py REPO OUT.json

Re-runs the existing pre-registered test module (tests/core/run_preregistered.py) with its own
fixed seeds, output redirected to a temp folder, checks that the 5 failing results equal the P0 run,
and records the detector internals plus analytic values used by the P1 decision records.
Reads engine code; changes nothing. No recursion, bounded loops.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import runpy
import sys
import tempfile
from typing import Any

FAILS = ("C23_isi_controls", "C24_crossings", "C30_abrupt", "C31_scaling_stable", "C36_disagree_relation_only")


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_module(repo: pathlib.Path) -> dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="p1diag_")
    os.environ["NETWORK_ENGINE_TEST_OUT"] = tmp
    os.environ["PYTHONHASHSEED"] = os.environ.get("PYTHONHASHSEED", "0")
    return runpy.run_path(str(repo / "tests" / "core" / "run_preregistered.py"), run_name="p1diag")


def series_stats(x: Any, reg: dict[str, Any], g: int, m: int, lo: int, hi: int) -> dict[str, Any]:
    """Detector internals for one series. lo:hi is a stretch with no true change (null region)."""
    np = __import__("numpy")
    xa = np.asarray(x, float)
    c = np.asarray(reg["statistic"], float)
    cn = c[lo:hi][~np.isnan(c[lo:hi])]
    xn = xa[lo:hi]
    d = xn - xn.mean()
    r1 = float((d[1:] * d[:-1]).sum() / (d * d).sum()) if len(d) > 2 and (d * d).sum() > 0 else float("nan")
    sd_c = float(cn.std()) if len(cn) > 1 else float("nan")
    return {"n": int(len(xa)), "g": g, "m": m, "noise_s": reg["noise"], "threshold": reg["threshold"],
            "null_region_index": [lo, hi], "null_series_std": float(xn.std()),
            "null_series_lag1_autocorr": r1, "null_statistic_std": sd_c,
            "threshold_over_null_statistic_std": (reg["threshold"] / sd_c) if sd_c and sd_c == sd_c else None,
            "noise_s_over_null_series_std": (reg["noise"] / float(xn.std())) if float(xn.std()) > 0 else None,
            "changes": reg["changes"]}


def around(c: Any, t_mid: Any, k0: int, k1: int, g: int, thr: float) -> list[dict[str, Any]]:
    rows = []
    for k in range(k0, k1 + 1):
        v = c[k]
        rows.append({"index": k, "t_loc_formula": float((t_mid[k - 1] + t_mid[k + g]) / 2),
                     "c": None if v != v else float(v), "over_threshold": bool(v == v and abs(v) >= thr)})
    return rows


def c30(M: dict[str, Any]) -> dict[str, Any]:
    np = M["np"]
    st, _ = M["pair_stream"](M["abrupt_g"])
    r = M["DL"].run(st)
    reg, mid = r["regime"], np.array(r["t_mid_rel_s"])
    g = int(math.ceil(M["DL"].width / M["DL"].step))
    out = series_stats(r["F"], reg, g, 5, 0, 90)
    out["window"] = {"width_s": M["DL"].width, "step_s": M["DL"].step, "t_mid_first": float(mid[0])}
    out["statistic_near_change"] = around(reg["statistic"], mid, 92, 106, g, reg["threshold"])
    out["ideal_indices_note"] = ("Windows are [k, k+5) s. Index k uses before-windows k-5..k-1 and after-windows k+g..k+g+4. "
                                 "Before-windows all end by 100 s when k <= 96; after-windows all start at or after 100 s when k >= 95. "
                                 "Location formula gives k + 4.5 s.")
    return out


def c31(M: dict[str, Any]) -> dict[str, Any]:
    np = M["np"]
    r = M["C"].count_scaling(M["scaling_events"](31, False), 30.0, 10.0)
    b = np.array(r["beta"])
    out = series_stats(b, r["regime"], 3, 5, 0, len(b))
    out["beta"] = [round(float(v), 5) for v in b]
    out["n_windows"] = int(len(b))
    out["independent_windows_approx"] = 300.0 / 30.0
    return out


def c31_analytic() -> dict[str, Any]:
    """Var(log s^2) of Poisson bin counts ~ (2 + 1/lam)/(nb - 1); OLS slope variance over log(delta).
    Approximation: scales treated as independent (nested bins are positively correlated)."""
    rate, width = 20.0, 30.0
    deltas = (0.05, 0.1, 0.2, 0.4, 0.8)
    xs = [math.log(d) for d in deltas]
    xb = sum(xs) / len(xs)
    sxx = sum((x - xb) ** 2 for x in xs)
    rows, var_b = [], 0.0
    for d, x in zip(deltas, xs, strict=True):
        nb = int(math.floor(width / d))
        lam = rate * d
        v = (2.0 + 1.0 / lam) / (nb - 1)
        w = (x - xb) / sxx
        var_b += w * w * v
        rows.append({"delta_s": d, "bins": nb, "mean_count": lam, "var_log_s2": v, "ols_weight": w})
    sd = math.sqrt(var_b)
    p1 = math.erf(0.15 / sd / math.sqrt(2.0))
    return {"per_scale": rows, "sd_beta_one_window": sd, "bound_0p15_in_sd": 0.15 / sd,
            "p_one_window_within_0p15": p1, "p_10_independent_windows_all_within_0p15": p1 ** 10,
            "four_sd": 4 * sd, "note": "analytic approximation, derived before any amendment; no data fitted"}


def c36(M: dict[str, Any]) -> dict[str, Any]:
    np = M["np"]
    st, _ = M["pair_stream"](M["step_g"], seed=36, walk_after=None, T=300.0)
    F = M["C"].DynamicLinearRelation("x", "y", 0.1, 30.0, 10.0).run(st)
    A = M["C"].variance_scale_series(st, "x", 30.0, 10.0)
    mf, ma = np.array(F["t_mid_rel_s"]), np.array(A["t_mid_rel_s"])
    nf = int(np.sum(mf < 120))
    return {"couple": M["C"].couple(A, F),
            "alpha_series": series_stats(A["alpha"], A["regime"], 3, 5, 0, len(A["alpha"])),
            "alpha_values": [round(float(v), 4) for v in A["alpha"]],
            "F_series": series_stats(F["F"], F["regime"], 3, 5, 0, nf),
            "F_statistic_near_change": around(F["regime"]["statistic"], mf, 10, 19, 3, F["regime"]["threshold"]),
            "t_mid_alpha_first": float(ma[0]),
            "ideal_indices_note": ("Windows are [10k, 10k+30) s, g = 3. Location formula gives 10k + 25 s. "
                                   "Before-windows end by 150 s when k <= 13; after-windows start at or after 150 s when k >= 12.")}


def c23_c24_analytic() -> dict[str, Any]:
    mu, sd = (0.01 + 1.0) / 2, (1.0 - 0.01) / 2
    f, T = 1.3, 10.0
    ks = [k for k in range(0, 20) if k / f <= T]
    return {"C23_alternating": {"mean_isi": mu, "sd_isi": sd, "B": (sd - mu) / (sd + mu),
                                "LV": 3.0 * ((1.0 - 0.01) / (1.0 + 0.01)) ** 2, "CV": sd / mu},
            "C24": {"upcrossing_times_k_over_f_within_0_10": [round(k / f, 6) for k in ks],
                    "k_values": ks, "at_t0": 0 in ks, "count_including_t0": len(ks),
                    "count_excluding_t0": len([k for k in ks if k > 0]),
                    "k13_time": 13 / f}}


def main(repo_s: str, out_s: str) -> int:
    repo = pathlib.Path(repo_s).resolve()
    sys.path.insert(0, str(repo / "src"))
    p0 = json.loads((repo / "plan" / "evidence" / "P0" / "runA" / "preregistered_results.json").read_text(encoding="utf-8"))
    M = load_module(repo)
    res = json.loads(json.dumps(M["RES"], default=str))
    same = {k: res[k] == p0["results"][k] for k in FAILS}
    out = {"label": "SYNTHETIC test data only (the existing pre-registered generators and seeds); no new seeds, no tuning",
           "test_module_sha256": sha(repo / "tests" / "core" / "run_preregistered.py"),
           "detector_sha256": sha(repo / "src" / "network_engine" / "dynamics.py"),
           "multiscale_sha256": sha(repo / "src" / "network_engine" / "multiscale.py"),
           "p0_results_sha256": sha(repo / "plan" / "evidence" / "P0" / "runA" / "preregistered_results.json"),
           "lock_ok": bool(M["lock_ok"]), "failing_results_equal_P0": same,
           "observed": {k: p0["results"][k] for k in FAILS},
           "analytic": {**c23_c24_analytic(), "C31_beta": c31_analytic()},
           "C30": c30(M), "C31": c31(M), "C36_disagree_relation_only": c36(M)}
    pathlib.Path(out_s).write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"lock_ok": out["lock_ok"], "equal_P0": same}))
    return 0 if all(same.values()) and out["lock_ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
