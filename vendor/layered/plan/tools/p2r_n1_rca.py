"""Root-cause analysis of the N1 r_count excess in the P2R-v1 practice run. SYNTHETIC data only.

Usage: p2r_n1_rca.py REPO PRACTICE_SEEDS.json OUT.json

For each practice seed of N1_stationary_poisson: the detector's gap changes, the engine r_count,
an independent recomputation, and r_count * sqrt(n). For one stationary segment r_count is the
two-sided Kolmogorov statistic of the item times against a uniform (Brownian bridge) law, so
r_count * sqrt(n) should follow the Kolmogorov distribution (scipy.stats.kstwobign). Also: gap
exponentiality of the worst seed and a pure-uniform Monte Carlo of the 0.02 exceedance rate (its
own RNG stream, no family generator, so no sealed seed can be touched). No recursion; bounded loops.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import stats  # type: ignore[import-untyped]  # no stubs installed; RCA tool only

HERE = pathlib.Path(__file__).resolve().parent
FAMILY = "N1_stationary_poisson"
LIMIT = 0.02
MC_SEED, MC_REPS, MC_CHUNK = 20261103, 20000, 500


def independent_r_count(t: Any) -> float:
    """max_i |(n-1) (t_i - t_0) / (t_{n-1} - t_0) - i| / n, written without the engine."""
    tt = np.asarray(t, np.float64)
    n = int(tt.size)
    u = (tt - tt[0]) / (tt[-1] - tt[0])
    return float(np.max(np.abs(u * (n - 1) - np.arange(n)))) / n


def per_seed(repo: pathlib.Path, seeds: list[int]) -> list[dict[str, Any]]:
    for p in (str(HERE), str(repo / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import p2r_families as fam
    from network_engine.slicing import rebuild as rb
    from network_engine.slicing.detect import Multipliers, detect
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(seeds):
        f = fam.family(FAMILY, s)
        sl = detect(f["t"], None, None, Multipliers())
        rc = rb.r_count(f["t"], sl.changes["gaps"])
        rc0 = rb.r_count(f["t"], [])
        n = int(sl.n)
        rows.append({"i": i, "n": n, "gap_changes": len(sl.changes["gaps"]), "r_count": rc,
                     "r_count_no_change": rc0, "independent": independent_r_count(f["t"]),
                     "k_stat": rc * math.sqrt(n), "p_exceed_limit": float(stats.kstwobign.sf(LIMIT * math.sqrt(n)))})
    return rows


def gap_checks(repo: pathlib.Path, seed: int) -> dict[str, Any]:
    import p2r_families as fam
    t = np.asarray(fam.family(FAMILY, seed)["t"], np.float64)
    g = np.diff(t)
    rate = (t.size - 1) / float(t[-1] - t[0])
    ks = stats.kstest(g * rate, "expon")
    lag1 = float(np.corrcoef(g[:-1], g[1:])[0, 1])
    return {"n": int(t.size), "rate_per_s": rate, "ks_exp_stat": float(ks.statistic), "ks_exp_p": float(ks.pvalue),
            "lag1_corr": lag1, "lag1_z": lag1 * math.sqrt(g.size - 1)}


def monte_carlo(n: int) -> dict[str, Any]:
    """Exceedance of LIMIT by the same statistic on n i.i.d. uniform times (sorted)."""
    rng = np.random.default_rng(MC_SEED)
    hits, done = 0, 0
    for _ in range(MC_REPS // MC_CHUNK):
        u = np.sort(rng.uniform(size=(MC_CHUNK, n)), axis=1)
        v = (u - u[:, :1]) / (u[:, -1:] - u[:, :1])
        r = np.max(np.abs(v * (n - 1) - np.arange(n)), axis=1) / n
        hits += int(np.sum(r > LIMIT))
        done += MC_CHUNK
    p = hits / done
    return {"n": n, "reps": done, "rng_seed": MC_SEED, "p_exceed": p, "se": math.sqrt(p * (1 - p) / done),
            "p_any_of_60": 1 - (1 - p) ** 60}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    k = [r["k_stat"] for r in rows]
    ks = stats.kstest(k, stats.kstwobign.cdf)
    worst = max(rows, key=lambda r: r["r_count"])
    pe = [r["p_exceed_limit"] for r in rows]
    return {"seeds": len(rows), "false_alarms": sum(1 for r in rows if r["gap_changes"]),
            "max_abs_engine_minus_independent": max(abs(r["r_count"] - r["independent"]) for r in rows),
            "k_mean": float(np.mean(k)), "kolmogorov_mean": math.sqrt(math.pi / 2) * math.log(2),
            "ks_vs_kolmogorov_stat": float(ks.statistic), "ks_vs_kolmogorov_p": float(ks.pvalue),
            "exceed_count": sum(1 for r in rows if r["r_count"] > LIMIT),
            "expected_exceed_count": float(sum(pe)), "p_any_exceed": 1 - float(np.prod([1 - p for p in pe])),
            "worst": {kk: worst[kk] for kk in ("i", "n", "r_count", "k_stat", "p_exceed_limit", "gap_changes")}}


def main(a: list[str]) -> int:
    if len(a) != 3:
        print(__doc__)
        return 2
    repo, seeds_p, out = pathlib.Path(a[0]), pathlib.Path(a[1]), pathlib.Path(a[2])
    seeds = [int(s) for s in json.loads(seeds_p.read_text(encoding="utf-8"))["seeds"]]
    rows = per_seed(repo, seeds)
    summ = summarise(rows)
    rep = {"label": "SYNTHETIC", "family": FAMILY, "limit": LIMIT, "summary": summ,
           "gaps_worst_seed": gap_checks(repo, seeds[int(summ["worst"]["i"])]),
           "monte_carlo": monte_carlo(int(round(float(np.median([r["n"] for r in rows]))))), "per_seed": rows}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("summary", "gaps_worst_seed", "monte_carlo")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))