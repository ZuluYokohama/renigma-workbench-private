"""P2R checks (SYNTHETIC data only; practice seeds 200001.. only). PROPRIETARY (Blake Jones).

Structural criteria checked here: P2R.6 agnostic call, P2R.7 no-seconds AST scan, P2R.10 determinism
(two subprocesses), P2R.11-13 blocks on the first practice seed of every family, plus build checks:
exact search vs brute-force DP, grid search vs exact, mode detector keys, slice-mode pipeline,
viewer view windows, online mode. The per-seed criteria (P2R.1-5, P2R.11-13 on every seed) are
measured by plan/tools/p2r_eval.py.
"""
from __future__ import annotations

import ast
import inspect
import io
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "plan" / "tools")]
import p2r_eval as E  # noqa: E402
import p2r_families as F  # noqa: E402
from network_engine.slicing import blocks as bk  # noqa: E402
from network_engine.slicing import search as se  # noqa: E402
from network_engine.slicing.detect import Multipliers, detect  # noqa: E402

SEED = 200001
SLICING = ROOT / "src" / "network_engine" / "slicing"
fails: list[str] = []


def check(name: str, ok: bool, info: str = "") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)
    if not ok:
        fails.append(name)


def bad_name(n: str) -> bool:
    return n.endswith(("_s", "_sec", "_seconds")) or n in ("window", "width", "step")


def no_seconds_findings() -> list[str]:
    out: list[str] = []
    for m in ("search.py", "slice.py", "detect.py", "rebuild.py", "online.py", "blocks.py", "__init__.py"):
        tree = ast.parse((SLICING / m).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                a = node.args
                out += [f"{m}:{x.arg}" for x in a.posonlyargs + a.args + a.kwonlyargs if bad_name(x.arg)]
            elif isinstance(node, ast.keyword) and node.arg and bad_name(node.arg):
                out.append(f"{m}:kw {node.arg}")
        for st in tree.body:
            tg = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
            out += [f"{m}:{t.id}" for t in tg if isinstance(t, ast.Name) and bad_name(t.id)]
    return out


def brute_dp(cost: se.SegmentCost, n: int, beta: float, m0: int) -> float:
    best = np.full(n + 1, np.inf)
    best[0] = -beta
    for b in range(m0, n + 1):
        a = np.arange(0, b - m0 + 1, dtype=np.int64)
        a = a[(a == 0) | (a >= m0)]
        c = best[a] + cost(a, b) + beta
        best[b] = float(np.min(c))
    return float(best[n])


def part_cost(cost: se.SegmentCost, n: int, beta: float, ch: list[int]) -> float:
    cuts = [0, *ch, n]
    return sum(float(cost(np.array([a], np.int64), b)[0]) for a, b in zip(cuts[:-1], cuts[1:], strict=True)) + beta * len(ch)


def test_search() -> None:
    rng = np.random.default_rng(7)
    ok_exact, agree, trials = True, 0, 12
    for k in range(trials):
        n = int(rng.integers(40, 160))
        v = rng.normal(size=n) * np.where(np.arange(n) < n // 2, 1.0, 1.0 + 2.0 * (k % 2))
        c = se.GaussCost(v, 1e-12)
        beta, m0 = se.penalty(1.0, 3, n), se.min_segment(n, 4)
        ch = se.optimal_partition(c, beta, m0)
        ok_exact = ok_exact and abs(part_cost(c, n, beta, ch) - brute_dp(c, n, beta, m0)) <= 1e-9 * max(1.0, abs(brute_dp(c, n, beta, m0)))
    check("search: pruned exact partition == brute-force DP optimum (12 random small n)", ok_exact)
    for k in range(trials):
        n = 3000 + 500 * k
        v = rng.normal(size=n) * np.where(np.arange(n) < int(n * 0.37), 1.0, 2.5)
        c = se.GaussCost(v, 1e-12)
        beta, m0 = se.penalty(1.0, 3, n), se.min_segment(n, 4)
        agree += se.search(c, beta, m0) == se.optimal_partition(c, beta, m0)
    print(f"INFO search: two-stage grid search equals exact on {agree}/{trials} random n in 3000..8500 (disclosed deviation)")


def test_agnostic() -> None:
    sig = list(inspect.signature(detect).parameters)
    check("P2R.6 one public call detect(t, x, y, mult)", sig == ["t", "x", "y", "mult"], str(sig))
    kinds = {"N1_stationary_poisson": "event-only", "C32w_gap_regularity": "event-only", "N2_white_noise": "regular",
             "N5_irregular_sampling_white": "irregular", "C36w_agree": "irregular pair"}
    for name, kind in kinds.items():
        f = F.family(name, SEED)
        sl = detect(f["t"], f["x"], f["y"], Multipliers())
        check(f"P2R.6 {kind} ({name}) runs with no type-specific argument", set(sl.changes) == set(f["expect"]))


def test_blocks() -> None:
    ok11, ok12, ok13 = True, True, True
    for name in F.ALL:
        r = E.roundtrip(F.family(name, SEED), Multipliers())
        ok11 = ok11 and r["p11"]
        ok12 = ok12 and r.get("p12", {"ok": True})["ok"]
        ok13 = ok13 and r["p13"]["ok"]
    check("P2R.11 round trip, 64-byte alignment, rebuild from loaded block (seed 1 of every family)", ok11)
    check("P2R.12 single relation load reads only its block + footer (pair families)", ok12)
    check("P2R.13 stable ids (rebuild twice, renamed + reordered)", ok13)
    f = F.family("C36w_agree", SEED)
    a = bk.write(E.build_blocks(f, Multipliers())["nodes"])
    try:
        bk.read_index(io.BytesIO(a[:-1]))
        check("blocks: truncated container rejected", False)
    except ValueError:
        check("blocks: truncated container rejected", True)


DET_SNIPPET = r"""
import sys, json, hashlib
sys.path[:0] = [sys.argv[1] + '/src', sys.argv[1] + '/plan/tools']
import p2r_eval as E, p2r_families as F
from network_engine.slicing import blocks as bk
from network_engine.slicing.detect import Multipliers
out = []
for name in F.ALL:
    for i, s in enumerate((200001, 200002, 200003)):
        f = F.family(name, s)
        r = E.run_one(f, Multipliers())
        bl = E.build_blocks(f, Multipliers())
        out.append([name, i, r, hashlib.sha256(bk.write(bl['nodes'] + [b for b, _ in bl['rels']])).hexdigest()])
sys.stdout.write(json.dumps(out, sort_keys=True))
"""


def test_determinism() -> None:
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", PYTHONPATH="")
    runs = [subprocess.run([sys.executable, "-c", DET_SNIPPET, str(ROOT)], capture_output=True, env=env, check=True).stdout  # noqa: S603
            for _ in range(2)]
    check("P2R.10 eval rows + containers, first 3 practice seeds per family, two processes byte-identical",
          runs[0] == runs[1] and len(runs[0]) > 0, f"{len(runs[0])} bytes")


def test_mode_and_pipeline() -> None:
    from network_engine.kernel import run
    from network_engine.kernel.mode import Mode, ModeError
    from network_engine.viewer import demo
    m0 = Mode.preset("clock_default")
    m1 = Mode.from_dict(m0.to_dict() | {"detector": "slice", "multipliers": {"gaps": 2.0}})
    check("mode: windowed default adds no detector key", "detector" not in m0.to_dict())
    check("mode: slice detector round trip", Mode.from_dict(m1.to_dict()).hash == m1.hash and m1.d["detector"] == "slice")
    for bad in ({"detector": "fast"}, {"multipliers": {"gaps": 1.0}}, {"detector": "slice", "multipliers": {"gaps": -1}}):
        try:
            Mode.from_dict(m0.to_dict() | bad)
            check(f"mode: rejects {bad}", False)
        except ModeError:
            check(f"mode: rejects {bad}", True)
    _, data, spec, mode = demo.example_guide()[0]
    a = run(data, spec, mode)
    b = run(data, spec, dict(mode) | {"detector": "slice"})
    sa, sb = json.loads(a.summary_json()), json.loads(b.summary_json())
    arr_same = sorted(a.state.arrays) == sorted(b.state.arrays) and all(
        np.array_equal(np.asarray(a.state.arrays[k]), np.asarray(b.state.arrays[k]), equal_nan=True) for k in a.state.arrays)
    check("pipeline: slice mode adds slices, windowed arrays unchanged", arr_same and "slices" in json.dumps(sb)
          and "slices" not in json.dumps(sa))


def test_view_and_online() -> None:
    from network_engine.slicing.online import run_online
    from network_engine.viewer.view import ViewWindow, rolling, segment_overlay
    t = np.arange(100, dtype=np.float64)
    v = rolling(t, np.ones(100), ViewWindow(10.0, 5.0, "s"))
    check("viewer: rolling view windows (view only)", v["count"][0] == 10 and v["mean"][0] == 1.0)
    check("viewer: segment overlay", segment_overlay(t, [40]) == [{"start": 0.0, "end": 39.0}, {"start": 40.0, "end": 99.0}])
    try:
        ViewWindow(1.0, 2.0)
        check("viewer: step > width rejected", False)
    except ValueError:
        check("viewer: step > width rejected", True)
    rng = np.random.default_rng(3)
    seq = np.r_[rng.normal(0, 1, 3000), rng.normal(4, 1, 3000)]
    ch = run_online(seq)
    check("online: one mean shift found near item 3000", len(ch) == 1 and abs(ch[0] - 3000) <= 30, str(ch))
    check("online: no change in white noise", run_online(rng.normal(0, 1, 6000)) == [])
    src = (SLICING / "detect.py").read_text(encoding="utf-8") + (SLICING / "online.py").read_text(encoding="utf-8")
    check("viewer windows never imported by the detector", "viewer" not in src)


def test_a2() -> None:
    """A2 (SYNTHETIC coefficients): c(60) matches the lock; straddlers are out of both sides of R_scale."""
    a2 = json.loads((ROOT / "plan" / E.AMEND2_REL).read_text(encoding="utf-8"))
    c60 = float(a2["amendments"]["A2a_P2R.4_r_count_limit"]["values"]["c_60"])
    check("A2a: c(60) equals the locked value", abs(E.c_of_m(60) / c60 - 1.0) < 1e-12, f"{E.c_of_m(60)!r}")
    from scipy.stats import kstwobign  # type: ignore[import-untyped]
    fw = 1.0 - (1.0 - float(kstwobign.sf(E.c_of_m(60)))) ** 60
    check("A2a: family-wise false-fail rate at c(60) is 1%", abs(fw - 0.01) < 1e-9, f"{fw!r}")
    d = np.ones(32, np.float64)
    d[16] = 10.0  # level j=0 (support 2): change at item 33 makes detail 16 straddle
    a1, a2v = E.r_scale_a1({0: d}, 64, [33]), E.r_scale_a2({0: d}, 64, [33])
    check("A2b: straddling detail excluded from both E_j and E_hat_j", a2v == 0.0 and a1 is not None and a1 > 1.0,
          f"A1 {a1} A2 {a2v}")
    check("A2b: no level with >= K_MIN details per segment gives None (a FAIL)",
          E.r_scale_a2({0: np.ones(8, np.float64)}, 16, [7]) is None)
    rows = [{"metrics": {"r_count": 1.5 / 100.0, "n_t": 10000}}, {"metrics": {"r_count": 2.0 / 100.0, "n_t": 10000}}]
    j = E.r_count_a2(rows)
    check("A2a: seed judged on r_count*sqrt(n) <= c(m)", j["seeds_failing"] == 1 and 1.5 < E.c_of_m(2) < 2.0
          and j["m"] == 2, f"c(2) {j['c']:.4f}")


if __name__ == "__main__":
    f7 = no_seconds_findings()
    check("P2R.7 no-seconds AST scan of slicing modules: 0 findings", not f7, ", ".join(f7))
    test_agnostic()
    test_search()
    test_blocks()
    test_determinism()
    test_mode_and_pipeline()
    test_view_and_online()
    test_a2()
    print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
    sys.exit(1 if fails else 0)
