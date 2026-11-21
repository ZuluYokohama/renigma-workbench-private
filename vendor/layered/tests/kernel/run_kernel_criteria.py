"""Evaluate the locked kernel criteria K1-K12 (SYNTHETIC data only). PROPRIETARY (Blake Jones).
Never edits the criteria files; verifies their hashes first. An unexpected exception is a FAIL."""
from __future__ import annotations

import copy, hashlib, json, os, shutil, subprocess, sys, tempfile, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.join(REPO, "src")                       # import root (holds the package)
CORE = os.path.join(ROOT, "network_engine")
KDIR = os.path.join(CORE, "kernel")
CRIT = os.environ.get("NETWORK_ENGINE_KERNEL_CRITERIA", os.path.join(REPO, "private", "criteria", "kernel"))
OUT = os.environ.get("NETWORK_ENGINE_TEST_OUT", os.path.join(REPO, "outputs", "test_results"))
sys.path.insert(0, ROOT)
if not os.path.isfile(os.path.join(CRIT, "KERNEL_CRITERIA_LOCK.txt")):
    sys.exit(f"criteria files not found in {CRIT} (they live in the untracked private/ folder)")

import network_engine as C  # noqa: E402
from network_engine import linegraph as LG  # noqa: E402
from network_engine.kernel import run, Mode, ModeError, PRESETS  # noqa: E402
from network_engine.kernel.mode import canonical  # noqa: E402
from network_engine.kernel.pipeline import _jsonable  # noqa: E402
from network_engine.kernel.io import save_npz, save_spec, load_npz  # noqa: E402
from network_engine.examples import selected_index_synthetic as EX1, nine_axis_synthetic as EX2  # noqa: E402
import network_engine.kernel.plugins.nine_axis_maps  # noqa: E402,F401

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
RES, ORDER = {}, []


def crit(name):
    def deco(fn):
        ORDER.append((name, fn))
        return fn
    return deco


def eq(a, b):
    """Structural ==, NaN equal to NaN at the same position (JSON-normalized)."""
    return canonical(_jsonable(a)) == canonical(_jsonable(b))


def canon_summary(R):
    return canonical(R.summary)


# ------------------------------------------------------------------ fixtures
ST1, _ = EX1.make()
SPEC1 = {"selected_indices": [{"stream": "series", "channel": "s", "direction": 1}],
         "relations": [{"type": "time_adjacency", "stream": "series", "channels": ["y"]},
                       {"type": "selected_index", "index": 0, "sigma": 1.0}]}
MODE1 = {"primary_index": {"kind": "clock"}, "relation_types": ["time_adjacency", "selected_index", "interval"]}
IDX_MODE = {"preset": "index_default", "windows": {"basis": "declared", "width": 2.0, "step": 0.5, "interval_window": 0.6}}

ST2, _ = EX2.make()
B = EX2.BIND
D1, D5 = float(np.deg2rad(1.0)), float(np.deg2rad(5.0))
SPEC2 = {"derived_streams": [{"map": "complementary_fusion", "src": "unit0", "out": "fused", "binding": B},
                             {"map": "gyro_only", "src": "unit0", "out": "rate_path", "binding": B},
                             {"map": "reference_only", "src": "unit0", "out": "reference_path", "binding": {"f": "a", "m": "b"}}],
         "relations": [{"type": "derived", "src": "unit0", "dst": "fused", "map": "complementary_fusion", "binding": B, "sigma": {"q": D1}},
                       {"type": "time_adjacency", "stream": "fused", "channels": ["q"], "sigma": {"q": D1}},
                       {"type": "equal_time", "a": "rate_path", "b": "reference_path", "pairs": [["q", "q"]], "sigma": {"q": D5}}],
         "event_relations": [{"a": "s", "b": "s", "window": 0.05}, {"a": "x", "b": "x", "window": 10.0},
                             {"a": "sat", "b": "s", "window": 0.05, "mode": "symmetric"}],
         "mode": {"events": [{"id": "s", "stream": "unit0", "kind": "samples", "channels": ["w"]},
                             {"id": "sat", "stream": "unit0", "kind": "saturation", "channel": "w"},
                             {"id": "x", "stream": "unit0", "kind": "crossings", "channel": "w", "component": 0, "level": 0.0, "direction": "up"}],
                  "windows": {"basis": "declared", "width": 5.0, "step": 1.0, "interval_window": 0.05}}}


def pair_stream(gfun, seed=29, shift=0.0, walk_after=None, T=200.0):      # verbatim from core/tests/run_preregistered.py
    rng = np.random.default_rng(seed)
    t = np.r_[0.0, np.cumsum(0.01 * rng.uniform(0.9, 1.1, int(T / 0.01) + 50))]; t = t[t <= T]
    x = rng.normal(size=len(t))
    if walk_after is not None:
        k = t >= walk_after
        x[k] = 0.1 * np.cumsum(rng.normal(size=k.sum()))
    g = gfun(t)
    y = g * x + 0.1 * rng.normal(size=len(t))
    return C.Stream("p", "k", t + shift, (C.ChannelSpec("x"), C.ChannelSpec("y")), {"x": x, "y": y}), t


smooth_g = lambda t: 1 + 0.5 * np.sin(2 * np.pi * t / 100)
ST3, _ = pair_stream(smooth_g)
SIG3 = {"x": 1.0, "y": 1.0}
SPEC3 = {"relations": [{"type": "dynamic_linear", "stream": "p", "src": "x", "dst": "y", "sigma": 0.1},
                       {"type": "time_adjacency", "stream": "p", "channels": ["x", "y"], "sigma": SIG3}],
         "mode": {"events": [], "windows": {"basis": "declared", "width": 5.0, "step": 1.0, "interval_window": 0.05},
                  "levels": {"relation_nodes": 2}}}

_cache = {}


def R1():
    if "r1" not in _cache:
        _cache["r1"] = run([ST1], SPEC1, MODE1)
    return _cache["r1"]


def R1idx():
    if "r1i" not in _cache:
        _cache["r1i"] = run([ST1], SPEC1, IDX_MODE)
    return _cache["r1i"]


def R2():
    if "r2" not in _cache:
        _cache["r2"] = run([ST2], SPEC2)
    return _cache["r2"]


def R3():
    if "r3" not in _cache:
        _cache["r3"] = run([ST3], SPEC3)
    return _cache["r3"]


# ------------------------------------------------------------------ K1-K3 reproduction
@crit("K1_reproduce_example1")
def k1():
    si = C.SelectedIndex(ST1, "s", direction=1)
    g = C.RelationGraph({"series": ST1}); g.time_adjacency("series", ["y"]); g.selected_index(si, sigma=1.0)
    rep = g.report()
    kr = R1().summary["levels"]["level1_relations"]["relation_graph"]
    ok = set(rep["relations"]) == set(kr["relations"])
    det = {}
    for k, v in rep["relations"].items():
        for f in ("energy", "radius", "edges", "edges_nonzero"):
            same = kr["relations"][k][f] == v[f]
            ok &= same
            det[f"{k}.{f}"] = [v[f], kr["relations"][k][f]]
    ok &= kr["total_energy"] == rep["total_energy"] and kr["consistency_radius"] == rep["consistency_radius"]
    spans = [sp.to_json() for sp in si.segment()]
    ok &= eq(R1().summary["levels"]["selected_indices"][0]["spans"], spans)
    return ok, {"total_energy": [rep["total_energy"], kr["total_energy"]], "n_spans": len(spans), "fields": det}


@crit("K2_reproduce_example2")
def k2():
    st = ST2
    fused = EX2.FUSE.apply_as_stream(st, B, "fused"); gyro = EX2.GYRO_ONLY.apply_as_stream(st, B, "rate_path")
    ref = EX2.REF_ONLY.apply_as_stream(st, {"f": "a", "m": "b"}, "reference_path")
    g = C.RelationGraph({s.name: s for s in (st, fused, gyro, ref)})
    g.derived("unit0", "fused", EX2.FUSE, B, sigma={"q": np.deg2rad(1.0)})
    g.time_adjacency("fused", ["q"], sigma={"q": np.deg2rad(1.0)})
    g.equal_time("rate_path", "reference_path", [("q", "q")], sigma={"q": np.deg2rad(5.0)})
    rep = g.report()
    E = [C.sample_events(st, ["w"]), C.saturation_events(st, "w"), C.crossing_events(st, "w", 0.0, "up", component=0)]
    eg = C.EventGraph(E); eg.relate(0, 0, 0.05, "causal"); eg.relate(2, 2, 10.0, "causal"); eg.relate(1, 0, 0.05, "symmetric")
    er = eg.report()
    L1 = R2().summary["levels"]["level1_relations"]
    kr, ke = L1["relation_graph"], L1["event_graph"]
    ok = set(rep["relations"]) == set(kr["relations"])
    for k, v in rep["relations"].items():
        for f in ("energy", "radius", "edges_nonzero"):
            ok &= kr["relations"][k][f] == v[f]
    for f in ("n_events", "n_edges", "tau_s"):
        ok &= ke[f] == er[f]
    ok &= eq(ke["isi"], er["isi"])
    return ok, {"energies": {k: [v["energy"], kr["relations"][k]["energy"]] for k, v in rep["relations"].items()},
                "event_graph": {f: [er[f], ke[f]] for f in ("n_events", "n_edges", "tau_s")}}


@crit("K3_reproduce_dynamics_variance_linegraph")
def k3():
    S = R3().summary["levels"]
    DL = C.DynamicLinearRelation("x", "y", sigma=0.1, width=5.0, step=1.0)
    core = DL.run(ST3)
    kd = [d for d in S["dynamics"]["dynamic_linear"] if "result" in d][0]["result"]
    keys = ("F", "dF_dt", "present", "appear", "disappear", "energy_vs_first_snapshot", "regime")
    ok = all(eq(core[k], kd[k]) for k in keys)
    det = {"dyn_keys_equal": {k: eq(core[k], kd[k]) for k in keys}}
    for ch in ("x", "y"):
        cv = C.variance_scale_series(ST3, ch, 5.0, 1.0)
        kv = [v for v in S["variance"]["series"] if v["channel"] == ch][0]["series"]
        e = eq(cv["alpha"], kv["alpha"]) and eq(cv["haar_variance"], kv["haar_variance"])
        det[f"variance_{ch}"] = e
        ok &= e
    g = C.RelationGraph({"p": ST3}); g.time_adjacency("p", ["x", "y"], sigma=SIG3)
    it = LG.iterate(LG.from_relation_graph(g), levels=2, cap=200000)
    ki = S["levelk_relation_nodes"]["relation_graph"]["iterate"]
    det["iterate_equal"] = eq(it, ki)
    ok &= det["iterate_equal"]
    return ok, det


# ------------------------------------------------------------------ K4 properties
@crit("K4_operator_properties")
def k4():
    runs = {"K1": R1(), "K2": R2(), "K3": R3(), "ex1_index": R1idx()}
    names = set()
    det = {}
    ok = True
    for nm, R in runs.items():
        pc = R.summary["property_checks"]
        names |= set(pc)
        det[nm] = {"all_hold": R.summary["all_property_checks_hold"], "checks": sorted(pc)}
        ok &= R.summary["all_property_checks_hold"]
    need = {"L.symmetric", "L.psd_random_forms", "L.energy_identity_linear_blocks", "δ.linear", "Δ.shift_invariance",
            "W.physical_in_unit_interval", "W.observed_span_nondecreasing", "V.constant_invariance", "V.quadratic_scaling",
            "Λ.dual_reconstruction", "P.carrier_increasing_time_preserved"}
    det["missing"] = sorted(need - names)
    ok &= not det["missing"]
    return ok, det


# ------------------------------------------------------------------ K5 determinism / hash
@crit("K5_determinism_and_mode_hash")
def k5():
    a = run([ST1], SPEC1, MODE1); b = run([ST1], SPEC1, MODE1)
    h1 = hashlib.sha256(canon_summary(a).encode()).hexdigest(); h2 = hashlib.sha256(canon_summary(b).encode()).hexdigest()
    ok = h1 == h2 and a.mode_hash == b.mode_hash
    m = Mode.from_dict(MODE1).to_dict()
    perm = json.loads(json.dumps({k: m[k] for k in reversed(list(m))}))
    ok &= Mode.from_dict(perm).hash == Mode.from_dict(m).hash
    pres = {p: Mode.preset(p) for p in PRESETS}
    exp_eq = all(Mode.from_dict(pres[p].to_dict()).hash == pres[p].hash for p in pres)
    exp_eq &= all(Mode.from_dict({"preset": p}).hash == pres[p].hash for p in pres)
    distinct = len({v.hash for v in pres.values()}) == len(pres) == 4
    base = Mode.preset("clock_default").hash
    changes = {"window_basis": {"windows": {"basis": "declared", "width": 10.0, "step": 2.0}},
               "weight_basis": {"weights": {"basis": "observed"}},
               "event_kind": {"events": [{"kind": "crossings", "level": 50}]},
               "relation_nodes": {"levels": {"relation_nodes": 3}}}
    diff = {k: Mode.preset("clock_default", **v).hash != base for k, v in changes.items()}
    ok &= exp_eq and distinct and all(diff.values())
    return ok, {"summary_sha": [h1, h2], "preset_expansion_equal": exp_eq, "presets_distinct": distinct, "changed": diff}


# ------------------------------------------------------------------ K6 CLI
@crit("K6_cli_roundtrip")
def k6():
    # fixed dir name so kernel_results.json is byte-identical across runs (P0 housekeeping r1, Blake t48s3)
    d = os.path.join(tempfile.gettempdir(), "kernel_k6_fixed")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    spec = copy.deepcopy(SPEC1); spec["mode"] = MODE1
    spec["streams"] = [{"name": ST1.name, "clock": ST1.clock, "channels": [c.to_json() for c in ST1.channels]}]
    save_spec(os.path.join(d, "spec.json"), spec)
    save_npz(os.path.join(d, "data.npz"), {ST1.name: {"t": ST1.t, **{c.name: ST1.data[c.name] for c in ST1.channels}}})
    py = sys.executable
    p = subprocess.run([py, "-m", "network_engine.kernel", "run", os.path.join(d, "spec.json"), os.path.join(d, "data.npz"),
                        "-o", os.path.join(d, "out")], cwd=ROOT, capture_output=True, text=True)
    ok = p.returncode == 0
    with open(os.path.join(d, "spec.json"), encoding="utf-8") as fh:
        spec_l = json.load(fh)
    inproc = run(load_npz(os.path.join(d, "data.npz")), spec_l)
    with open(os.path.join(d, "out", "summary.json"), encoding="utf-8") as fh:
        cli = json.load(fh)
    same = canonical(cli) == canon_summary(inproc)
    with open(os.path.join(d, "out", "mode.json"), encoding="utf-8") as fh:
        mh = Mode.from_dict(json.load(fh)).hash == inproc.mode_hash
    p2 = subprocess.run([py, "-m", "network_engine.kernel", "run", os.path.join(d, "spec.json"), os.path.join(d, "data.npz"),
                         "-o", os.path.join(d, "out2"), "--preset", "index_default"], cwd=ROOT, capture_output=True, text=True)
    with open(os.path.join(d, "out2", "summary.json"), encoding="utf-8") as fh:
        cli2 = json.load(fh)
    pre = p2.returncode == 0 and cli2["mode_hash"] == Mode.preset("index_default").hash and cli2["preset"] == "index_default"
    ok &= same and mh and pre
    return ok, {"exit": [p.returncode, p2.returncode], "summary_equal": same, "mode_json_hash_equal": mh,
                "preset_override": pre, "stderr": (p.stderr + p2.stderr)[-500:], "dir": "<TEMP>/kernel_k6_fixed"}


# ------------------------------------------------------------------ K7 two modes
def _brute(ticks, W):
    out = set()
    for i in range(len(ticks)):
        for j in range(len(ticks)):
            D = int(ticks[j] - ticks[i])
            if i != j and 0 < D <= W:
                out.add((i, j, D))
    return out


def _mat_set(M):
    return set(zip(M.rows.tolist(), M.cols.tolist(), M.D.tolist()))


@crit("K7a_two_modes_index_vs_clock")
def k7a():
    R = R1idx(); S = R.state
    si = C.SelectedIndex(ST1, "s", 1)
    good = [sp for sp in si.segment() if sp.valid and sp.i1 - sp.i0 + 1 >= 3]
    ok = len(S.carriers["series"]) == len(good)
    tick = R.summary["mode"]["tick"]; W = int(np.rint(0.6 / tick))
    s, t = np.asarray(ST1.data["s"]), ST1.t
    det = {"n_carriers": [len(good), len(S.carriers["series"])], "pairs": []}
    for sp, cn in zip(good, S.carriers["series"]):
        cr = S.raw_carriers[cn]
        ok &= np.array_equal(cr.t, 1 * s[sp.i0:sp.i1 + 1]) and np.array_equal(cr.data["__t__"], t[sp.i0:sp.i1 + 1])
        idx = [i for i, (rec, _) in enumerate(S.events) if rec["stream"] == cn]
        M = [m for (a, b, m) in S.eg.matrices if a == idx[0] and b == idx[0]][0]
        bf = _brute(np.rint(cr.t / tick).astype(np.int64), W)
        ok &= _mat_set(M) == bf
        det["pairs"].append(len(bf))
    Rc = run([ST1], SPEC1, {**MODE1, "windows": {"basis": "declared", "width": 50.0, "step": 10.0, "interval_window": 3.0}})
    Sc = Rc.state
    Wc = int(np.rint(3.0 / tick))
    M = [m for (a, b, m) in Sc.eg.matrices if a == 0 and b == 0][0]
    bf = _brute(np.rint(t / tick).astype(np.int64), Wc)
    ok &= _mat_set(M) == bf
    det["clock_pairs"] = len(bf)
    return ok, det


@crit("K7b_two_modes_weight_basis")
def k7b():
    y = np.asarray(ST1.data["y"])
    det, ok = {}, True
    for basis in ("physical", "observed"):
        R = run([ST1], SPEC1, {**MODE1, "weights": {"basis": "observed", "per_channel": {"y": basis}}})
        w = R.state.weights["series"]["w"]["y"]
        if basis == "physical":
            exp = y / 100.0
        else:
            lo, hi = np.minimum.accumulate(y), np.maximum.accumulate(y)
            with np.errstate(invalid="ignore", divide="ignore"):
                exp = np.where(hi - lo > 0, (y - lo) / np.where(hi - lo > 0, hi - lo, 1), np.nan)
        same_nan = np.array_equal(np.isnan(w), np.isnan(exp))
        f = ~np.isnan(exp)
        err = float(np.max(np.abs(w[f] - exp[f])))
        tw = R.state.weights["series"]["w"]["__tuple_mean__"]
        G = R.state.rel_nodes
        rw = R.state.arrays["L1_relation_weight"]
        e2 = 0.5 * (tw[G.u] + tw[G.v])
        rn = np.array_equal(np.isnan(rw), np.isnan(e2)) and np.array_equal(rw[~np.isnan(e2)], e2[~np.isnan(e2)])
        det[basis] = {"max_err": err, "nan_positions_equal": same_nan, "relation_node_weights_exact": rn}
        ok &= err <= 1e-15 and same_nan and rn
    return ok, det


@crit("K7c_two_modes_events")
def k7c():
    y, t = np.asarray(ST1.data["y"]), ST1.t
    Ra = run([ST1], SPEC1, {**MODE1, "events": [{"kind": "samples", "stream": "series"}]})
    na = len(Ra.state.events[0][1].ticks)
    Rb = run([ST1], SPEC1, {**MODE1, "events": [{"kind": "crossings", "stream": "series", "channel": "y", "level": 50, "direction": "up"}]})
    es = Rb.state.events[0][1]
    k = np.flatnonzero((y[:-1] < 50) & (50 <= y[1:])) + 1
    tc = t[k - 1] + (50 - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1])
    tick = Rb.summary["mode"]["tick"]
    ok = na == len(t) and len(es.ticks) == len(k) and np.array_equal(es.ticks, np.rint(tc / tick).astype(np.int64))
    return ok, {"samples": [len(t), na], "crossings": [len(k), len(es.ticks)]}


@crit("K7d_two_modes_windows")
def k7d():
    t = ST1.t
    R = run([ST1], SPEC1, MODE1)
    m = R.summary["mode"]["windows"]
    width = m["samples_per_window"] * float(np.median(np.diff(t)))
    step = m["step_fraction"] * width
    snaps = R.summary["levels"]["dynamics"]["graph_snapshots"]
    ok = all(s["width"] == width and s["step"] == step for s in snaps) and len(snaps) > 0
    Rd = run([ST1], SPEC1, {**MODE1, "windows": {"basis": "declared", "width": 40.0, "step": 7.5, "interval_window": 3.0}})
    sd = Rd.summary["levels"]["dynamics"]["graph_snapshots"]
    ok &= all(s["width"] == 40.0 and s["step"] == 7.5 for s in sd) and len(sd) > 0
    vs = Rd.summary["levels"]["variance"]["series"]
    ok &= all(v["width"] == 40.0 and v["step"] == 7.5 for v in vs)
    return ok, {"data_width": [width, snaps[0]["width"]], "data_step": [step, snaps[0]["step"]]}


# ------------------------------------------------------------------ K8 invalid modes
@crit("K8_invalid_modes_refused")
def k8():
    ramp = C.Stream("r", "c", np.arange(50.0), (C.ChannelSpec("s", C.parse("m")), C.ChannelSpec("y", lo=0.0, hi=1.0)),
                    {"s": np.arange(50.0), "y": np.full(50, 0.5)})
    rspec = {"selected_indices": [{"stream": "r", "channel": "s", "direction": -1}]}
    cases = {
        "1_no_monotone_span": ([ramp], rspec, {"preset": "index_default"}, "primary_index"),
        "2_scope_all": ([ST1], SPEC1, {"primary_index": {"kind": "selected_index", "index": 0, "scope": "all"}}, "scope"),
        "3_index_with_derived": ([ST1], SPEC1, {"preset": "index_default", "relation_types": ["derived", "time_adjacency"]}, "relation_types"),
        "4_physical_without_bounds": ([ST1], SPEC1, {"weights": {"basis": "physical"}}, "weights"),
        "5_coupling_without_dynamics": ([ST1], SPEC1, {"levels": {"dynamics": False}}, "levels.coupling"),
        "6_crossings_without_level": ([ST1], SPEC1, {"events": [{"kind": "crossings"}]}, "events[0]"),
        "7_unknown_key": ([ST1], SPEC1, {"bogus": 1}, "bogus"),
        "8_window_wider_than_span": ([ST1], SPEC1, {"preset": "index_default", "windows": {"basis": "declared", "width": 50.0, "step": 1.0}}, "windows.width"),
        "9_unknown_preset": ([ST1], SPEC1, {"preset": "nope"}, "preset"),
    }
    det, ok = {}, True
    for nm, (data, spec, mode, field) in cases.items():
        try:
            run(data, spec, mode)
            det[nm] = "NOT REFUSED"; ok = False
        except ModeError as e:
            good = field in str(e) and getattr(e, "stage", "mode construction") in ("mode construction", "validation (before operators)")
            det[nm] = {"refused": True, "names_field": field in str(e), "stage": getattr(e, "stage", "mode construction"),
                       "msg": str(e)[:160]}
            ok &= good
        except Exception as e:  # wrong exception type
            det[nm] = f"WRONG TYPE {type(e).__name__}: {e}"; ok = False
    return ok, det


# ------------------------------------------------------------------ K9 core untouched
@crit("K9_core_untouched")
def k9():
    lock = open(os.path.join(CRIT, "KERNEL_CRITERIA_LOCK.txt"), encoding="utf-8").read().splitlines()
    rec = {}
    in_core = False
    for ln in lock:
        if ln.startswith("# core module"):
            in_core = True; continue
        parts = ln.split()
        if in_core and len(parts) == 2 and parts[1].endswith(".py"):
            rec[parts[1]] = parts[0]
    now = {f: sha(os.path.join(CORE, f)) for f in sorted(os.listdir(CORE)) if f.endswith(".py")}
    changed = sorted(f for f in rec if now.get(f) != rec[f])
    new = sorted(set(now) - set(rec))
    return (not changed and not new and len(rec) > 0), {"checked": len(rec), "changed": changed, "new": new}


# ------------------------------------------------------------------ K10 null vs zero
def _null_stream(fill_zero=False):
    rng = np.random.default_rng(10)
    n = 60
    t = np.cumsum(rng.uniform(0.05, 0.15, n))
    x = rng.uniform(-0.9, 0.9, n)
    zeros, nulls = [10, 11, 40], [5, 6, 20, 33, 59]
    x[zeros] = 0.0
    x[nulls] = 0.0 if fill_zero else np.nan
    return t, x, zeros, nulls


def _k10_run(t, x):
    spec = {"streams": [{"name": "n", "clock": "c", "channels": [{"name": "x", "unit": "1", "lo": -1.0, "hi": 1.0}]}],
            "relations": [{"type": "time_adjacency", "stream": "n", "channels": ["x"], "sigma": {"x": 0.1}}]}
    mode = {"events": [{"kind": "samples", "stream": "n", "channels": ["x"]},
                       {"kind": "crossings", "stream": "n", "channel": "x", "level": 0.5, "direction": "up"}],
            "weights": {"basis": "physical"}, "levels": {"dynamics": False, "variance": False, "coupling": False}}
    return run({"n": {"t": t, "x": x}}, spec, mode)


@crit("K10_null_vs_zero")
def k10():
    t, x, zeros, nulls = _null_stream()
    R = _k10_run(t, x); S = R.state
    p = np.isfinite(x)
    det, ok = {}, True
    det["i_samples"] = [int(p.sum()), len(S.events[0][1].ticks)]
    ok &= det["i_samples"][0] == det["i_samples"][1]
    both = p[:-1] & p[1:]
    rel = R.summary["levels"]["level1_relations"]["relation_graph"]
    n_edges = sum(v["edges"] for v in rel["relations"].values())
    touch = False
    for b in S.rg.blocks:
        rn, rows = S.stream_rows[b.src_stream]
        touch |= bool(np.any(~p[rows[np.asarray(b.src)]]) or np.any(~p[rows[np.asarray(b.dst)]]))
        ok &= bool(np.all(rows[np.asarray(b.dst)] - rows[np.asarray(b.src)] == 1))
    det["ii_edges"] = [int(both.sum()), n_edges, "touches_null" if touch else "no edge touches a null"]
    ok &= n_edges == int(both.sum()) and not touch
    k = np.flatnonzero(both)
    Ebf = float(np.sum(((x[k + 1] - x[k]) / 0.1) ** 2))
    det["iii_energy"] = [Ebf, rel["total_energy"]]
    ok &= abs(rel["total_energy"] - Ebf) <= 1e-12 * Ebf
    w = S.weights["n"]["w"]["x"]
    ok_w = np.array_equal(np.isnan(w), ~p) and np.all(w[zeros] == 0.5)
    det["iv_weights"] = bool(ok_w)
    ok &= ok_w
    t0, x0, _, _ = _null_stream(fill_zero=True)
    R0 = _k10_run(t0, x0)
    n0 = sum(v["edges"] for v in R0.summary["levels"]["level1_relations"]["relation_graph"]["relations"].values())
    det["v_zero_filled_edges"] = [len(t0) - 1, n0]
    ok &= n0 == len(t0) - 1
    kc = np.flatnonzero(p[:-1] & p[1:] & (np.nan_to_num(x[:-1], nan=9) < 0.5) & (0.5 <= np.nan_to_num(x[1:], nan=-9))) + 1
    det["vi_crossings"] = [len(kc), len(S.events[1][1].ticks)]
    ok &= len(kc) == len(S.events[1][1].ticks)
    return ok, det


# ------------------------------------------------------------------ K11 gating
def _gate_data(spurious=True):
    t = np.round(np.arange(0.0, 60.0, 0.1), 10)
    n = len(t)
    s = np.empty(n)
    for i, tt in enumerate(t):
        s[i] = tt if tt < 15 else (15.0 if tt < 25 else (15.0 - (tt - 25) if tt < 40 else (tt - 40)))
    cls = np.sign(np.diff(s))
    y_pred = np.zeros(n, bool); y_pred[1:] = cls > 0
    y = np.where(y_pred, np.sin(t), np.nan)
    state = np.where((t < 20) | (t >= 35), 1.0, 0.0)
    z = np.where(state == 1, np.cos(t), np.nan)
    spur = np.flatnonzero(state == 0)[[5, 50, 100]]
    if spurious:
        z[spur] = 0.25
    return t, s, y, state, z, y_pred, spur


def _gate_spec(pred_z=None):
    return {"streams": [{"name": "g", "clock": "c", "channels": [{"name": "s", "unit": "m"}, {"name": "y", "unit": "1"},
                                                                 {"name": "state", "unit": "1"}, {"name": "z", "unit": "1"}]},
                        {"name": "h", "clock": "c2", "channels": [{"name": "q", "unit": "1"}]}],
            "selected_indices": [{"stream": "g", "channel": "s", "direction": 1}],
            "availability": [{"stream": "g", "channel": "y", "when": {"index": "increasing"}},
                             {"stream": "g", "channel": "z", "when": pred_z or {"channel": "state", "op": "==", "value": 1}}],
            "relations": [{"type": "time_adjacency", "stream": "g", "channels": ["y"], "sigma": {"y": 1.0}},
                          {"type": "time_adjacency", "stream": "g", "channels": ["z"], "sigma": {"z": 1.0}}]}


def _gate_run(enf, pred_z=None):
    t, s, y, state, z, _, _ = _gate_data()
    data = {"g": {"t": t, "s": s, "y": y, "state": state, "z": z}, "h": {"t": np.arange(5.0), "q": np.ones(5)}}
    return run(data, _gate_spec(pred_z), {"availability_enforcement": enf, "events": [],
                                         "windows": {"basis": "declared", "width": 5.0, "step": 1.0, "interval_window": 0.5}})


@crit("K11_conditional_gating")
def k11():
    from network_engine.kernel.pipeline import runs as RUNS
    t, s, y, state, z, y_pred, spur = _gate_data()
    det, ok = {}, True
    R = _gate_run("gate"); S = R.state
    av = R.summary["levels"]["level0_tuples"]["availability"]["g"]
    pred_spans = [(float(t[a]), float(t[b])) for a, b in RUNS(y_pred)]
    got = [(sp["t_start"], sp["t_end"]) for sp in av["y"]["activity_spans"]]
    det["i_y_spans"] = {"pred": pred_spans, "got": got}
    ok &= pred_spans == got
    gz = av["z"]
    ok_g = gz["gated_out"] == 3 and gz["t_present_outside_condition"] == t[spur].tolist() and \
        gz["n_present"] == int((state == 1).sum())
    Rc = _gate_run("check")
    cz = Rc.summary["levels"]["level0_tuples"]["availability"]["g"]["z"]
    ok_c = cz["present_outside_condition"] == 3 and cz["n_present"] == int((state == 1).sum()) + 3
    try:
        _gate_run("strict"); ok_s = False
    except ModeError:
        ok_s = True
    det["ii"] = {"gate": ok_g, "check": ok_c, "strict_refused": ok_s}
    ok &= ok_g and ok_c and ok_s
    ev = R.summary["levels"]["dynamics"]["activity_events"]
    z_pred = state == 1
    ok_e = True
    for ch, m in (("y", y_pred), ("z", z_pred)):
        rr = RUNS(m)
        ap = sorted(e["t"] for e in ev if e["stream"] == "g" and e["channel"] == ch and e["event"] == "appear")
        dp = sorted(e["t"] for e in ev if e["stream"] == "g" and e["channel"] == ch and e["event"] == "disappear")
        ok_e &= ap == [float(t[a]) for a, _ in rr] and dp == [float(t[b]) for _, b in rr]
    det["iii_activity_events"] = ok_e
    ok &= ok_e
    span_of = np.full(len(t), -1)
    for j, (a, b) in enumerate(RUNS(y_pred)):
        span_of[a:b + 1] = j
    inside = True
    ny = 0
    for b in S.rg.blocks:
        rn, rows = S.stream_rows[b.src_stream]
        if "[y]" not in b.src_stream:
            continue
        u, v = rows[np.asarray(b.src)], rows[np.asarray(b.dst)]
        ny += len(u)
        inside &= bool(np.all((span_of[u] == span_of[v]) & (span_of[u] >= 0)))
    det["iv_y_edges_inside_spans"] = [inside, ny]
    ok &= inside and ny > 0
    try:
        _gate_run("gate", pred_z={"stream": "h", "channel": "q", "op": "==", "value": 1}); ok_v = False
    except ModeError:
        ok_v = True
    det["v_cross_stream_refused"] = ok_v
    ok &= ok_v
    return ok, det


# ------------------------------------------------------------------ K12 async
@crit("K12_async_interval_alignment")
def k12():
    rng = np.random.default_rng(12)
    n = 300
    t = np.cumsum(rng.uniform(0.01, 0.2, n))
    isa = rng.uniform(size=n) < 0.5
    a = np.where(isa, rng.normal(size=n), np.nan)
    b = np.where(~isa, rng.normal(size=n), np.nan)
    W = 0.3
    spec = {"streams": [{"name": "as", "clock": "c", "channels": [{"name": "a", "unit": "1"}, {"name": "b", "unit": "1"}]}],
            "event_relations": [{"a": "A", "b": "B", "window": W, "mode": "causal"}]}
    mode = {"events": [{"id": "A", "kind": "samples", "stream": "as", "channels": ["a"]},
                       {"id": "B", "kind": "samples", "stream": "as", "channels": ["b"]}],
            "levels": {"dynamics": False, "variance": False, "coupling": False}}
    data = {"as": {"t": t, "a": a, "b": b}}
    R = run(data, spec, mode); S = R.state
    tick = R.summary["mode"]["tick"]
    ta, tb = np.rint(t[isa] / tick).astype(np.int64), np.rint(t[~isa] / tick).astype(np.int64)
    Wt = int(np.rint(W / tick))
    bf = {(i, j, int(tb[j] - ta[i])) for i in range(len(ta)) for j in range(len(tb)) if 0 < tb[j] - ta[i] <= Wt}
    M = [m for (x, y, m) in S.eg.matrices if x == 0 and y == 1][0]
    ok = _mat_set(M) == bf and len(bf) > 0
    av = R.summary["levels"]["level0_tuples"]["availability"]["as"]
    cnt = av["a"]["n_present"] == int(isa.sum()) and av["b"]["n_present"] == int((~isa).sum())
    ok &= cnt and np.array_equal(S.events[0][1].ticks, ta) and np.array_equal(S.events[1][1].ticks, tb)
    try:
        run(data, {**spec, "relations": [{"type": "equal_time", "a": "as", "b": "as", "pairs": [["a", "b"]], "sigma": {"a": 1.0}}]}, mode)
        ref = False; msg = ""
    except ModeError as e:
        msg = str(e); ref = "asynchronous" in msg
    ok &= ref
    return ok, {"pairs": [len(bf), len(M.rows)], "present_counts_preserved": cnt, "equal_time_refused": ref, "msg": msg[:160]}


# ------------------------------------------------------------------ main
def main():
    lock = open(os.path.join(CRIT, "KERNEL_CRITERIA_LOCK.txt"), encoding="utf-8").read().splitlines()
    lk = {ln.split()[1]: ln.split()[0] for ln in lock if "locked" in ln}
    lock_ok = {f: sha(os.path.join(CRIT, f)) == h for f, h in lk.items()}
    out = {"lock_verified": lock_ok, "results": {}}
    for name, fn in ORDER:
        try:
            ok, det = fn()
            out["results"][name] = {"pass": bool(ok), "detail": _jsonable(det)}
        except Exception as e:
            out["results"][name] = {"pass": False, "detail": f"EXCEPTION {type(e).__name__}: {e}",
                                    "traceback": traceback.format_exc()[-1500:]}
        print(f"{'PASS' if out['results'][name]['pass'] else 'FAIL'}  {name}", flush=True)
    out["n_pass"] = sum(r["pass"] for r in out["results"].values())
    out["n_fail"] = len(out["results"]) - out["n_pass"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "kernel_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True, ensure_ascii=False)
    print("lock:", lock_ok, f"pass={out['n_pass']} fail={out['n_fail']}")


if __name__ == "__main__":
    main()
