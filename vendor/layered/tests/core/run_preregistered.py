"""Evaluate every pre-registered criterion (C1-C36) exactly as locked. SYNTHETIC data only.
Verifies the criteria-file hashes in CRITERIA_LOCK.txt first. Writes outputs/test_results/preregistered_results.json."""
from __future__ import annotations

import hashlib, json, os, re, sys, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CORE = os.path.join(REPO, "src", "network_engine")
CRIT = os.environ.get("NETWORK_ENGINE_CORE_CRITERIA", os.path.join(REPO, "private", "criteria", "core"))
OUT = os.environ.get("NETWORK_ENGINE_TEST_OUT", os.path.join(REPO, "outputs", "test_results"))
sys.path.insert(0, os.path.join(REPO, "src"))
if not os.path.isfile(os.path.join(CRIT, "CRITERIA_LOCK.txt")):
    sys.exit(f"criteria files not found in {CRIT} (they live in the untracked private/ folder)")
import network_engine as C  # noqa: E402
from network_engine.errors import *  # noqa: E402,F403
from network_engine.examples import selected_index_synthetic as EX1, nine_axis_synthetic as EX2  # noqa: E402

RES = {}


def crit(name):
    def deco(fn):
        try:
            ok, detail = fn()
        except Exception as e:  # an unexpected exception is a FAIL, reported verbatim
            ok, detail = False, {"exception": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
        RES[name] = {"pass": bool(ok), "detail": detail}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, default=str)[:300]}")
        return fn
    return deco


def raises(exc, f):
    try:
        f()
    except exc:
        return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------- lock check
lock = open(os.path.join(CRIT, "CRITERIA_LOCK.txt"), encoding="utf-8").read().split()
hashes = {lock[i + 1]: lock[i] for i in range(len(lock)) if lock[i].endswith(".json") is False and i + 1 < len(lock) and lock[i + 1].endswith(".json")}
lock_ok = all(hashlib.sha256(open(os.path.join(CRIT, f), "rb").read()).hexdigest() == h for f, h in hashes.items())
print("criteria files:", sorted(hashes), "hashes match lock:", lock_ok)

st1, labels = EX1.make()
si = C.SelectedIndex(st1, "s", 1, 0.0)
st2, truth = EX2.make()
fused = EX2.FUSE.apply_as_stream(st2, EX2.BIND, "fused")
gyro = EX2.GYRO_ONLY.apply_as_stream(st2, EX2.BIND, "rate_path")


@crit("C1_reindex_roundtrip")
def _():
    rng = np.random.default_rng(1); es, et = 0.0, 0.0
    for sp in si.segment():
        if sp.kind == "flat" or not sp.valid:
            continue
        sq = rng.uniform(*sp.s_range, 1000)
        sol = [r for r in si.invert(sq) if r["span"] == sp.id][0]
        es = max(es, np.max(np.abs(si.s_at(sol["t"]) - sol["s"])))
        tq = rng.uniform(*sp.t_range, 1000)
        sol2 = [r for r in si.invert(si.s_at(tq)) if r["span"] == sp.id][0]
        et = max(et, np.max(np.abs(sol2["t"] - tq[sol2["query_mask"]])))
    return es < 1e-9 and et < 1e-9, {"max_s_err": es, "max_t_err": et}


@crit("C2_interval_classes")
def _():
    acc = float(np.mean(si.interval_classes() == np.array(labels)))
    fl = int(si.flagged_mask()[np.array(labels) == 1].sum())
    return acc == 1.0 and fl == 0, {"accuracy": acc, "increasing_flagged": fl}


@crit("C3_time_never_lost")
def _():
    t0 = st1.t.copy()
    grid = np.linspace(st1.data["s"].min(), st1.data["s"].max(), 500)
    rows = si.reindex(grid, ["y"])
    err = max(np.max(np.abs(r["values"]["y"] - np.interp(r["t"], st1.t, st1.data["y"]))) for r in rows)
    has_t = all("t" in r and len(r["t"]) == len(r["s"]) for r in rows)
    return has_t and err <= 1e-12 and np.array_equal(t0, st1.t), {"max_err": float(err), "rows": len(rows)}


@crit("C4_quaternion_norm")
def _():
    e = float(np.max(np.abs(np.linalg.norm(fused.data["q"], axis=1) - 1)))
    return e < 1e-6, {"max_norm_err": e}


@crit("C5_manifold_violation")
def _():
    q = np.tile([1.001, 0, 0, 0], (3, 1))
    return raises(ManifoldError, lambda: C.Stream("x", "c", np.array([0., 1., 2.]), (EX2.QSPEC,), {"q": q})), {}


@crit("C6_unit_errors")
def _():
    st = C.Stream("x", "c", np.arange(3.0), (C.ChannelSpec("f", C.parse("kg s^-2 A^-1")),), {"f": np.zeros(3)})
    dm = C.DerivedMap("m", {"r": C.parse("s^-1")}, (C.ChannelSpec("o"),), lambda t, x: {"o": x["r"]})
    a = raises(UnitError, lambda: dm.bind(st, {"r": "f"}))
    b = raises(UnitError, lambda: C.sum_map("s", {"a": C.parse("m"), "b": C.parse("s")}, "o"))
    return a and b, {"slot_mismatch_raises": a, "m_plus_s_raises": b}


@crit("C7_unit_scale_invariance")
def _():
    sd, _ = EX2.make(rate_in_deg=True)
    fd = EX2.FUSE.apply_as_stream(sd, EX2.BIND, "fused")
    e = float(np.max(np.abs(fd.data["q"] - fused.data["q"])))
    return e <= 1e-12, {"max_diff": e}


@crit("C8_range_saturation")
def _():
    spec = C.ChannelSpec("v", C.parse("1"), lo=-1.0, hi=1.0)
    r = raises(RangeError, lambda: C.Stream("x", "c", np.arange(3.0), (spec,), {"v": np.array([0, 2.0, 0])}))
    out = {}
    ok = r
    for ch in ("a", "w", "b"):
        f = st2.spec(ch).saturation(st2.data[ch]); tr = truth["over"][ch]
        tp = int((f & tr).sum()); P = tp / f.sum() if f.sum() else (1.0 if not tr.any() else 0.0)
        R = tp / tr.sum() if tr.sum() else (1.0 if not f.any() else 0.0)
        out[ch] = {"precision": P, "recall": R, "n_true": int(tr.sum())}
        ok &= P == 1.0 and R == 1.0
    return ok, {"out_of_bound_raises": r} | out


@crit("C9_time_axis")
def _():
    sp = (C.ChannelSpec("v"),)
    a = raises(TimeAxisError, lambda: C.Stream("x", "c", np.array([0., 1., 1.]), sp, {"v": np.zeros(3)}))
    b = raises(FiniteError, lambda: C.Stream("x", "c", np.array([0., np.nan, 2.]), sp, {"v": np.zeros(3)}))
    c = raises(FiniteError, lambda: C.Stream("x", "c", np.array([0., 1., 2.]), sp, {"v": np.array([0, np.inf, 0])}))
    d = raises(TimeAxisError, lambda: C.Stream("x", "c", np.array([0., 1e-50]), sp, {"v": np.zeros(2)}))
    return a and b and c and d, {"non_increasing": a, "nan_t": b, "inf_value": c, "below_floor": d}


@crit("C10_causal_order")
def _():
    E = C.Event; L = {"a": 20, "b": 20, "c": 20}
    rng = np.random.default_rng(3); rel = []
    for _ in range(25):   # forward in a hidden global rank -> acyclic
        s1, s2 = rng.choice(list(L), 2, replace=False); i = int(rng.integers(0, 19)); j = int(rng.integers(i + 1, 20))
        rel.append((E(s1, i), E(s2, j)))
    co = C.CausalOrder(L, rel)
    cyc = raises(CausalOrderError, lambda: co.add(E("b", 19), E("a", 0)).add(E("a", 1), E("b", 0)))
    back = raises(CausalOrderError, lambda: C.CausalOrder(L, [(E("a", 5), E("b", 1)), (E("b", 1), E("a", 2))]))
    nodes = [E(s, i) for s in L for i in range(L[s])]; ix = {n: k for k, n in enumerate(nodes)}
    R = np.zeros((60, 60), bool)
    for s in L:
        for i in range(19):
            R[ix[E(s, i)], ix[E(s, i + 1)]] = True
    for a, b in rel:
        R[ix[a], ix[b]] = True
    for k in range(60):
        R |= R[:, [k]] & R[[k], :]
    mism = 0
    for _ in range(200):
        a, b = nodes[rng.integers(60)], nodes[rng.integers(60)]
        mism += co.precedes(a, b) != bool(R[ix[a], ix[b]])
    return cyc and back and mism == 0, {"cycle_raises": cyc, "same_stream_backward_raises": back, "mismatches_of_200": int(mism)}


@crit("C11_clock_mismatch")
def _():
    a = C.Stream("a", "k1", np.arange(5.0), (C.ChannelSpec("v"),), {"v": np.zeros(5)})
    b = C.Stream("b", "k2", np.arange(5.0), (C.ChannelSpec("v"),), {"v": np.zeros(5)})
    return raises(ClockError, lambda: a.align(b)), {}


@crit("C12_fusion_accuracy")
def _():
    n0 = int(0.2 * st2.n)
    rms = lambda q: float(np.rad2deg(np.sqrt(np.mean(C.qangle(q[n0:], truth["q"][n0:]) ** 2))))
    f, g = rms(fused.data["q"]), rms(gyro.data["q"])
    return f < 2.0 and f < g, {"fused_rms_deg": f, "rate_only_rms_deg": g,
                               "disclosure": "range-exceeding bursts at t=2 s and 3 s lie inside the excluded first 20%"}


@crit("C13_json_schema")
def _():
    import jsonschema
    from network_engine.schema_export import SCHEMA
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    v = jsonschema.Draft202012Validator(SCHEMA)
    errs = {}
    for f in ("selected_index_instance.json", "nine_axis_instance.json"):
        inst = json.load(open(os.path.join(CORE, "examples", f), encoding="utf-8"))
        errs[f] = [e.message[:120] for e in v.iter_errors(inst)][:3]
    bad = json.load(open(os.path.join(CORE, "examples", "selected_index_instance.json"), encoding="utf-8"))
    del bad["streams"][0]["channels"][0]["unit"]
    bad_fails = not v.is_valid(bad)
    return all(not e for e in errs.values()) and bad_fails, {"errors": errs, "missing_unit_rejected": bad_fails}


@crit("C14_no_domain_words")
def _():
    words = ["depth", "drill", "drilling", "bore", "imu", "accel", "accelerometer", "gyro", "gyroscope",
             "magnetometer", "golf", "swing", "club", "wellbore"]
    pat = re.compile(r"\b(" + "|".join(words) + r")\b", re.I)
    hits = []
    for f in sorted(os.listdir(CORE)):
        if f.endswith(".py"):
            for i, line in enumerate(open(os.path.join(CORE, f), encoding="utf-8"), 1):
                if pat.search(line):
                    hits.append(f"{f}:{i}")
    return not hits, {"hits": hits}


def g1():
    g = C.RelationGraph({"series": st1})
    g.time_adjacency("series", ["y"])
    g.selected_index(si, sigma=0.1)
    return g


@crit("C15_laplacian_energy")
def _():
    g = C.RelationGraph({"series": st1}); g.time_adjacency("series", ["y", "s"], sigma={"s": 0.5})
    L = g.laplacian(); x = g.global_vector()
    lin = sum(float(np.sum(g.residuals(b) ** 2)) for b in g.blocks if b.linear)
    q = float(x @ (L @ x)); rel = abs(q - lin) / max(lin, 1e-300)
    Ld = L.toarray(); sym = float(np.max(np.abs(Ld - Ld.T))); mn = float(np.linalg.eigvalsh(Ld).min())
    return g.n_nodes <= 600 and rel <= 1e-9 and sym == 0 and mn >= -1e-9, {"rel_err": rel, "asym": sym, "min_eig": mn, "nodes": g.n_nodes}


@crit("C16_radius_localization")
def _():
    sp = (C.ChannelSpec("y", C.parse("1"), lo=0.0, hi=100.0),)
    t = np.arange(50.0)
    g = C.RelationGraph({"c": C.Stream("c", "k", t, sp, {"y": np.full(50, 50.0)})}); g.time_adjacency("c", ["y"])
    r0 = g.report()["consistency_radius"]
    y = np.full(50, 50.0); y[20] = 51.0
    g2 = C.RelationGraph({"c": C.Stream("c", "k", t, sp, {"y": y})}); g2.time_adjacency("c", ["y"])
    nz = set(np.nonzero(np.abs(g2.residuals(g2.blocks[0])).sum(1) > 0)[0].tolist())
    return r0 <= 1e-12 and nz == {19, 20}, {"radius_section": r0, "nonzero_edges(k->k+1)": sorted(nz)}


@crit("C17_selected_index_edges")
def _():
    g = g1(); b = [b for b in g.blocks if b.kind == "selected_index"][0]
    nz = np.abs(g.residuals(b)).sum(1) > 0
    return bool(np.array_equal(nz, si.flagged_mask())), {"agree_frac": float(np.mean(nz == si.flagged_mask()))}


@crit("C18_relation_unit_and_sigma")
def _():
    g = C.RelationGraph({"series": st1})
    a = raises(UnitError, lambda: g.add_linear("x", "series", "series", [0], [1], [[1, 1]], [[1, 1]], [C.parse("m")], [1.0]))
    b = raises(SchemaError, lambda: g.time_adjacency("series", ["s"]))
    return a and b, {"mixed_dims_raises": a, "missing_sigma_raises": b}


@crit("C19_smooth_limit")
def _():
    errs = []
    for dt in (0.01, 0.005):
        t = np.arange(0, 2 * np.pi, dt)
        g = C.RelationGraph({"z": C.Stream("z", "k", t, (C.ChannelSpec("x"),), {"x": np.sin(t)})})
        g.time_adjacency("z", ["x"], sigma={"x": 1.0})
        r = g.residuals(g.blocks[0])[:, 0] / dt
        errs.append(float(np.max(np.abs(r - np.cos(0.5 * (t[1:] + t[:-1]))))))
    ratio = errs[0] / errs[1]
    return 3.5 <= ratio <= 4.5, {"err": errs, "ratio": ratio}


# ------------------------------------------------------------ intervals (C20-C24)
def ev_bundle(scale=1.0, shift=0.0, seed=5):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.005, 0.015, 3000))
    x = np.sin(2 * np.pi * 0.7 * t) + 0.2 * rng.normal(size=len(t))
    st = C.Stream("e", "k", t * scale + shift, (C.ChannelSpec("x", C.parse("1"), lo=-3, hi=3),), {"x": x})
    S = C.sample_events(st); X = C.crossing_events(st, "x", 0.0, "both"); X.mark_scales["slope"] = 1.0 / scale
    S.mark_scales["x"] = 0.1
    eg = C.EventGraph([S, X]); eg.relate(0, 0, 0.03 * scale, "causal"); eg.relate(1, 1, 2.0 * scale, "causal")
    eg.relate(1, 0, 0.02 * scale, "symmetric")
    return [S, X], eg


def ev_outputs(sets, eg):
    u, v, D, w = eg.edges()
    return {"mats": [(M.rows.tobytes(), M.cols.tobytes(), M.D.tobytes()) for _, _, M in eg.matrices],
            "w": w.tobytes(), "isi": [json.dumps(C.isi_stats(s), sort_keys=True) for s in sets],
            "energy": eg.mark_consistency("x")}


@crit("C20a_shift_exact")
def _():
    sets, eg = ev_bundle()
    k = 1234567890123
    sh = [s.shifted(k) for s in sets]
    eg2 = C.EventGraph(sh)
    for ia, ib, M in eg.matrices:
        eg2.relate(ia, ib, {(0, 0): 0.03, (1, 1): 2.0, (1, 0): 0.02}[(ia, ib)], M.mode)
    a, b = ev_outputs(sets, eg), ev_outputs(sh, eg2)
    return a == b, {"identical": a == b, "n_edges": int(len(eg.edges()[0]))}


def compare_iv(eg, eg2, scale):
    dmax, same = 0, True
    for (_, _, M), (_, _, M2) in zip(eg.matrices, eg2.matrices):
        same &= M.pairs() == M2.pairs()
        if M.pairs() == M2.pairs():
            o1 = np.lexsort((M.cols, M.rows)); o2 = np.lexsort((M2.cols, M2.rows))
            dmax = max(dmax, int(np.max(np.abs(M2.D[o2] - np.rint(scale * M.D[o1]).astype(np.int64)))) if len(o1) else 0)
    return same, dmax


@crit("C20b_shift_float")
def _():
    sets, eg = ev_bundle(); sets2, eg2 = ev_bundle(shift=1234.5678)
    same, dmax = compare_iv(eg, eg2, 1.0)
    rel = max(abs(C.isi_stats(a)[k] - C.isi_stats(b)[k]) / abs(C.isi_stats(a)[k]) for a, b in zip(sets, sets2) for k in ("cv", "burstiness", "lv"))
    return same and dmax <= 1 and rel <= 1e-6, {"edge_sets_identical": same, "max_tick_diff": dmax, "max_rel_stat_diff": rel}


@crit("C21_rescale")
def _():
    sets, eg = ev_bundle(); sets2, eg2 = ev_bundle(scale=2.0)
    same, dmax = compare_iv(eg, eg2, 2.0)
    w1, w2 = eg.edges()[3], eg2.edges()[3]
    dw = float(np.max(np.abs(np.sort(w1) - np.sort(w2)))) if same else float("inf")
    rel = max(abs(C.isi_stats(a)[k] - C.isi_stats(b)[k]) / abs(C.isi_stats(a)[k]) for a, b in zip(sets, sets2) for k in ("cv", "burstiness", "lv"))
    return same and dmax <= 2 and dw <= 1e-6 and rel <= 1e-6, {"edge_sets_identical": same, "max_tick_dev": dmax, "max_weight_diff": dw, "max_rel_stat_diff": rel}


@crit("C22_interval_matrix_bruteforce")
def _():
    rng = np.random.default_rng(22); ok = True; W = 0.05
    for r in range(3):
        E = C.EventSet("r", "k", C.to_ticks(np.sort(rng.uniform(0, 10, 500)), 1e-9))
        Wt = int(np.rint(W / 1e-9))
        Dm = E.ticks[None, :] - E.ticks[:, None]
        I, J = np.nonzero((Dm > 0) & (Dm <= Wt)); bc = set(zip(I.tolist(), J.tolist()))
        I2, J2 = np.nonzero((np.abs(Dm) <= Wt) & ~np.eye(500, dtype=bool)); bs = set(zip(I2.tolist(), J2.tolist()))
        Mc = C.interval_matrix(E, E, W, "causal"); Ms = C.interval_matrix(E, E, W, "symmetric")
        ok &= Mc.pairs() == bc and Ms.pairs() == bs
        ok &= bool(np.all(Mc.D == Dm[Mc.rows, Mc.cols])) and bool(np.all(Ms.D == Dm[Ms.rows, Ms.cols]))
    return ok, {}


@crit("C23_isi_controls")
def _():
    rng = np.random.default_rng(23)
    P = C.isi_stats(C.EventSet("p", "k", C.to_ticks(np.cumsum(rng.exponential(0.1, 20000)), 1e-9)))
    Q = C.isi_stats(C.EventSet("q", "k", C.to_ticks(np.arange(1000) * 0.1, 1e-9)))
    I = np.tile([0.01, 1.0], 1000)
    A = C.isi_stats(C.EventSet("a", "k", C.to_ticks(np.cumsum(I), 1e-9)))
    ok = abs(P["cv"] - 1) < 0.03 and abs(P["burstiness"]) < 0.02 and abs(P["lv"] - 1) < 0.05
    ok &= Q["cv"] < 1e-6 and abs(Q["burstiness"] + 1) < 1e-6
    ok &= A["burstiness"] > 0.3 and A["lv"] > 1.5
    return ok, {"poisson": {k: P[k] for k in ("cv", "burstiness", "lv")}, "periodic": {k: Q[k] for k in ("cv", "burstiness")},
                "alternating": {k: A[k] for k in ("burstiness", "lv")}}


@crit("C24_crossings")
def _():
    rng = np.random.default_rng(24); f = 1.3
    t = np.r_[0.0, np.cumsum(rng.uniform(0.5e-3, 1.5e-3, 12000))]; t = t[t <= 10.0]
    st = C.Stream("z", "k", t, (C.ChannelSpec("x"),), {"x": np.sin(2 * np.pi * f * t)})
    E = C.crossing_events(st, "x", 0.0, "up")
    tc = E.ticks * E.tick_s
    err = float(np.max(np.abs(tc - np.round(tc * f) / f))) if E.n else None
    return E.n == 13 and err is not None and err <= 1e-6, {
        "n_up": E.n, "max_err_s": err,
        "note": "t=0 lies exactly on the level with no previous sample; by the stated convention it is not an event"}


# ------------------------------------------------------------ relation nodes (C25-C28)
def deg(G):
    return np.bincount(np.r_[G.u, G.v], minlength=G.n_below)


def cycle(n):
    return C.from_edges(n, np.arange(n), (np.arange(n) + 1) % n)


def regular3(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        stubs = rng.permutation(np.repeat(np.arange(n), 3)).reshape(-1, 2)
        a, b = stubs.min(1), stubs.max(1)
        if np.all(a != b) and len(set(zip(a.tolist(), b.tolist()))) == len(a):
            return C.from_edges(n, a, b)


def gnp(n, p, seed):
    rng = np.random.default_rng(seed); I, J = np.triu_indices(n, 1); k = rng.random(len(I)) < p
    return C.from_edges(n, I[k], J[k])


@crit("C25a_cycle")
def _():
    it = C.iterate(cycle(64), 3)
    ok = all(l["n_nodes"] == 64 and l["degree_min"] == 2 and l["degree_max"] == 2 for l in it["levels"][1:])
    ok &= len(it["levels"]) == 4 and all(r["repeat"] for r in it["repeat"])
    return ok, {"levels": it["levels"], "repeat": it["repeat"]}


@crit("C25b_regular")
def _():
    it = C.iterate(regular3(64, 25), 3)
    ds = [(l["degree_min"], l["degree_max"]) for l in it["levels"]]
    ok = ds == [(3, 3), (4, 4), (6, 6), (10, 10)] and all(r["repeat"] for r in it["repeat"])
    return ok, {"degrees": ds, "repeat": [r["repeat"] for r in it["repeat"]], "note": "trivially expected for regular graphs"}


@crit("C25c_star_negative")
def _():
    G = C.from_edges(31, np.zeros(30, int), np.arange(1, 31))
    it = C.iterate(G, 1); l = it["levels"][1]
    ok = l["n_nodes"] == 30 and l["n_edges"] == 435 and l["degree_min"] == l["degree_max"] == 29 and not it["repeat"][0]["repeat"]
    return ok, {"level1": l, "repeat": it["repeat"][0]}


@crit("C25d_identities")
def _():
    G = gnp(300, 0.02, 26); d = deg(G); dl = G.degrees()
    P, tot = G.adjacency_pairs()
    a = bool(np.all(dl == d[G.u] + d[G.v] - 2)); b = len(P) == int(np.sum(d * (d - 1) // 2)) == tot
    return a and b, {"degree_identity": a, "edge_count_identity": b, "E_L": len(P)}


@crit("C25e_cap")
def _():
    it = C.iterate(gnp(300, 0.02, 26), 4, cap=20000)
    ok = it["capped"] and all(l["n_edges"] <= 20000 for l in it["levels"])
    return ok, {"capped": it["capped"], "edges_per_level": [l["n_edges"] for l in it["levels"]]}


g2 = C.RelationGraph({s.name: s for s in (st2, fused)})
g2.derived("unit0", "fused", EX2.FUSE, EX2.BIND, sigma={"q": np.deg2rad(1.0)})
g2.time_adjacency("fused", ["q"], sigma={"q": np.deg2rad(1.0)})
g2.time_adjacency("unit0", ["a", "w", "b"])


@crit("C26_dual")
def _():
    RN = C.from_relation_graph(g2)
    orig = []
    for b in g2.blocks:
        orig += list(zip(g2.node_id(b.src_stream, b.src).tolist(), g2.node_id(b.dst_stream, b.dst).tolist()))
    a = sorted(map(tuple, RN.dual_edges().tolist())) == sorted(orig)
    _, eg = ev_bundle(); RE = C.from_event_graph(eg); u, v, _, _ = eg.edges()
    b = sorted(map(tuple, RE.dual_edges().tolist())) == sorted(zip(u.tolist(), v.tolist()))
    return a and b, {"relation_graph": a, "event_graph": b, "relation_nodes": RN.n}


def isi_of_ticks(tk):
    return np.diff(np.unique(tk)).astype(float)


@crit("C27a_coarsen_positive")
def _():
    rng = np.random.default_rng(27); tk = C.to_ticks(np.cumsum(rng.exponential(0.1, 20000)), 1e-9)
    lv = [isi_of_ticks((tk // int(b * 1e6)) * int(b * 1e6)) for b in (1, 2, 4, 8, 16)]
    reps = [C.repeat(lv[i], lv[i + 1]) for i in range(4)]
    cvs = [float(x.std() / x.mean()) for x in lv]
    return all(r["repeat"] for r in reps) and all(abs(c - 1) <= 0.1 for c in cvs), {"cv": cvs, "repeat": reps}


@crit("C27b_coarsen_negative")
def _():
    rng = np.random.default_rng(27); tk = C.to_ticks(np.cumsum(rng.exponential(0.1, 20000)), 1e-9)
    lv = [isi_of_ticks(tk[::2 ** j]) for j in range(4)]
    reps = [C.repeat(lv[i], lv[i + 1]) for i in range(3)]
    return all(not r["repeat"] for r in reps), {"cv": [float(x.std() / x.mean()) for x in lv], "repeat": reps}


EXPLORATORY = {}
try:
    RN = C.from_relation_graph(g2)
    EXPLORATORY["nine_axis_relation_nodes_iterate"] = C.iterate(RN, 2, cap=200000)
    _, eg = ev_bundle()
    EXPLORATORY["event_graph_relation_nodes_iterate"] = C.iterate(C.from_event_graph(eg), 2, cap=200000)
    E1 = C.sample_events(st1)
    EXPLORATORY["example1_sample_isi"] = C.isi_stats(E1)
except Exception as e:
    EXPLORATORY["error"] = f"{type(e).__name__}: {e}"
RES["C28_exploratory"] = {"pass": None, "detail": "reported only (no ground truth); see exploratory"}


# ------------------------------------------------------------ dynamics (C29-C33)
def pair_stream(gfun, seed=29, shift=0.0, walk_after=None, T=200.0):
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
abrupt_g = lambda t: np.where(t < 100, 1.5, 0.0)
DL = C.DynamicLinearRelation("x", "y", sigma=0.1, width=5.0, step=1.0)


@crit("C29_smooth_drift")
def _():
    st, _ = pair_stream(smooth_g); r = DL.run(st); m = np.array(r["t_mid_rel_s"])
    e = float(np.max(np.abs(np.array(r["F"]) - smooth_g(m))))
    de = float(np.sqrt(np.mean((np.array(r["dF_dt"]) - 0.5 * 2 * np.pi / 100 * np.cos(2 * np.pi * m / 100)) ** 2)))
    nch = len(r["regime"]["changes"]); pres = all(r["present"])
    return e <= 0.05 and de <= 0.01 and nch == 0 and pres, {"max_F_err": e, "rms_dF_err": de, "changes": nch, "all_present": pres}


@crit("C30_abrupt")
def _():
    st, _ = pair_stream(abrupt_g); r = DL.run(st); m = np.array(r["t_mid_rel_s"]); E = np.array(r["energy_vs_first_snapshot"])
    ch = r["regime"]["changes"]
    ok = len(ch) == 1 and abs(ch[0]["t_rel"] - 100) <= 5
    ok &= len(r["disappear"]) == 1 and abs(r["disappear"][0]["t_rel"] - 100) <= 5 and not r["appear"]
    ratio = float(E[m > 105].mean() / E[m < 95].mean())
    return ok and ratio > 10, {"changes": ch, "disappear": r["disappear"], "appear": r["appear"], "energy_ratio": ratio}


def scaling_events(seed, regime):
    rng = np.random.default_rng(seed)
    p = np.cumsum(rng.exponential(1 / 20, 20 * 300 + 500)); p = p[p < (150 if regime else 300)]
    if regime:
        q = 150 + np.arange(0, 150, 0.037) + rng.normal(0, 0.001, len(np.arange(0, 150, 0.037)))
        p = np.sort(np.r_[p, q[q < 300]])
    return C.EventSet("s", "k", C.to_ticks(p, 1e-9))


@crit("C31_scaling_stable")
def _():
    r = C.count_scaling(scaling_events(31, False), 30.0, 10.0); b = np.array(r["beta"])
    ok = bool(np.all(np.abs(b - 1) <= 0.15)) and r["beta_std"] <= 0.10 and not r["regime"]["changes"]
    return ok, {"beta_min": float(b.min()), "beta_max": float(b.max()), "beta_std": r["beta_std"], "changes": r["regime"]["changes"]}


@crit("C32_scaling_regime")
def _():
    r = C.count_scaling(scaling_events(32, True), 30.0, 10.0); ch = r["regime"]["changes"]
    ok = len(ch) == 1 and abs(ch[0]["t_rel"] - 150) <= 30
    return ok, {"changes": ch, "beta": [round(x, 3) for x in r["beta"]]}


@crit("C33_dynamic_shift")
def _():
    a, _ = pair_stream(abrupt_g); b, _ = pair_stream(abrupt_g, shift=1000.0)
    ra, rb = DL.run(a), DL.run(b)
    ok = ra["validity_windows_rel_s"] == rb["validity_windows_rel_s"]
    dF = float(np.max(np.abs(np.array(ra["F"]) - np.array(rb["F"]))))
    ok &= dF <= 1e-9 and [c["t_rel"] for c in ra["regime"]["changes"]] == [c["t_rel"] for c in rb["regime"]["changes"]]
    ok &= ra["present"] == rb["present"]
    return ok, {"max_F_diff": dF}


# ------------------------------------------------------------ weights & multiscale (C34-C36)
@crit("C34_weights")
def _():
    rng = np.random.default_rng(34); spec = C.ChannelSpec("v", C.parse("m"), lo=-2.0, hi=2.0)
    x = rng.uniform(-1.9, 1.9, 1000); bad = rng.choice(1000, 7, replace=False); x[bad] = rng.choice([-1, 1], 7) * rng.uniform(2.5, 5, 7)
    s = C.screen(x, spec); a = set(np.nonzero(s["outside"])[0].tolist()) == set(bad.tolist())
    w = C.physical_weights(x, spec); inb = ~s["outside"]
    b = bool(np.all((w[inb] >= 0) & (w[inb] <= 1))) and float(np.max(np.abs(w - (x + 2) / 4))) <= 1e-15
    o = C.observed_weights(x); c = bool(np.all(np.diff(o["span"]) >= 0)) and bool(np.nanmin(o["w"]) >= 0 and np.nanmax(o["w"]) <= 1)
    st = C.Stream("z", "k", np.arange(50.0), (C.ChannelSpec("a", lo=0, hi=10), C.ChannelSpec("b", lo=-1, hi=1)),
                  {"a": rng.uniform(0, 10, 50), "b": rng.uniform(-1, 1, 50)})
    sw = C.stream_weights(st, {"a": "physical", "b": "observed"})
    u, v = np.arange(49), np.arange(1, 50)
    rw = C.relation_node_weights(u, v, sw["__tuple_mean__"])
    bf = np.array([0.5 * (np.nanmean([sw["a"]["w"][i], sw["b"]["w"][i]]) + np.nanmean([sw["a"]["w"][j], sw["b"]["w"][j]])) for i, j in zip(u, v)])
    d = bool(np.nanmax(np.abs(rw - bf)) <= 1e-12)
    return a and b and c and d, {"flags_exact": a, "physical_ok": b, "observed_ok": c, "relation_weights_ok": d}


@crit("C35_haar")
def _():
    rng = np.random.default_rng(35)
    aw = C.haar_exponent(rng.normal(size=30000)); ar = C.haar_exponent(np.cumsum(rng.normal(size=30000)))
    return abs(aw + 1) <= 0.1 and abs(ar - 1) <= 0.15, {"alpha_white": aw, "alpha_walk": ar}


def couple_case(g, walk):
    st, _ = pair_stream(g, seed=36, walk_after=150.0 if walk else None, T=300.0)
    F = C.DynamicLinearRelation("x", "y", 0.1, 30.0, 10.0).run(st)
    A = C.variance_scale_series(st, "x", 30.0, 10.0)
    return C.couple(A, F)


step_g = lambda t: np.where(t < 150, 1.0, 2.0)


@crit("C36_agree")
def _():
    c = couple_case(step_g, True); return c["classification"] == "aligned", c


@crit("C36_disagree_relation_only")
def _():
    c = couple_case(step_g, False); return c["classification"] == "not_aligned", c


@crit("C36_disagree_scale_only")
def _():
    c = couple_case(lambda t: np.ones_like(t), True); return c["classification"] == "not_aligned", c


# variance-scale network on the 9-axis example (exploratory)
try:
    from network_engine.stream import Stream as _S
    comps = []
    for ch in ("w",):
        for j in range(3):
            s1 = C.Stream(f"c{j}", "clock0", st2.t, (C.ChannelSpec("v"),), {"v": np.asarray(st2.data[ch])[:, j]})
            comps.append(C.variance_scale_series(s1, "v", 4.0, 1.0) | {"channel": f"{ch}{j}"})
    vsn = C.variance_scale_network(comps)
    EXPLORATORY["nine_axis_variance_scale_network"] = {"nodes": len(vsn["nodes"]), "edges": len(vsn["edges"]),
                                                       "alpha_mean_per_component": [float(np.nanmean(c["alpha"])) for c in comps]}
except Exception as e:
    EXPLORATORY["vsn_error"] = f"{type(e).__name__}: {e}"

n_pass = sum(1 for v in RES.values() if v["pass"] is True); n_fail = sum(1 for v in RES.values() if v["pass"] is False)
summary = {"lock_hashes_match": lock_ok, "passed": n_pass, "failed": n_fail,
           "failed_list": [k for k, v in RES.items() if v["pass"] is False]}
print(json.dumps(summary))
os.makedirs(OUT, exist_ok=True)
json.dump({"summary": summary, "results": RES, "exploratory": EXPLORATORY}, open(os.path.join(OUT, "preregistered_results.json"), "w", encoding="utf-8"),
          indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
