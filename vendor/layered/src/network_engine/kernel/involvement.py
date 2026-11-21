"""Involvement index: for every item the run produced, what it takes part in, when, and how much.
Read-only over a finished run; it never changes any number the run reported.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import math
import numpy as np

FORMAT = "involvement/1"
MAX_POINTS = 6000          # per-sample series longer than this are thinned for display (flagged)

LINK_LABELS = {
    "time_adjacency": "next-in-time link",
    "derived": "computed-from link",
    "equal_time": "same-moment comparison",
    "selected_index": "follows-the-guide link",
    "causal": "before/after link",
}
EVENT_LABELS = {"samples": "every reading", "saturation": "pinned at a limit", "crossings": "crosses a level",
                "changes": "jumps", "marks": "marked moments"}


def _f(x, sig=6):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return float(f"{x:.{sig}g}")


def _fl(a, sig=6):
    return [_f(v, sig) for v in np.asarray(a, dtype=float).ravel().tolist()]


def _thin(n):
    if n <= MAX_POINTS:
        return np.arange(n), False
    return np.unique(np.linspace(0, n - 1, MAX_POINTS).astype(int)), True


def _raw_of(S, core):
    rn, rows = S.stream_rows.get(core, (core, None))
    return rn, rows


def _block_channels(S, b, si_list, j=None):
    """Channels a relation piece reads, per raw stream (from the run's declarations)."""
    rels = S.spec.get("relations", []) or []
    out = {}
    rd = rels[j] if j is not None and j < len(rels) else None
    rs, _ = _raw_of(S, b.src_stream)
    rd_, _ = _raw_of(S, b.dst_stream)

    def add(r, cs):
        out.setdefault(r, set()).update(cs)
    if rd is not None:
        t = rd.get("type")
        if t == "time_adjacency":
            add(rs, rd.get("channels", []))
        elif t == "derived":
            add(rs, list((rd.get("binding") or {}).values()))
            add(rd_, [c.name for c in S.rg.streams[b.dst_stream].channels])
        elif t == "equal_time":
            add(rs, [p[0] for p in rd.get("pairs", [])]); add(rd_, [p[1] for p in rd.get("pairs", [])])
        elif t == "selected_index":
            k = rd.get("index", 0)
            if k < len(si_list):
                add(si_list[k]["stream"], [si_list[k]["channel"]])
    if not out:
        add(rs, [c.name for c in S.rg.streams[b.src_stream].channels])
        add(rd_, [c.name for c in S.rg.streams[b.dst_stream].channels])
    return {k: sorted(v) for k, v in out.items()}


def build(result, label: str | None = None) -> dict:
    S, summ = result.state, result.summary
    L = summ["levels"]
    L0 = L["level0_tuples"]
    el = {}

    def E(eid, typ, name, **kw):
        d = el.setdefault(eid, {"id": eid, "type": typ, "name": name, "facts": {}, "links": {}, "series": {},
                                "changes": [], "spans": []})
        for k, v in kw.items():
            d[k] = v
        return d

    def link(a, b, why):
        if a in el and b in el and a != b:
            el[a]["links"].setdefault(b, why)
            el[b]["links"].setdefault(a, why)

    # ---------------------------------------------------------------- streams and channels
    raws = S.all_raw
    base = {rn: float(r.t[0]) if r.n else 0.0 for rn, r in raws.items()}
    for rn, info in L0["streams"].items():
        sid = f"stream:{rn}"
        e = E(sid, "stream", rn)
        e["facts"] = {"readings": info.get("n"), "kind": {"clock": "measured", "derived": "computed", "carrier": "re-indexed"}
                      .get(info.get("kind"), info.get("kind")), "position unit": info.get("axis_unit"),
                      "average trust weight": _f(info.get("tuple_weight_mean"))}
        r = raws.get(rn)
        av = L0.get("availability", {}).get(rn, {})
        for c, ci in info.get("channels", {}).items():
            cid = f"channel:{rn}/{c}"
            ce = E(cid, "channel", f"{rn} · " + ("original clock time" if c == "__t__" else c))
            a = av.get(c, {})
            lo, hi = ci.get("lo"), ci.get("hi")
            ce["facts"] = {"unit": ci.get("unit"), "declared range": None if lo is None else [lo, hi],
                           "trust basis": {"physical": "declared range", "observed": "observed spread"}.get(
                               info.get("weight_basis", {}).get(c), info.get("weight_basis", {}).get(c)),
                           "share of time present": _f(a.get("fraction_active", 1.0)),
                           "readings present": a.get("n_present"), "readings": a.get("n")}
            u = getattr(r, "axis_unit", None) or info.get("axis_unit")
            ce["spans"] = [{"from": _f(s["t_start"]), "to": _f(s["t_end"]), "unit": u} for s in a.get("activity_spans", [])]
            w = S.weights.get(rn, {}).get("w", {}).get(c)
            if r is not None and w is not None:
                w = np.asarray(w, dtype=float)
                w = w.reshape(len(w), -1).mean(axis=1) if w.ndim > 1 else w
                pres = np.asarray(r.present.get(c, np.ones(r.n, bool)), bool) if hasattr(r, "present") else np.ones(len(w), bool)
                vals = np.where(pres, w, np.nan)
                idx, thinned = _thin(len(w))
                ce["series"]["weight"] = {"t": _fl(np.asarray(r.t)[idx], 10), "v": _fl(vals[idx], 4), "thinned": thinned}
            link(sid, cid, "channel of")
        if r is not None and "__tuple_mean__" in S.weights.get(rn, {}).get("w", {}):
            tw = np.asarray(S.weights[rn]["w"]["__tuple_mean__"], float)
            idx, thinned = _thin(len(tw))
            e["series"]["weight"] = {"t": _fl(np.asarray(r.t)[idx], 10), "v": _fl(tw[idx], 4), "thinned": thinned}
    for ev in L["dynamics"].get("activity_events", []):
        cid = f"channel:{ev['stream']}/{ev['channel']}"
        if cid in el:
            el[cid]["changes"].append({"t": _f(ev["t"]), "what": "starts" if ev["event"] == "appear" else "stops"})

    # ---------------------------------------------------------------- guide (selected index) stretches
    si_list = L.get("selected_indices", [])
    for k, si in enumerate(si_list):
        for sp in si.get("spans", []):
            pid = f"stretch:{k}/{sp['id']}"
            pe = E(pid, "stretch", f"guide {si['channel']} stretch {sp['id']} ({sp['kind']})")
            pe["facts"] = {"direction": sp["kind"], "usable": sp.get("valid"), "revisits ground": sp.get("revisit"),
                           "guide range": _fl(sp.get("s_range", []))}
            gr = raws.get(si["stream"])
            pe["spans"] = [{"from": _f(sp["t_range"][0]), "to": _f(sp["t_range"][1]), "unit": getattr(gr, "axis_unit", None)}]
            if sp.get("s_range"):
                pe["spans"].append({"from": _f(min(sp["s_range"])), "to": _f(max(sp["s_range"])),
                                    "unit": L0["streams"].get(si["stream"], {}).get("channels", {}).get(si["channel"], {}).get("unit"),
                                    "on": "guide"})
            link(pid, f"channel:{si['stream']}/{si['channel']}", "stretch of guide")

    # ---------------------------------------------------------------- relation pieces
    rels = S.spec.get("relations", []) or []
    blocks_meta = L["level1_relations"].get("blocks", [])
    rgrep = L["level1_relations"].get("relation_graph", {}).get("relations", {})
    rkeys = list(rgrep)
    snaps = {g["block"]: g for g in L["dynamics"].get("graph_snapshots", [])}
    rspan = {g["block"]: g for g in L["dynamics"].get("relation_span_events", [])}
    block_chans = {}
    if S.rg is not None:
        for bi, b in enumerate(S.rg.blocks):
            rid = f"link:{bi}"
            rep = rgrep.get(rkeys[bi], {}) if bi < len(rkeys) else {}
            re_ = E(rid, "relation", f"{LINK_LABELS.get(b.kind, b.kind)} · {b.src_stream}"
                    + ("" if b.dst_stream == b.src_stream else f" → {b.dst_stream}"))
            re_["facts"] = {"what it checks": LINK_LABELS.get(b.kind, b.kind), "from": b.src_stream, "to": b.dst_stream,
                            "links": rep.get("edges"), "links with any mismatch": rep.get("edges_nonzero"),
                            "total mismatch": _f(rep.get("energy")), "largest single mismatch": _f(rep.get("radius")),
                            "declared as rule #": blocks_meta[bi].get("spec_relation") if bi < len(blocks_meta) else None}
            rn_src, _ = _raw_of(S, b.src_stream)
            g = snaps.get(bi)
            if g and "energy" in g:
                b0 = base.get(rn_src, 0.0)
                re_["series"]["mismatch_per_window"] = {"t": _fl(np.asarray(g["t_mid_rel"]) + b0, 10),
                                                        "v": _fl(g["energy"]), "count": g["n_edges"],
                                                        "width": g.get("width"), "step": g.get("step")}
                for tm in g.get("appear_t_mid", []):
                    re_["changes"].append({"t": _f(tm + b0), "what": "links appear"})
                for tm in g.get("disappear_t_mid", []):
                    re_["changes"].append({"t": _f(tm + b0), "what": "links vanish"})
                for ch in (g.get("energy_regime_exploratory") or {}).get("changes", []):
                    re_["changes"].append({"t": _f(ch["t_rel"] + b0), "what": "mismatch level shifts (exploratory)",
                                           "size": _f(ch.get("size"))})
            elif g and "skipped" in g:
                re_["facts"]["per-window view"] = "not available (different position axis)"
            if bi in rspan:
                re_["spans"] = [{"from": _f(rspan[bi]["appear_t"]), "to": _f(rspan[bi]["disappear_t"]),
                                 "unit": getattr(raws.get(rn_src), "axis_unit", None)}]
            bc = _block_channels(S, b, si_list, blocks_meta[bi].get("spec_relation") if bi < len(blocks_meta) else None)
            block_chans[bi] = bc
            for rn, cs in bc.items():
                link(rid, f"stream:{rn}", "relation on stream")
                for c in cs:
                    link(rid, f"channel:{rn}/{c}", "relation reads channel")
        for bi in range(len(S.rg.blocks)):
            for bj in range(bi + 1, len(S.rg.blocks)):
                if bi < len(blocks_meta) and bj < len(blocks_meta) and \
                        blocks_meta[bi].get("spec_relation") == blocks_meta[bj].get("spec_relation"):
                    link(f"link:{bi}", f"link:{bj}", "same rule, another stretch")

    # changing-proportion relations (not graph pieces)
    for k, d in enumerate(L["dynamics"].get("dynamic_linear", [])):
        res = d.get("result") or {}
        did = f"proportion:{k}"
        rd = rels[d["spec_relation"]] if d.get("spec_relation") is not None and d["spec_relation"] < len(rels) else {}
        de = E(did, "proportion", f"changing proportion · {d.get('stream')} {rd.get('dst', '?')} vs {rd.get('src', '?')}")
        de["facts"] = {"stream": d.get("stream"), "declared as rule #": d.get("spec_relation"),
                       "window width": d.get("width"), "window step": d.get("step")}
        t0 = float(d.get("t0", 0.0))
        if res.get("F") is not None:
            de["series"]["proportion"] = {"t": _fl(np.asarray(res["t_mid_rel_s"]) + t0, 10), "v": _fl(res["F"])}
        for ch in (res.get("regime") or {}).get("changes", []):
            de["changes"].append({"t": _f(ch["t_rel"] + t0), "what": "proportion shifts", "size": _f(ch.get("size"))})
        for c in (rd.get("src"), rd.get("dst")):
            if c:
                link(did, f"channel:{d.get('stream')}/{c}", "proportion reads channel")

    # ---------------------------------------------------------------- event sets and timing links
    evs = L["level1_relations"].get("events", [])
    for i, rec in enumerate(evs):
        eid = f"events:{rec['id']}"
        ee = E(eid, "events", f"events '{rec['id']}' · {EVENT_LABELS.get(rec.get('kind'), rec.get('kind'))}")
        ee["facts"] = {"kind": EVENT_LABELS.get(rec.get("kind"), rec.get("kind")), "stream": rec.get("stream"),
                       "count": rec.get("n_events")}
        if i < len(S.events):
            es = S.events[i][1]
            ts = np.asarray(es.ticks, float) * float(es.tick_s)
            idx, thinned = _thin(len(ts))
            ee["series"]["times"] = {"t": _fl(ts[idx], 10), "thinned": thinned}
        isi = L["level1_relations"].get("event_graph", {}).get("isi") or []
        if i < len(isi) and isi[i]:
            ee["facts"].update({"typical gap": _f(isi[i].get("median_s")), "rate per second": _f(isi[i].get("rate_hz")),
                                "gap regularity (spread/mean)": _f(isi[i].get("cv"))})
        chs = rec.get("channels") or ([rec["channel"]] if rec.get("channel") else [])
        if isinstance(chs, str):
            chs = [chs]
        for c in chs:
            link(eid, f"channel:{rec.get('stream')}/{c}", "events read channel")
        link(eid, f"stream:{rec.get('stream')}", "events on stream")
    for j, iv in enumerate(L["level1_relations"].get("intervals", [])):
        a, b = iv.get("a"), iv.get("b")
        na = evs[a]["id"] if isinstance(a, int) and a < len(evs) else a
        nb = evs[b]["id"] if isinstance(b, int) and b < len(evs) else b
        iid = f"timing:{j}"
        ie = E(iid, "timing", f"timing links '{na}' → '{nb}'")
        ie["facts"] = {"from events": na, "to events": nb, "reach": iv.get("window"),
                       "direction": {"causal": "earlier → later", "symmetric": "either way"}.get(iv.get("mode"), iv.get("mode")),
                       "pairs found": iv.get("n_pairs"), "reach was declared": iv.get("declared")}
        link(iid, f"events:{na}", "timing from"); link(iid, f"events:{nb}", "timing to")
    for k, ec in enumerate(L.get("self_similarity", {}).get("event_count_scaling", [])):
        es_id = f"events:{ec['event_set'].get('id')}"
        if es_id in el:
            for ch in ((ec.get("result") or {}).get("regime") or {}).get("changes", []):
                el[es_id]["changes"].append({"t": _f(ch["t_rel"]), "what": "clustering pattern shifts", "size": _f(ch.get("size"))})

    # ---------------------------------------------------------------- variability by scale
    vser = L.get("variance", {}).get("series", [])
    vnet = {n["core_stream"]: n["network"] for n in L.get("variance", {}).get("networks", [])}
    for vs in vser:
        s = vs["series"]
        core = vs["core_stream"]; rn, _ = _raw_of(S, core)
        lab = s.get("channel", vs["channel"])
        b0 = base.get(rn, 0.0)
        cid = f"channel:{vs['stream']}/{vs['channel']}"
        H = np.array([[np.nan if v is None else v for v in row] for row in s.get("haar_variance", [])], float)
        scales = s.get("scales_samples", [])
        tm = _fl(np.asarray(s.get("t_mid_rel_s", [])) + b0, 10)
        if cid in el:
            el[cid]["series"].setdefault("variability", []).append(
                {"part": lab, "t": tm, "scales": scales, "v": [_fl(row) for row in H.tolist()]})
            for ch in (s.get("regime") or {}).get("changes", []):
                el[cid]["changes"].append({"t": _f(ch["t_rel"] + b0), "what": f"variability pattern shifts ({lab})",
                                           "size": _f(ch.get("size"))})
        for j, sc in enumerate(scales):
            vid = f"var:{core}/{lab}@{sc}"
            ve = E(vid, "variability", f"{lab} at {sc}-reading scale ({core})")
            ve["facts"] = {"channel part": lab, "scale (readings)": sc, "stream": core}
            ve["series"]["variability"] = {"t": tm, "v": _fl(H[:, j]) if H.size else []}
            link(vid, cid, "variability of channel")
    for core, net in vnet.items():
        for ed in net.get("edges", []):
            a = f"var:{core}/{ed['a'][0]}@{ed['a'][1]}"; b = f"var:{core}/{ed['b'][0]}@{ed['b'][1]}"
            if a in el and b in el:
                why = "next scale" if ed.get("kind") == "scale" else "same scale, other channel"
                link(a, b, why)
                el[a].setdefault("edge_strength", {})[b] = _f(ed.get("slope_mean"))
                el[b].setdefault("edge_strength", {})[a] = _f(ed.get("slope_mean"))

    # ---------------------------------------------------------------- higher levels
    lk = L.get("levelk_relation_nodes", {})
    for which, nm in (("relation_graph", "relation"), ("event_graph", "event")):
        it = (lk.get(which) or {}).get("iterate") or {}
        prev = None
        for k, st in enumerate(it.get("levels", [])):
            lid = f"level:{nm}/{k}"
            le = E(lid, "level", f"{nm} network · level {k}"
                   + (" (points)" if k == 0 else " (links)" if k == 1 else f" (links between links ×{k - 1})"))
            le["facts"] = {"items": st.get("n_nodes"), "connections": st.get("n_edges"),
                           "average neighbours": _f(st.get("degree_mean")), "most neighbours": _f(st.get("degree_max")),
                           "fewest neighbours": _f(st.get("degree_min"))}
            rp = it.get("repeat", [])
            if 0 < k <= len(rp):
                le["facts"]["looks like the level below"] = rp[k - 1].get("repeat")
            if prev:
                link(prev, lid, "next level")
            prev = lid
        if it.get("capped"):
            if prev:
                el[prev]["facts"]["next level too large to build"] = it.get("next_level_edges_would_be")

    # ---------------------------------------------------------------- windows
    wins = []
    for bi, g in snaps.items():
        if "t_mid_rel" in g:
            rn_src, _ = _raw_of(S, S.rg.blocks[bi].src_stream)
            b0 = base.get(rn_src, 0.0)
            for tm in g["t_mid_rel"]:
                wins.append((round(tm + b0, 9), g["width"]))
    for vs in vser:
        rn, _ = _raw_of(S, vs["core_stream"])
        for tm in vs["series"].get("t_mid_rel_s", []):
            wins.append((round(tm + base.get(rn, 0.0), 9), vs["width"]))
    seen, windows = set(), []
    for tm, wd in sorted(wins):
        if tm not in seen:
            seen.add(tm); windows.append({"mid": _f(tm, 10), "from": _f(tm - wd / 2, 10), "to": _f(tm + wd / 2, 10)})

    # ---------------------------------------------------------------- points (joints) and their links
    joints, links = None, None
    if S.rg is not None and getattr(S, "rel_nodes", None) is not None:
        G = S.rel_nodes
        names, cores, rows_, tt, tw = [], [], [], [], []
        for k, (nm, st) in enumerate(S.rg.streams.items()):
            rn, rows = _raw_of(S, nm)
            names.append(nm)
            cores.append(np.full(st.n, k)); rows_.append(np.asarray(rows if rows is not None else np.arange(st.n)))
            tt.append(np.asarray(st.t, float) * st.time_unit.scale)
            w = S.weights.get(rn, {}).get("w", {}).get("__tuple_mean__")
            tw.append(np.asarray(w, float)[rows_[-1]] if w is not None else np.full(st.n, np.nan))
        joints = {"streams": names, "raw": [_raw_of(S, n)[0] for n in names],
                  "unit": [getattr(raws.get(_raw_of(S, n)[0]), "axis_unit", None) for n in names],
                  "stream": np.concatenate(cores).astype(int).tolist(), "row": np.concatenate(rows_).astype(int).tolist(),
                  "t": _fl(np.concatenate(tt), 10), "weight": _fl(np.concatenate(tw), 4)}
        rw = S.arrays.get("L1_relation_weight")
        links = {"u": np.asarray(G.u).astype(int).tolist(), "v": np.asarray(G.v).astype(int).tolist(),
                 "piece": np.asarray(G.data["block"]).astype(int).tolist(),
                 "mismatch": _fl(G.data["discrepancy"], 4),
                 "weight": _fl(rw, 4) if rw is not None else None}

    # ---------------------------------------------------------------- collect changes as elements
    k = 0
    for e in list(el.values()):
        for ch in e["changes"]:
            if ch["what"] in ("starts", "stops"):
                continue
            xid = f"change:{k}"; k += 1
            xe = E(xid, "change", f"{ch['what']} @ {ch['t']}")
            xe["facts"] = {"what": ch["what"], "at": ch["t"], "size": ch.get("size"), "seen on": e["name"]}
            xe["spans"] = [{"from": ch["t"], "to": ch["t"]}]
            link(xid, e["id"], "change seen on")
            ch["id"] = xid
    pi = L.get("primary_index", {})
    return {"format": FORMAT, "label": label, "position": {"axis": pi.get("axis"), "unit": pi.get("axis_unit"),
                                                           "kind": pi.get("kind")},
            "run": {"settings fingerprint": summ.get("mode_hash"), "preset": summ.get("preset"),
                    "data fingerprint": summ.get("data_hash"), "excluded": summ.get("excluded")},
            "windows": windows, "elements": list(el.values()), "joints": joints, "joint_links": links}



def build_spy_trace_involvement_index(report: object) -> dict[str, object]:
    """
    Build a read-only involvement/1 index over a finished SpyNetworkTraceReport,
    recording every L0->L3 boundary node, selected window/tuple path, sparse
    attention weight, and counterfactual leave-one-group-out forecast delta.
    """
    from network_engine.spy_trace_cli_and_vv import SpyNetworkTraceReport
    if not isinstance(report, SpyNetworkTraceReport):
        raise TypeError("Expected SpyNetworkTraceReport")
    tr = report.forecast_bundle.featured_call_wing_trace
    snap = report.snapshots[tr.session_idx]
    xr = snap.l2_expiry_relations[tr.cross_expiry_node_id]
    t_nb = snap.l1_neighborhoods[tr.target_neighborhood_id]
    d_nb = snap.l1_neighborhoods[tr.donor_neighborhood_id]
    elements: dict[str, object] = {
        snap.l3_boundary.parent_id: {
            "id": snap.l3_boundary.parent_id, "type": "L3_SPY_Regime",
            "exposed_bps": _f(snap.l3_boundary.exposed_value),
            "regime": snap.vix_regime, "vix_close": _f(snap.vix_close),
            "unique_support_count": snap.l3_boundary.unique_support_count,
        },
        xr.node_id: {
            "id": xr.node_id, "type": "L2_Cross_Expiry_Relation",
            "region_id": xr.region_id, "signed_bend_diff_bps": _f(xr.signed_bend_diff_bps),
            "abs_disagreement_bps": _f(xr.abs_bend_disagreement_bps),
            "children": list(xr.boundary.child_ids),
        },
        t_nb.node_id: {
            "id": t_nb.node_id, "type": "L1_Strike_Neighborhood",
            "curvature_bps": _f(t_nb.curvature_bps), "barycentric_w": _f(t_nb.barycentric_w),
            "contraction_weights": [_f(w) for w in t_nb.contraction_weights],
            "children": list(t_nb.boundary.child_ids),
        },
        d_nb.node_id: {
            "id": d_nb.node_id, "type": "L1_Strike_Neighborhood",
            "curvature_bps": _f(d_nb.curvature_bps), "barycentric_w": _f(d_nb.barycentric_w),
            "contraction_weights": [_f(w) for w in d_nb.contraction_weights],
            "children": list(d_nb.boundary.child_ids),
        },
    }
    return {
        "format": FORMAT,
        "headline_statement": tr.headline_statement,
        "featured_region_id": tr.region_id,
        "highest_ranked_group": tr.highest_ranked_group,
        "highest_ranked_attention_weight": _f(tr.highest_ranked_attention_weight),
        "counterfactual_forecast_delta_bps": _f(tr.counterfactual_forecast_delta_bps),
        "group_ablation_ledger": list(tr.group_ablation_ledger),
        "elements": elements,
    }
