"""Kernel pipeline: data + spec + mode -> network result.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..channel import ChannelSpec
from ..errors import SchemaError
from ..manifold import Manifold, EUCLIDEAN, UNIT_QUATERNION
from ..stream import Stream, ClockRelation
from ..units import parse, Unit, SECOND
from ..index import SelectedIndex
from ..relations import RelationGraph
from .slice_op import run_slices
from ..intervals import (EventSet, EventGraph, interval_matrix, sample_events, crossing_events,
                         change_events, saturation_events, to_ticks)
from .. import linegraph as LG
from ..dynamics import DynamicLinearRelation, regime_changes, windows as dyn_windows, count_scaling
from ..weights import screen, physical_weights, observed_weights, stream_weights, relation_node_weights
from ..multiscale import (haar_variance, variance_scale_series, variance_scale_network, couple)
from .mode import Mode, ModeError, canonical
from .operators import (Operator, compose, check_symmetric, check_psd_random, check_linear,
                        check_energy_identity)

KERNEL_VERSION = "0.1"
MAPS: dict = {}


def register_map(name: str, dmap) -> None:
    """Derived maps are code (core.maps.DerivedMap); specs refer to them by registered name."""
    MAPS[name] = dmap


# ====================================================================== data types
@dataclass
class Raw:
    """A stream before core validation: values may be NaN (absent); presence is explicit."""
    name: str
    clock: str
    t: np.ndarray
    specs: dict                     # channel -> ChannelSpec (insertion order kept)
    data: dict                      # channel -> float/complex array (NaN where absent)
    present: dict                   # channel -> bool array
    axis: str = "t"                 # 't' (clock time) or 'stream.channel' (selected index)
    axis_unit: str = "s"
    kind: str = "clock"             # clock | carrier | derived
    source: str = ""                # raw stream this was cut from (carrier)
    rows: np.ndarray = None         # rows of `source`
    span_id: int = -1

    @property
    def n(self):
        return len(self.t)

    @property
    def channels(self):
        return list(self.specs)

    def full(self, chans) -> bool:
        return all(bool(self.present[c].all()) for c in chans)


class State:
    def __init__(self, spec, mode, data):
        self.spec, self.mode, self.data_in = spec, mode, data
        self.raw: dict = {}               # clock-time raw streams (after A)
        self.derived: dict = {}           # derived core streams
        self.var: list = []               # V output (empty when the variance level is off)
        self.analysis: list = []          # names of raws the operators run on (P output)
        self.carriers: dict = {}          # index stream -> [carrier names]
        self.availability: dict = {}
        self.oob: dict = {}
        self.sis: list = []
        self._core: dict = {}
        self.stream_rows: dict = {}       # core stream name -> (raw name, rows)
        self.weights: dict = {}
        self.events: list = []            # [(record, EventSet)]
        self.eg = None
        self.rg = None
        self.excluded: list = []
        self.checks: dict = {}
        self.ops: list = []
        self.skipped: list = []
        self.levels: dict = {}
        self.arrays: dict = {}
        self.rng = np.random.default_rng(0)

    def log_op(self, op):
        self.ops.append(op.symbol)

    def get_raw(self, name):
        return self.raw[name] if name in self.raw else self.raw_carriers[name]

    # ------------------------------------------------------------- core stream materialization
    def core_streams(self, rname: str, chans) -> list:
        """Core Streams for channels `chans` of raw `rname`: one stream if all are fully present,
        otherwise one sub-stream per maximal run of joint presence (absence is never imputed)."""
        r = self.all_raw[rname]
        chans = list(chans)
        key = (rname, tuple(chans))
        if key in self._core:
            return self._core[key]
        if r.full(chans):
            fullset = [c for c in r.channels if r.present[c].all()]
            k2 = (rname, "__full__")
            if k2 not in self._core:
                st = Stream(rname, r.clock, r.t, tuple(r.specs[c] for c in fullset), {c: r.data[c] for c in fullset},
                            meta={"axis": r.axis, "axis_unit": r.axis_unit})
                self._core[k2] = [(st, np.arange(r.n))]
                self.stream_rows[rname] = (rname, np.arange(r.n))
            out = self._core[k2]
        else:
            m = np.ones(r.n, bool)
            for c in chans:
                m &= r.present[c]
            out = []
            for j, (a, b) in enumerate(runs(m)):
                nm = f"{rname}[{'+'.join(chans)}]#{j}"
                rows = np.arange(a, b + 1)
                st = Stream(nm, r.clock, r.t[rows], tuple(r.specs[c] for c in chans),
                            {c: r.data[c][rows] for c in chans}, meta={"axis": r.axis, "activity_span": j})
                self.stream_rows[nm] = (rname, rows)
                out.append((st, rows))
        self._core[key] = out
        return out

    @property
    def all_raw(self):
        d = dict(self.raw)
        d.update(getattr(self, "raw_carriers", {}))
        return d


def runs(mask: np.ndarray) -> list:
    """Maximal runs of True as inclusive (i0, i1)."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


# ====================================================================== spec parsing
def _chspec(d) -> ChannelSpec:
    if isinstance(d, ChannelSpec):
        return d
    d = dict(d)
    u = d.get("unit", "1")
    unit = parse(u) if isinstance(u, str) else Unit.from_json(u)
    m = d.get("manifold", "euclidean")
    if isinstance(m, str):
        man = {"euclidean": EUCLIDEAN, "unit_quaternion": UNIT_QUATERNION}.get(m)
        if man is None:
            raise ModeError(f"channel {d['name']!r}: unknown manifold {m!r}")
    else:
        man = Manifold(m["kind"], m["ambient_dim"], m.get("tol", 1e-6))
    return ChannelSpec(d["name"], unit, d.get("dtype", "float64"), tuple(d.get("shape", [])), d.get("lo"), d.get("hi"),
                       d.get("range_mode", "componentwise"), d.get("range_tol", 1e-9), man, d.get("description", ""))


def spec_from_streams(streams) -> list:
    return [{"name": s.name, "clock": s.clock, "channels": [c.to_json() for c in s.channels]} for s in streams]


def data_from_streams(streams) -> dict:
    return {s.name: {"t": np.asarray(s.t), **{c.name: np.asarray(s.data[c.name]) for c in s.channels}} for s in streams}


def _hash_data(data) -> str:
    h = hashlib.sha256()
    for s in sorted(data):
        for k in sorted(data[s]):
            a = np.ascontiguousarray(np.asarray(data[s][k]))
            h.update(f"{s}/{k}:{a.dtype.str}:{a.shape};".encode())
            h.update(a.tobytes())
    return h.hexdigest()


# ====================================================================== I : ingest / validate
def op_ingest(S: State, mode: Mode):
    spec = S.spec
    allowed = {"streams", "selected_indices", "availability", "derived_streams", "relations", "event_relations",
               "clock_relations", "variance", "mode", "description"}
    bad = set(spec) - allowed
    if bad:
        raise ModeError(f"unknown spec key {sorted(bad)[0]!r}; allowed: {sorted(allowed)}")
    for sd in spec["streams"]:
        name = sd["name"]
        if name not in S.data_in:
            raise ModeError(f"stream {name!r} declared but absent from data")
        dd = S.data_in[name]
        t = np.asarray(dd["t"], dtype=np.float64)
        Stream(name, sd.get("clock", name), t, (), {})           # core time-axis validation (raises on bad t)
        specs, data, pres = {}, {}, {}
        for cd in sd["channels"]:
            cs = _chspec(cd)
            if cs.name not in dd:
                raise ModeError(f"channel {name}.{cs.name} declared but absent from data")
            x = np.asarray(dd[cs.name])
            x = x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)
            if x.shape != (len(t),) + cs.shape:
                raise ModeError(f"{name}.{cs.name}: shape {x.shape} != {(len(t),) + cs.shape}")
            fin = np.isfinite(x.reshape(len(t), -1)).all(axis=1)
            mk = cs.name + "__present"
            if mk in dd:
                pm = np.asarray(dd[mk], bool)
                if pm.shape != (len(t),):
                    raise ModeError(f"{name}.{mk}: mask shape {pm.shape} != ({len(t)},)")
                if np.any(pm & ~fin):
                    raise ModeError(f"{name}.{cs.name}: mask marks present a non-finite sample at index "
                                    f"{int(np.argmax(pm & ~fin))}; absence must be explicit and consistent")
                fin = fin & pm
            p = fin.copy()
            # out-of-bounds handling on present values
            if p.any() and (cs.lo is not None or cs.hi is not None):
                sc = screen(x[p], cs)
                bad_rows = np.flatnonzero(p)[np.asarray(sc["outside"]).reshape(int(p.sum()), -1).any(axis=1)]
                if len(bad_rows):
                    if mode["out_of_bounds"] == "refuse":
                        raise ModeError(f"{name}.{cs.name}: {len(bad_rows)} samples outside declared bounds "
                                        f"[{cs.lo}, {cs.hi}] (first at t={t[bad_rows[0]]!r}); set out_of_bounds='absent' "
                                        "to treat them as absent, or correct the declaration")
                    p[bad_rows] = False
                    S.oob[f"{name}.{cs.name}"] = {"n": int(len(bad_rows)), "t": t[bad_rows].tolist()}
            xx = x.copy()
            xx[~p] = np.nan
            specs[cs.name], data[cs.name], pres[cs.name] = cs, xx, p
        S.raw[name] = Raw(name, sd.get("clock", name), t, specs, data, pres)
    for i, sd in enumerate(spec.get("selected_indices", [])):
        r = S.raw.get(sd["stream"])
        if r is None or sd["channel"] not in r.specs:
            raise ModeError(f"selected_indices[{i}]: {sd.get('stream')}.{sd.get('channel')} not declared")
        if not r.present[sd["channel"]].all():
            raise ModeError(f"selected_indices[{i}]: index channel {r.name}.{sd['channel']} has absent samples; "
                            "a selected index must be present on every sample of its stream")
        st = S.core_streams(r.name, [sd["channel"]])[0][0]
        S.sis.append(SelectedIndex(st, sd["channel"], int(sd.get("direction", 1)), float(sd.get("flat_tol", 0.0))))
    S.levels["level0_tuples"] = {"streams": {}}


# ====================================================================== A : availability (presence + gating)
def _pred(S: State, r: Raw, p, path="when") -> np.ndarray:
    n = r.n
    if not isinstance(p, dict) or len(p) == 0:
        raise ModeError(f"{path}: predicate must be a non-empty object")
    if "and" in p or "or" in p:
        k = "and" if "and" in p else "or"
        parts = [_pred(S, r, q, f"{path}.{k}[{i}]") for i, q in enumerate(p[k])]
        return np.logical_and.reduce(parts) if k == "and" else np.logical_or.reduce(parts)
    if "not" in p:
        return ~_pred(S, r, p["not"], path + ".not")
    if p.get("stream", r.name) != r.name:
        raise ModeError(f"{path}: predicate refers to stream {p['stream']!r} but gates {r.name!r}; cross-stream "
                        "predicates are not defined (no common sample set) in this kernel version")
    if "index" in p:
        i = int(p.get("selected_index", 0))
        if i >= len(S.sis) or S.sis[i].stream.name != r.name:
            raise ModeError(f"{path}: selected index {i} is not declared on stream {r.name!r}")
        want = {"increasing": 1, "flat": 0, "decreasing": -1}.get(p["index"])
        if want is None:
            raise ModeError(f"{path}: index must be increasing/flat/decreasing")
        cls = np.asarray(S.sis[i].interval_classes())     # +1 increasing, 0 flat, -1 decreasing (absolute)
        out = np.zeros(n, bool)
        out[1:] = cls == want
        return out
    if "channel" in p:
        c = p["channel"]
        if c not in r.specs:
            raise ModeError(f"{path}: channel {c!r} not in stream {r.name!r}")
        x = r.data[c]
        if x.ndim > 1:
            if "component" not in p:
                raise ModeError(f"{path}: vector channel {c!r} needs 'component'")
            x = x[:, int(p["component"])]
        v, op = p["value"], p.get("op", "==")
        with np.errstate(invalid="ignore"):
            res = {"==": x == v, "!=": x != v, "<": x < v, "<=": x <= v, ">": x > v, ">=": x >= v}.get(op)
        if res is None:
            raise ModeError(f"{path}: op must be one of == != < <= > >=")
        return np.asarray(res, bool) & r.present[c]          # absent value -> predicate false
    if "time_rel_in" in p:
        tr = r.t - r.t[0]
        out = np.zeros(n, bool)
        for a, b in p["time_rel_in"]:
            out |= (tr >= a) & (tr < b)
        return out
    raise ModeError(f"{path}: unknown predicate {sorted(p)}")


def op_availability(S: State, mode: Mode):
    enf = mode["availability_enforcement"]
    decl = {}
    for i, a in enumerate(S.spec.get("availability", [])):
        r = S.raw.get(a["stream"])
        if r is None or a["channel"] not in r.specs:
            raise ModeError(f"availability[{i}]: {a.get('stream')}.{a.get('channel')} not declared")
        for si in S.sis:
            if si.stream.name == r.name and si.channel == a["channel"]:
                raise ModeError(f"availability[{i}]: the selected index channel cannot be gated")
        decl[(r.name, a["channel"])] = _pred(S, r, a["when"], f"availability[{i}].when")
    for (rn, c), cond in decl.items():
        r = S.raw[rn]
        obs = r.present[c]
        outside = obs & ~cond
        rec = {"condition_true": int(cond.sum()), "observed_present": int(obs.sum()),
               "present_outside_condition": int(outside.sum()), "t_present_outside_condition": r.t[outside].tolist(),
               "absent_under_condition": int((cond & ~obs).sum()), "enforcement": enf}
        if enf == "strict" and outside.any():
            raise ModeError(f"availability: {rn}.{c} has {int(outside.sum())} present samples where its declared "
                            f"condition is false (first at t={r.t[outside][0]!r}); strict enforcement refuses")
        if enf == "gate":
            r.present[c] = obs & cond
            r.data[c] = r.data[c].copy()
            r.data[c][~r.present[c]] = np.nan
            rec["gated_out"] = int(outside.sum())
        S.availability.setdefault(rn, {})[c] = rec
    for rn, r in S.raw.items():
        _activity(S, r)


def _activity(S: State, r: Raw):
    out = S.availability.setdefault(r.name, {})
    for c in r.channels:
        sp = [{"i0": a, "i1": b, "t_start": float(r.t[a]), "t_end": float(r.t[b]), "n": b - a + 1}
              for a, b in runs(r.present[c])]
        rec = out.setdefault(c, {})
        rec.update({"activity_spans": sp, "n_present": int(r.present[c].sum()), "n": r.n,
                    "fraction_active": float(r.present[c].mean()) if r.n else 0.0,
                    "fully_present": bool(r.present[c].all())})


# ====================================================================== M : derived streams (clock mode)
def op_derived(S: State, mode: Mode):
    for i, d in enumerate(S.spec.get("derived_streams", [])):
        if d["map"] not in MAPS:
            raise ModeError(f"derived_streams[{i}]: map {d['map']!r} not registered (use register_map or --plugin)")
        r = S.raw.get(d["src"])
        if r is None:
            raise ModeError(f"derived_streams[{i}]: source stream {d['src']!r} not declared")
        need = list(d["binding"].values())
        if not r.full(need):
            raise ModeError(f"derived_streams[{i}]: inputs {need} of {r.name!r} have absent samples; derived maps are "
                            "defined on jointly present inputs only (declare the map per activity span upstream)")
        st = S.core_streams(r.name, need)[0][0]
        out = MAPS[d["map"]].apply_as_stream(st, d["binding"], d["out"])
        S.derived[out.name] = out
        S.raw[out.name] = Raw(out.name, out.clock, np.asarray(out.t), {c.name: c for c in out.channels},
                              {c.name: np.asarray(out.data[c.name]) for c in out.channels},
                              {c.name: np.ones(out.n, bool) for c in out.channels}, kind="derived", source=r.name)
        S._core[(out.name, "__full__")] = [(out, np.arange(out.n))]
        S.stream_rows[out.name] = (out.name, np.arange(out.n))
        _activity(S, S.raw[out.name])


# ====================================================================== P : primary index
def op_primary(S: State, mode: Mode):
    pi = mode["primary_index"]
    S.raw_carriers = {}
    if pi["kind"] == "clock":
        S.analysis = list(S.raw)
        S.levels["primary_index"] = {"kind": "clock", "axis": "t", "axis_unit": "s"}
        return
    k = pi["index"]
    if k >= len(S.sis):
        raise ModeError(f"primary_index.index={k}: only {len(S.sis)} selected indices declared")
    si = S.sis[k]
    r = S.raw[si.stream.name]
    spans = si.segment()
    good = [sp for sp in spans if sp.valid and (sp.i1 - sp.i0 + 1) >= pi["min_span_samples"]]
    if not good:
        raise ModeError(f"primary_index: {r.name}.{si.channel} has no strictly monotone span in direction "
                        f"{si.direction:+d} with >= {pi['min_span_samples']} samples; re-indexing is undefined")
    w = mode["windows"]
    s = np.asarray(r.data[si.channel], dtype=np.float64)
    longest = max(float(si.direction * (s[sp.i1] - s[sp.i0])) for sp in good)
    if w["basis"] == "declared" and w["width"] > longest:
        raise ModeError(f"windows.width={w['width']} exceeds the longest valid index span ({longest:.6g} "
                        f"{r.specs[si.channel].unit.symbol}); no window fits")
    au = r.specs[si.channel].unit.symbol or r.specs[si.channel].unit.dim_str()
    S.carriers[r.name] = []
    for sp in good:
        rows = np.arange(sp.i0, sp.i1 + 1)
        nm = f"{r.name}@span{sp.id}"
        specs = {c: r.specs[c] for c in r.channels if c != si.channel}
        data = {c: r.data[c][rows] for c in specs}
        pres = {c: r.present[c][rows] for c in specs}
        specs["__t__"] = ChannelSpec("__t__", SECOND, description="original clock time (carried, never dropped)")
        data["__t__"] = r.t[rows].copy()
        pres["__t__"] = np.ones(len(rows), bool)
        S.raw_carriers[nm] = Raw(nm, f"axis:{r.name}.{si.channel}", si.direction * s[rows], specs, data, pres,
                                 axis=f"{r.name}.{si.channel}", axis_unit=au, kind="carrier", source=r.name,
                                 rows=rows, span_id=sp.id)
        S.carriers[r.name].append(nm)
        _activity(S, S.raw_carriers[nm])
        if mode["check_properties"]:
            cr = S.raw_carriers[nm]
            ok = bool(np.all(np.diff(cr.t) > 0)) and np.array_equal(cr.data["__t__"], r.t[rows]) and \
                np.array_equal(cr.t, si.direction * s[rows])
            S.checks.setdefault("P.carrier_increasing_time_preserved", []).append({"carrier": nm, "holds": ok})
    S.analysis = list(S.carriers[r.name])
    S.excluded += [{"stream": n, "reason": "not the selected-index stream; no common axis"} for n in S.raw
                   if n != r.name]
    S.levels["primary_index"] = {"kind": "selected_index", "stream": r.name, "channel": si.channel,
                                 "direction": si.direction, "axis_unit": au, "n_spans_total": len(spans),
                                 "carriers": [{"name": S.raw_carriers[c].name, "span_id": S.raw_carriers[c].span_id,
                                               "i0": int(S.raw_carriers[c].rows[0]), "i1": int(S.raw_carriers[c].rows[-1]),
                                               "n": S.raw_carriers[c].n} for c in S.carriers[r.name]],
                                 "carrier_note": "core Stream time slot holds direction*s; operators that report "
                                                 "'per second' report per axis unit here"}


def resolve(S: State, stream: str | None) -> list:
    """Analysis raws a spec item on `stream` applies to (carriers in index mode)."""
    if stream is None:
        return list(S.analysis)
    if stream in S.analysis:
        return [stream]
    if stream in S.carriers:
        return list(S.carriers[stream])
    if stream in S.raw or stream in S.raw_carriers:
        return []
    raise ModeError(f"stream {stream!r} not declared")


def windows_for(S: State, mode: Mode, rname: str):
    w = mode["windows"]
    if w["basis"] == "declared":
        return float(w["width"]), float(w["step"])
    t = S.all_raw[rname].t
    med = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    width = w["samples_per_window"] * med
    return width, w["step_fraction"] * width


# ====================================================================== W : weights
def op_weights(S: State, mode: Mode):
    wb = mode["weights"]
    out = {}
    for rn in S.analysis:
        r = S.all_raw[rn]
        chans = [c for c in r.channels if c != "__t__"]
        basis = {}
        for c in chans:
            b = wb["per_channel"].get(f"{rn}.{c}", wb["per_channel"].get(c, wb["basis"]))
            cs = r.specs[c]
            has = cs.lo is not None and cs.hi is not None
            if b == "auto":
                b = "physical" if has else "observed"
            if b == "physical" and not has:
                raise ModeError(f"weights: physical basis needs declared bounds; {rn}.{c} has none "
                                "(use 'observed' or 'auto', or declare lo/hi)")
            if b == "observed" and cs.dtype.startswith("complex"):
                basis[c] = None
                continue
            basis[c] = b
        W = {}
        if r.full(chans) and all(basis.values()) and chans:
            st = S.core_streams(rn, chans)[0][0]
            core = stream_weights(st, dict(basis))
            for c in chans:
                W[c] = np.asarray(core[c]["w"], float)
            W["__tuple_mean__"] = np.asarray(core["__tuple_mean__"])
        else:
            cols = []
            for c in chans:
                if basis[c] is None:
                    continue
                x, p = r.data[c], r.present[c]
                w = np.full(x.shape, np.nan)
                if p.any():
                    if basis[c] == "physical":
                        w[p] = physical_weights(x[p], r.specs[c])
                    else:
                        w[p] = observed_weights(x[p])["w"]
                W[c] = w
                cols.append(w.reshape(r.n, -1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                W["__tuple_mean__"] = np.nanmean(np.concatenate(cols, axis=1), axis=1) if cols else np.full(r.n, np.nan)
        out[rn] = {"basis": basis, "w": W}
        if mode["check_properties"]:
            ok = True
            for c, b in basis.items():
                if b == "physical":
                    v = W[c][np.isfinite(W[c])]
                    ok &= bool(np.all((v >= 0) & (v <= 1)))
            S.checks.setdefault("W.physical_in_unit_interval", []).append({"stream": rn, "holds": ok})
            for c, b in basis.items():
                if b == "observed":
                    p = r.present[c]
                    ow = observed_weights(r.data[c][p]) if p.any() else None
                    if ow is not None and "span" in ow:
                        sp = np.asarray(ow["span"]).reshape(int(p.sum()), -1)
                        mono = bool(np.all(np.diff(sp, axis=0) >= 0)) if len(sp) > 1 else True
                        S.checks.setdefault("W.observed_span_nondecreasing", []).append(
                            {"stream": rn, "channel": c, "holds": mono})
    S.weights = out


# ====================================================================== E : events
def _concat_events(src, clock, parts, tick):
    parts = [p for p in parts if p is not None]
    if len(parts) == 1:
        return parts[0]
    if not parts:
        return EventSet(src, clock, np.zeros(0, np.int64), tick, {})
    ticks = np.concatenate([p.ticks for p in parts])
    keys = set(parts[0].marks)
    marks = {k: np.concatenate([np.asarray(p.marks[k]) for p in parts]) for k in keys}
    return EventSet(src, clock, ticks, tick, marks, dict(parts[0].mark_scales))


def _components(r: Raw, c):
    cs = r.specs[c]
    if cs.dtype.startswith("complex") or cs.manifold.kind != "euclidean":
        return []
    if not cs.shape:
        return [None]
    return list(range(int(np.prod(cs.shape))))


def op_events(S: State, mode: Mode):
    tick = mode["tick"]
    for di, e in enumerate(mode["events"]):
        eid = e.get("id", f"e{di}")
        for rn in resolve(S, e.get("stream")):
            r = S.all_raw[rn]
            kind = e["kind"]
            jobs = []
            if kind == "samples":
                chans = e.get("channels") or ([e["channel"]] if e.get("channel") else None)
                jobs.append(("samples", chans, None, None))
            elif kind in ("crossings", "thresholds"):
                chs = [e["channel"]] if e.get("channel") else [c for c in r.channels if c != "__t__"]
                for c in chs:
                    comps = [e.get("component")] if e.get("channel") and "component" in e else _components(r, c)
                    lv = [e["level"]] if kind == "crossings" else list(e["levels"])
                    for comp in comps:
                        for L in lv:
                            jobs.append(("crossings", c, comp, L))
            elif kind == "changes":
                chs = [e["channel"]] if e.get("channel") else [c for c in r.channels if c != "__t__"]
                jobs += [("changes", c, None, e["threshold"]) for c in chs]
            elif kind == "saturation":
                chs = [e["channel"]] if e.get("channel") else [c for c in r.channels
                                                               if r.specs[c].lo is not None or r.specs[c].hi is not None]
                jobs += [("saturation", c, None, None) for c in chs]
            for (k, c, comp, L) in jobs:
                rec = {"id": eid, "def": di, "stream": rn, "kind": k, "channel": c, "component": comp}
                if k == "samples":
                    if c is None:
                        chans = [x for x in r.channels]
                        anyp = np.logical_or.reduce([r.present[x] for x in chans]) if chans else np.ones(r.n, bool)
                        if r.full(chans):
                            es = sample_events(S.core_streams(rn, chans)[0][0], None, tick)
                        else:
                            es = EventSet(f"{rn}:samples", r.clock, to_ticks(r.t[anyp], tick), tick,
                                          {x: r.data[x][anyp] for x in chans})
                    else:
                        es = _concat_events(f"{rn}:samples", r.clock,
                                            [sample_events(st, list(c), tick) for st, _ in S.core_streams(rn, c)], tick)
                    rec["channels"] = c
                elif k == "crossings":
                    d = e.get("direction", "up")
                    x = r.data[c] if comp is None else r.data[c].reshape(r.n, -1)[:, comp]
                    lev = float(np.median(x[r.present[c]])) if L == "median" else float(L)
                    if not r.present[c].any():
                        lev = float("nan")
                    rec.update({"level": lev, "direction": d, "level_rule": "median of present values" if L == "median" else "declared"})
                    es = _concat_events(f"{rn}:{c}:cross", r.clock,
                                        [crossing_events(st, c, lev, d, tick, comp) for st, _ in S.core_streams(rn, [c])
                                         if st.n >= 2], tick) if np.isfinite(lev) else _concat_events("", r.clock, [], tick)
                elif k == "changes":
                    rec["threshold"] = L
                    es = _concat_events(f"{rn}:{c}:change", r.clock,
                                        [change_events(st, c, L, tick) for st, _ in S.core_streams(rn, [c]) if st.n >= 2], tick)
                else:
                    es = _concat_events(f"{rn}:{c}:sat", r.clock,
                                        [saturation_events(st, c, tick) for st, _ in S.core_streams(rn, [c])], tick)
                rec["n_events"] = len(es.ticks)
                S.events.append((rec, es))


# ====================================================================== Δ : intervals
def op_intervals(S: State, mode: Mode):
    sets = [es for _, es in S.events]
    recs = [r for r, _ in S.events]
    crel = [ClockRelation(**c) for c in S.spec.get("clock_relations", [])]
    S.interval_records = []
    S.eg_note = None
    if sets and not any(len(es.ticks) > 1 for es in sets):
        # the core's τ (median inter-event interval) is undefined with no set holding two events
        S.eg_note = "Δ not formed: no event set has two events, so τ (median inter-event interval) is undefined"
        sets = []
    eg = EventGraph(sets) if sets else None
    S.eg = eg
    if eg is None:
        return
    w = mode["windows"]

    def win(ia, given):
        if given is not None:
            return float(given)
        if w["basis"] == "declared":
            if w["interval_window"] is None:
                raise ModeError("windows.basis 'declared' needs windows.interval_window (or a window on each event relation)")
            return float(w["interval_window"])
        tk = sets[ia].ticks
        d = np.diff(tk)
        d = d[d > 0]
        return w["interval_window_isi"] * float(np.median(d)) * sets[ia].tick_s if len(d) else 0.0

    pairs = []
    if "interval" not in mode["relation_types"]:
        S.excluded.append({"relation": "interval", "reason": "relation type not selected by mode"})
    elif S.spec.get("event_relations"):
        for j, er in enumerate(S.spec["event_relations"]):
            A = [i for i, r in enumerate(recs) if r["id"] == er["a"]]
            B = [i for i, r in enumerate(recs) if r["id"] == er["b"]]
            if not A or not B:
                raise ModeError(f"event_relations[{j}]: unknown event id {er['a'] if not A else er['b']!r}")
            for ia in A:
                for ib in B:
                    if recs[ia]["stream"] == recs[ib]["stream"] or {recs[ia]["stream"], recs[ib]["stream"]} != \
                            {recs[A[0]]["stream"], recs[B[0]]["stream"]} or len(A) == 1 and len(B) == 1:
                        pairs.append((ia, ib, er.get("window"), er.get("mode", "causal"), j))
    else:
        pairs = [(i, i, None, "causal", None) for i in range(len(sets))]
    for ia, ib, given, md, j in pairs:
        W = win(ia, given)
        if eg is not None and crel:
            M = interval_matrix(sets[ia], sets[ib], W, md, same=(ia == ib), clock_relations=crel)
            eg.matrices.append((ia, ib, M))
        else:
            eg.relate(ia, ib, W, md)
            M = eg.matrices[-1][2] if isinstance(eg.matrices[-1], tuple) else eg.matrices[-1]
        rec = {"a": ia, "b": ib, "window": W, "mode": md, "declared": j is not None, "n_pairs": int(len(M.rows))}
        if mode["check_properties"] and len(sets[ia].ticks) and len(sets[ib].ticks) and not crel:
            k = 123456789
            M2 = interval_matrix(sets[ia].shifted(k), sets[ib].shifted(k), W, md, same=(ia == ib))
            rec["shift_invariant"] = bool(np.array_equal(M.D, M2.D) and np.array_equal(M.rows, M2.rows)
                                          and np.array_equal(M.cols, M2.cols))
            S.checks.setdefault("Δ.shift_invariance", []).append({"pair": [ia, ib], "holds": rec["shift_invariant"]})
        S.interval_records.append(rec)


# ====================================================================== R : relations
def op_relations(S: State, mode: Mode):
    types = mode["relation_types"]
    graph_streams = {}
    blocks_meta = []

    def need(st):
        graph_streams.setdefault(st.name, st)

    plan = []
    for i, rd in enumerate(S.spec.get("relations", [])):
        ty = rd.get("type")
        if ty not in ("time_adjacency", "derived", "equal_time", "selected_index", "dynamic_linear"):
            raise ModeError(f"relations[{i}]: unknown type {ty!r}")
        if ty not in types:
            S.excluded.append({"relation": i, "type": ty, "reason": "relation type not selected by mode"})
            continue
        if ty == "dynamic_linear":
            continue
        plan.append((i, ty, rd))
    # first pass: materialize streams in declaration order (keeps core key order)
    built = []
    for i, ty, rd in plan:
        sig = rd.get("sigma")
        if sig is not None and isinstance(sig, dict):
            sig = {k: float(v) for k, v in sig.items()}
        if ty == "time_adjacency":
            tgt = resolve(S, rd["stream"])
            if not tgt:
                S.excluded.append({"relation": i, "type": ty, "reason": "stream not on the primary axis"})
            for rn in tgt:
                for st, rows in S.core_streams(rn, rd["channels"]):
                    if st.n < 2:
                        continue
                    need(st)
                    built.append((i, ty, ("time_adjacency", st.name, rd["channels"], sig)))
        elif ty == "derived":
            if rd["map"] not in MAPS:
                raise ModeError(f"relations[{i}]: map {rd['map']!r} not registered")
            src = S.raw[rd["src"]]
            if not src.full(list(rd["binding"].values())):
                raise ModeError(f"relations[{i}]: derived relation inputs of {src.name!r} have absent samples")
            need(S.core_streams(src.name, list(rd["binding"].values()))[0][0])
            if rd["dst"] not in S.derived:
                raise ModeError(f"relations[{i}]: dst {rd['dst']!r} is not a derived stream")
            need(S.derived[rd["dst"]])
            built.append((i, ty, ("derived", rd["src"], rd["dst"], rd["map"], rd["binding"], sig)))
        elif ty == "equal_time":
            a, b = S.raw.get(rd["a"]), S.raw.get(rd["b"])
            if a is None or b is None:
                raise ModeError(f"relations[{i}]: equal_time streams not declared")
            ca = [p[0] for p in rd["pairs"]]
            cb = [p[1] for p in rd["pairs"]]
            if not (a.full(ca) and b.full(cb)):
                raise ModeError(f"relations[{i}]: equal_time between {a.name}.{ca} and {b.name}.{cb} needs both present "
                                "on identical samples, but presence is asynchronous; relate them with interval "
                                "relations (Δ) instead; the kernel never resamples")
            sa = S.core_streams(a.name, ca)[0][0]
            sb = S.core_streams(b.name, cb)[0][0]
            need(sa); need(sb)
            built.append((i, ty, ("equal_time", sa.name, sb.name, [tuple(p) for p in rd["pairs"]], sig)))
        elif ty == "selected_index":
            k = rd.get("index", 0)
            if k >= len(S.sis):
                raise ModeError(f"relations[{i}]: selected index {k} not declared")
            si = S.sis[k]
            st = S.core_streams(si.stream.name, [si.channel])[0][0]
            need(st)
            si2 = si if st is si.stream else SelectedIndex(st, si.channel, si.direction, si.flat_tol)
            built.append((i, ty, ("selected_index", si2, sig)))
    rg = RelationGraph(graph_streams)
    for i, ty, b in built:
        n0 = len(rg.blocks)
        if b[0] == "time_adjacency":
            rg.time_adjacency(b[1], b[2], sigma=b[3])
        elif b[0] == "derived":
            rg.derived(b[1], b[2], MAPS[b[3]], b[4], sigma=b[5])
        elif b[0] == "equal_time":
            rg.equal_time(b[1], b[2], b[3], sigma=b[4])
        elif b[0] == "selected_index":
            rg.selected_index(b[1], sigma=b[2] if b[2] is not None else 1.0)
        for _ in range(len(rg.blocks) - n0):
            blocks_meta.append({"spec_relation": i, "type": ty})
    S.rg = rg
    S.blocks_meta = blocks_meta
    S.report = rg.report() if rg.blocks else {"relations": {}, "total_energy": 0.0, "consistency_radius": 0.0,
                                              "n_nodes": rg.n_nodes if hasattr(rg, "n_nodes") else 0}
    S.eg_report = S.eg.report() if S.eg is not None else None


# ====================================================================== δ, L
def op_coboundary(S: State, mode: Mode):
    rg = S.rg
    if not rg.blocks:
        S.levels["coboundary"] = {"rows": 0}
        return
    D = rg.coboundary()
    L = rg.laplacian()
    S.levels["coboundary"] = {"rows": int(D.shape[0]), "cols": int(D.shape[1]), "nnz": int(D.nnz),
                              "laplacian_nnz": int(L.nnz)}
    if mode["check_properties"]:
        S.checks["δ.linear"] = check_linear(D, S.rng)
        S.checks["L.symmetric"] = check_symmetric(L)
        S.checks["L.psd_random_forms"] = check_psd_random(L, S.rng)
        if all(b.linear for b in rg.blocks) or any(b.linear for b in rg.blocks):
            S.checks["L.energy_identity_linear_blocks"] = check_energy_identity(rg)


# ====================================================================== Λ^k : relation-node levels
def _tuple_weights_for_graph(S: State, rg) -> np.ndarray:
    parts = []
    for nm in rg.streams:
        rn, rows = S.stream_rows.get(nm, (nm, None))
        if rn in S.weights:
            parts.append(np.asarray(S.weights[rn]["w"]["__tuple_mean__"])[rows])
        else:
            st = rg.streams[nm]
            sw = stream_weights(st, {c.name: "observed" for c in st.channels if not c.dtype.startswith("complex")})
            parts.append(np.asarray(sw["__tuple_mean__"]))
    return np.concatenate(parts) if parts else np.zeros(0)


def op_linegraph(S: State, mode: Mode):
    k = mode["levels"]["relation_nodes"]
    cap = mode["caps"]["linegraph_edges"]
    out = {}
    if S.rg.blocks:
        G = LG.from_relation_graph(S.rg)
        tw = _tuple_weights_for_graph(S, S.rg)
        rw = relation_node_weights(G.u, G.v, tw) if len(tw) == G.n_below else None
        it = LG.iterate(G, levels=k, cap=cap) if k >= 1 else None
        out["relation_graph"] = {"level1_nodes": int(len(G.u)), "iterate": _jsonable(it) if it else None}
        S.arrays["L1_relation_u"], S.arrays["L1_relation_v"] = G.u, G.v
        if rw is not None:
            S.arrays["L1_relation_weight"] = rw
            out["relation_graph"]["weight_mean"] = float(np.nanmean(rw)) if np.isfinite(rw).any() else None
        if mode["check_properties"]:
            de = G.dual_edges()
            ok = bool(np.array_equal(de[:, 0], G.u) and np.array_equal(de[:, 1], G.v))
            S.checks["Λ.dual_reconstruction"] = {"holds": ok}
            if rw is not None:
                exp = 0.5 * (tw[G.u] + tw[G.v])
                S.checks["Λ.node_weight_is_endpoint_mean"] = {
                    "holds": bool(np.array_equal(np.isnan(rw), np.isnan(exp)) and np.allclose(rw, exp, equal_nan=True, rtol=0, atol=0))}
        S.rel_nodes = G
        S.rel_iter = it
    if S.eg is not None and S.eg.matrices:
        H = LG.from_event_graph(S.eg)
        it2 = LG.iterate(H, levels=k, cap=cap) if k >= 1 else None
        out["event_graph"] = {"level1_nodes": int(len(H.u)), "iterate": _jsonable(it2) if it2 else None}
        S.ev_iter = it2
    S.levels["relation_nodes"] = out


# ====================================================================== D : dynamics
def op_dynamics(S: State, mode: Mode):
    out = {"dynamic_linear": [], "graph_snapshots": [], "activity_events": [], "relation_span_events": []}
    if "dynamic_linear" in mode["relation_types"]:
        for i, rd in enumerate(S.spec.get("relations", [])):
            if rd.get("type") != "dynamic_linear":
                continue
            for rn in resolve(S, rd["stream"]):
                width, step = windows_for(S, mode, rn)
                for st, rows in S.core_streams(rn, [rd["src"], rd["dst"]]):
                    span = float(st.t[-1] - st.t[0]) if st.n > 1 else 0.0
                    rec = {"spec_relation": i, "stream": rn, "core_stream": st.name, "width": width, "step": step,
                           "axis_unit": S.all_raw[rn].axis_unit, "t0": float(st.t[0])}
                    if span < width:
                        rec["skipped"] = f"span {span:.6g} shorter than window {width:.6g}"
                        out["dynamic_linear"].append(rec)
                        continue
                    res = DynamicLinearRelation(rd["src"], rd["dst"], float(rd.get("sigma", 1.0)), width, step,
                                                rd.get("corr_present", 0.5), rd.get("delta_min", 0.5)).run(st)
                    rec["result"] = res
                    out["dynamic_linear"].append(rec)
    # graph snapshots: per relation block, energy / edge count per window (axis relative to block stream start)
    rg = S.rg
    for bi, b in enumerate(rg.blocks):
        sname = b.src_stream
        rn, rows = S.stream_rows.get(sname, (sname, None))
        base = S.all_raw[rn].t[0] if rn in S.all_raw else rg.streams[sname].t[0]
        ta = rg.streams[b.src_stream].t[b.src] - base
        tb = rg.streams[b.dst_stream].t[b.dst] - base
        if rn not in S.analysis:
            # e.g. the selected_index relation lives on the clock-time stream while the primary index is an axis:
            # declared windows are in axis units, so windowing this block would mix units. Not windowed.
            out["graph_snapshots"].append({"block": bi, "kind": b.kind, "src": b.src_stream, "dst": b.dst_stream,
                                           "skipped": f"block stream {rn!r} is not on the primary index axis"})
            continue
        width, step = windows_for(S, mode, rn)
        r2 = rg.residuals(b)
        r2 = np.sum(np.asarray(r2).reshape(len(b.src), -1) ** 2, axis=1) if len(b.src) else np.zeros(0)
        tmax = max(float(ta.max()) if len(ta) else 0.0, float(tb.max()) if len(tb) else 0.0)
        W = dyn_windows(np.array([0.0, tmax]), width, step) if tmax >= width else []
        en, ne = [], []
        for (a, c) in W:
            m = (ta >= a) & (ta < c) & (tb >= a) & (tb < c)
            en.append(float(r2[m].sum()))
            ne.append(int(m.sum()))
        pres = [n > 0 for n in ne]
        mid = [0.5 * (a + c) for a, c in W]
        rec = {"block": bi, "kind": b.kind, "src": b.src_stream, "dst": b.dst_stream, "width": width, "step": step,
               "t_mid_rel": mid, "energy": en, "n_edges": ne,
               "appear_t_mid": [mid[j] for j in range(1, len(pres)) if pres[j] and not pres[j - 1]],
               "disappear_t_mid": [mid[j] for j in range(1, len(pres)) if pres[j - 1] and not pres[j]],
               "dE_dt": np.gradient(np.asarray(en), np.asarray(mid)).tolist() if len(en) > 1 else []}
        g = int(np.ceil(width / step)) if step > 0 else 1
        if len(en) >= g + 12:
            rc = regime_changes(np.log10(np.asarray(en) + 1e-300), np.asarray(mid), g, delta_min=0.3)
            rec["energy_regime_exploratory"] = rc
        out["graph_snapshots"].append(rec)
        st = rg.streams[sname]
        if isinstance(st.meta, dict) and "activity_span" in st.meta:
            out["relation_span_events"].append({"block": bi, "kind": b.kind, "stream": sname,
                                                "appear_t": float(st.t[0]), "disappear_t": float(st.t[-1])})
    for rn, chans in S.availability.items():
        for c, rec in chans.items():
            for sp in rec.get("activity_spans", []):
                out["activity_events"].append({"stream": rn, "channel": c, "event": "appear", "t": sp["t_start"]})
                out["activity_events"].append({"stream": rn, "channel": c, "event": "disappear", "t": sp["t_end"]})
    S.dyn = out


# ====================================================================== V : variance network
def op_variance(S: State, mode: Mode):
    targets = S.spec.get("variance")
    items = []
    if targets is None:
        for rn in S.analysis:
            r = S.all_raw[rn]
            for c in r.channels:
                if c == "__t__":
                    continue
                for comp in _components(r, c):
                    items.append((rn, c, comp))
    else:
        for v in targets:
            for rn in resolve(S, v["stream"]):
                items.append((rn, v["channel"], v.get("component")))
    series = []
    for rn, c, comp in items:
        r = S.all_raw[rn]
        width, step = windows_for(S, mode, rn)
        for st, rows in S.core_streams(rn, [c]):
            if comp is None and not r.specs[c].shape:
                sst, ch = st, c
            else:
                cs = r.specs[c]
                ch = f"{c}[{comp}]"
                x = np.asarray(st.data[c]).reshape(st.n, -1)[:, comp]
                sst = Stream(st.name + f"/{ch}", st.clock, st.t, (ChannelSpec(ch, cs.unit, lo=cs.lo, hi=cs.hi),), {ch: x})
            span = float(sst.t[-1] - sst.t[0]) if sst.n > 1 else 0.0
            if span < width:
                continue
            vs = variance_scale_series(sst, ch, width, step)
            series.append({"stream": rn, "core_stream": st.name, "channel": c, "component": comp, "width": width,
                           "step": step, "series": vs})
    S.var = series
    groups = {}
    for s in series:
        groups.setdefault((s["core_stream"], s["width"], s["step"]), []).append(s["series"])
    nets = []
    for key, ss in groups.items():
        if len(ss) >= 1:
            nets.append({"core_stream": key[0], "network": variance_scale_network(ss)})
    S.var_nets = nets
    if mode["check_properties"] and series:
        r = S.all_raw[series[0]["stream"]]
        x = r.data[series[0]["channel"]]
        x = (x if series[0]["component"] is None else x.reshape(r.n, -1)[:, series[0]["component"]])
        x = x[np.isfinite(x)][:4096]
        v0 = haar_variance(x)
        v1 = haar_variance(x + 3.25)
        v2 = haar_variance(2.0 * x)
        a0, a1, a2 = (np.asarray(v, float) for v in (v0, v1, v2))
        f = np.isfinite(a0)
        S.checks["V.constant_invariance"] = {"holds": bool(np.allclose(a0[f], a1[f], rtol=1e-9, atol=1e-12 * max(1.0, float(np.max(a0[f])) if f.any() else 1.0)))}
        S.checks["V.quadratic_scaling"] = {"holds": bool(np.allclose(a2[f], 4 * a0[f], rtol=1e-9, atol=0))}


# ====================================================================== C : coupling
def op_coupling(S: State, mode: Mode):
    out = []
    tol_decl = mode["windows"]["coupling_tol"]
    for dl in S.dyn["dynamic_linear"]:
        if "result" not in dl:
            continue
        for vs in S.var:
            if vs["stream"] != dl["stream"] or vs["width"] != dl["width"]:
                continue
            if vs["core_stream"] != dl["core_stream"] and not vs["core_stream"] == dl["stream"]:
                continue
            tol = float(tol_decl) if tol_decl is not None else dl["width"]
            out.append({"relation": dl["spec_relation"], "stream": dl["stream"], "channel": vs["channel"],
                        "component": vs["component"], "tol": tol, "coupling": couple(vs["series"], dl["result"], tol)})
    S.coupling = out


# ====================================================================== Σ : self-similarity
def op_selfsim(S: State, mode: Mode):
    out = {"linegraph_repeat": None, "event_count_scaling": [], "haar_alpha": []}
    if getattr(S, "rel_iter", None):
        out["linegraph_repeat"] = _jsonable(S.rel_iter.get("repeat"))
    dec = mode["windows"]["scaling_deltas"]
    for rec, es in S.events:
        if len(es.ticks) < 20:
            continue
        width, step = windows_for(S, mode, rec["stream"])
        isi = np.diff(es.ticks) * es.tick_s
        isi = isi[isi > 0]
        if dec is not None:
            deltas = [float(d) for d in dec]
        else:
            m = float(np.median(isi)) if len(isi) else 0.0
            deltas = [m * f for f in (2, 4, 8, 16, 32) if m * f < width / 2]
        if len(deltas) < 2 or width <= 0:
            continue
        cs = count_scaling(es, width, step, tuple(deltas))
        out["event_count_scaling"].append({"event_set": rec, "deltas": deltas, "result": cs})
    for v in S.var:
        a = np.asarray(v["series"].get("alpha", []), float)
        if a.size:
            out["haar_alpha"].append({"stream": v["stream"], "channel": v["channel"], "component": v["component"],
                                      "mean": float(np.nanmean(a)) if np.isfinite(a).any() else None,
                                      "std": float(np.nanstd(a)) if np.isfinite(a).any() else None})
    S.selfsim = out


# ====================================================================== operator table
OPERATORS = [
    Operator("I", "ingest/validate", "declared arrays", "Raw streams (values ∪ {absent})", "declared per channel",
             [("time axis strictly increasing (core check)", "proven"), ("absent ≠ 0: NaN/mask → absent, never imputed", "proven")], op_ingest),
    Operator("A_mode", "availability", "Raw × predicates", "Raw with presence masks; activity spans", "dimensionless masks",
             [("gate: presence' = presence ∧ condition", "proven"), ("idempotent", "proven")], op_availability),
    Operator("M", "derived streams", "Stream", "Stream (same clock, same t)", "map-declared", [("causal maps verified upstream", "asserted")], op_derived),
    Operator("P_mode", "primary index", "Raw", "Raw on clock axis, or carriers on selected-index spans", "axis unit",
             [("carrier axis strictly increasing", "proven"), ("original t carried as __t__", "proven")], op_primary),
    Operator("W_mode", "weights", "Raw", "w ∈ [0,1] per sample (NaN where absent)", "1",
             [("physical: affine in x, ∈[0,1]", "asserted"), ("observed: causal, span non-decreasing", "asserted")], op_weights),
    Operator("E_mode", "events", "Raw", "EventSets (integer ticks)", "tick", [("events only at present samples", "proven")], op_events),
    Operator("Δ_mode", "intervals", "EventSet × EventSet", "sparse D ∈ ℤ^{|A|×|B|}", "tick",
             [("exact integer shift invariance", "asserted"), ("rescale covariance", "proven")], op_intervals, "relations"),
    Operator("R_mode", "relations", "core Streams", "RelationGraph (blocks, residuals)", "residual/σ = 1",
             [("residual scaled by σ: dimensionless", "proven")], op_relations, "relations"),
    Operator("δ,L", "coboundary/Laplacian", "C^0 (stacked stalks)", "C^1; L: C^0→C^0", "1",
             [("δ linear", "asserted"), ("L = δᵀδ symmetric PSD", "asserted"), ("xᵀLx = Σ‖r‖² on linear blocks", "asserted")], op_coboundary, "relations"),
    Operator("Λ^k", "relation-node levels", "graph G", "L^k(G) with weights", "1",
             [("dual reconstruction of level 1", "asserted"), ("node weight = endpoint mean", "asserted")], op_linegraph, "relation_nodes"),
    Operator("D_mode", "dynamics", "core Streams × windows", "F(t), dF/dt, appear/disappear, E(t), activity events", "per axis unit",
             [("snapshots have explicit validity windows", "proven")], op_dynamics, "dynamics"),
    Operator("V", "Haar variance network", "scalar series × windows", "V(τ,t), α(t), variance network", "unit²",
             [("invariant to constants", "asserted"), ("V(cx) = c²V(x)", "asserted")], op_variance, "variance"),
    Operator("C", "coupling", "relation series × variance series", "regime-change alignment class + exploratory correlation", "1",
             [("association, not causation", "proven")], op_coupling, "coupling"),
    Operator("Σ", "self-similarity", "level stats, events, V", "repeat, β, α", "1", [("estimators; no scaling assumed", "proven")], op_selfsim, "self_similarity"),
]
PIPELINE = compose(*OPERATORS)


def op_slice(S: State, mode: Mode) -> None:
    run_slices(S, mode, resolve)


# applied after PIPELINE only when mode['detector'] == 'slice', so windowed outputs stay byte-identical
OP_SLICE = Operator("S_slice", "window-free slices", "core Streams", "segments per gap/scale/relation part", "items",
                    [("change indices invariant to t -> a t + b and x -> c x + d", "asserted")], op_slice)


# ====================================================================== result
class NetworkResult:
    def __init__(self, S: State, summary: dict):
        self.state, self.summary = S, summary

    @property
    def mode_hash(self):
        return self.summary["mode_hash"]

    def level(self, name):
        return self.summary["levels"][name]

    @property
    def relation_graph(self):
        return self.state.rg

    @property
    def event_graph(self):
        return self.state.eg

    def summary_json(self) -> str:
        return json.dumps(self.summary, sort_keys=True, indent=1, allow_nan=False)

    def save(self, out_dir: str):
        import os
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            fh.write(self.summary_json())
        with open(os.path.join(out_dir, "mode.json"), "w", encoding="utf-8") as fh:
            json.dump(self.summary["mode"], fh, sort_keys=True, indent=1)
        arrs = {k: np.asarray(v) for k, v in self.state.arrays.items()}
        for rn, w in self.state.weights.items():
            for c, a in w["w"].items():
                arrs[f"weights/{rn}/{c}"] = np.asarray(a)
        for i, (rec, es) in enumerate(self.state.events):
            arrs[f"events/{i}/ticks"] = es.ticks
        np.savez(os.path.join(out_dir, "arrays.npz"), **arrs)
        self.save_involvement(out_dir)

    def save_involvement(self, out_dir: str, label: str | None = None):
        """Extra file for the viewer (involvement.json). Read-only over the results; changes no number above."""
        import os
        import warnings
        from .involvement import build
        try:
            doc = build(self, label)
        except Exception as e:  # the viewer file must never block the core outputs
            warnings.warn(f"involvement.json not written: {type(e).__name__}: {e}")
            return None
        with open(os.path.join(out_dir, "involvement.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, allow_nan=False, separators=(",", ":"))
        return doc


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, complex):
        return [o.real, o.imag]
    if o is None or isinstance(o, (str, int, bool)):
        return o
    if hasattr(o, "to_json"):
        return _jsonable(o.to_json())
    if hasattr(o, "__dict__"):
        return _jsonable({k: v for k, v in vars(o).items() if not k.startswith("_")})
    return str(o)


def _summary(S: State, mode: Mode) -> dict:
    L0 = {}
    for rn in list(S.raw) + list(getattr(S, "raw_carriers", {})):
        r = S.all_raw[rn]
        L0[rn] = {"kind": r.kind, "clock": r.clock, "axis": r.axis, "axis_unit": r.axis_unit, "n": r.n,
                  "channels": {c: {"unit": r.specs[c].unit.symbol, "shape": list(r.specs[c].shape),
                                   "lo": r.specs[c].lo, "hi": r.specs[c].hi} for c in r.channels},
                  "analysed": rn in S.analysis}
        if rn in S.weights:
            L0[rn]["weight_basis"] = S.weights[rn]["basis"]
            tm = np.asarray(S.weights[rn]["w"]["__tuple_mean__"])
            L0[rn]["tuple_weight_mean"] = float(np.nanmean(tm)) if np.isfinite(tm).any() else None
    lv = {
        "level0_tuples": {"streams": L0, "availability": S.availability, "out_of_bounds_absent": S.oob},
        "primary_index": S.levels.get("primary_index"),
        "selected_indices": [{"stream": si.stream.name, "channel": si.channel, "direction": si.direction,
                              "spans": [sp.to_json() for sp in si.segment()]} for si in S.sis],
        "level1_relations": {"relation_graph": S.report if hasattr(S, "report") else None,
                             "blocks": getattr(S, "blocks_meta", []),
                             "events": [r for r, _ in S.events],
                             "intervals": getattr(S, "interval_records", []),
                             "event_graph": S.eg_report if hasattr(S, "eg_report") else None,
                             "event_graph_note": getattr(S, "eg_note", None),
                             "coboundary": S.levels.get("coboundary")},
        "levelk_relation_nodes": S.levels.get("relation_nodes"),
        "dynamics": getattr(S, "dyn", None),
        "variance": {"series": getattr(S, "var", None), "networks": getattr(S, "var_nets", None)},
        "coupling": getattr(S, "coupling", None),
        "self_similarity": getattr(S, "selfsim", None),
    }
    slices = getattr(S, "slices", None)
    if slices is not None:
        lv["slices"] = slices
    spec_wo = {k: v for k, v in S.spec.items() if k != "mode"}
    return _jsonable({
        "kernel_version": KERNEL_VERSION,
        "mode": mode.to_json()["mode"], "preset": mode.preset_name, "mode_hash": mode.hash,
        "spec_hash": hashlib.sha256(canonical(_jsonable(spec_wo)).encode()).hexdigest(),
        "data_hash": _hash_data(S.data_in),
        "operators_applied": S.ops, "operators_skipped": S.skipped,
        "excluded": S.excluded, "property_checks": S.checks,
        "all_property_checks_hold": _all_hold(S.checks),
        "levels": lv,
        "note": "The output is the network: weights, relations, and the conditions under which they change.",
    })


def _all_hold(ch) -> bool:
    ok = True
    for v in ch.values():
        for x in (v if isinstance(v, list) else [v]):
            ok &= bool(x.get("holds", False))
    return ok


def validate(data, spec: dict, mode: Mode) -> None:
    """Mode-vs-data validation on a throw-away state; raises ModeError before any network operator runs."""
    V = State(spec, mode, data)
    try:
        op_ingest(V, mode)
        op_availability(V, mode)
        op_derived(V, mode)
        op_primary(V, mode)
        # W: physical basis needs bounds
        wb = mode["weights"]
        for rn in V.analysis:
            r = V.all_raw[rn]
            for c in r.channels:
                if c == "__t__":
                    continue
                b = wb["per_channel"].get(f"{rn}.{c}", wb["per_channel"].get(c, wb["basis"]))
                if b == "physical" and (r.specs[c].lo is None or r.specs[c].hi is None):
                    raise ModeError(f"weights: physical basis needs declared bounds; {rn}.{c} has none "
                                    "(use 'observed' or 'auto', or declare lo/hi)")
        # E: referenced streams/channels exist
        for i, e in enumerate(mode["events"]):
            for rn in resolve(V, e.get("stream")):
                r = V.all_raw[rn]
                for c in ([e["channel"]] if e.get("channel") else []) + list(e.get("channels") or []):
                    if c not in r.specs:
                        raise ModeError(f"events[{i}]: channel {c!r} not in stream {rn!r}")
        # Δ: declared window basis needs an interval window wherever one is not given per relation
        w = mode["windows"]
        if w["basis"] == "declared" and w["interval_window"] is None and mode["events"] \
                and "interval" in mode["relation_types"]:
            ers = spec.get("event_relations")
            if not ers or any(er.get("window") is None for er in ers):
                raise ModeError("windows.basis 'declared' needs windows.interval_window (or a window on each event relation)")
        # R: presence requirements of identical-sample relations
        for i, rd in enumerate(spec.get("relations", [])):
            if rd.get("type") not in mode["relation_types"]:
                continue
            if rd["type"] == "equal_time":
                a, b = V.raw.get(rd["a"]), V.raw.get(rd["b"])
                if a is None or b is None:
                    raise ModeError(f"relations[{i}]: equal_time streams not declared")
                if not (a.full([p[0] for p in rd["pairs"]]) and b.full([p[1] for p in rd["pairs"]])):
                    raise ModeError(f"relations[{i}]: equal_time needs both sides present on identical samples, but "
                                    "presence is asynchronous; use an interval relation (Δ); the kernel never resamples")
            if rd["type"] == "derived":
                if rd["map"] not in MAPS:
                    raise ModeError(f"relations[{i}]: map {rd['map']!r} not registered")
                if not V.raw[rd["src"]].full(list(rd["binding"].values())):
                    raise ModeError(f"relations[{i}]: derived relation inputs have absent samples")
    except ModeError as e:
        e.stage = "validation (before operators)"
        raise


def run(data, spec: dict | None = None, mode=None) -> NetworkResult:
    """kernel.run(streams_or_arrays, spec, mode) -> NetworkResult.

    data : list of core Streams, or {stream: {"t": array, channel: array, channel+"__present": bool array}}
    spec : declarations (streams, selected_indices, availability, derived_streams, relations, event_relations,
           clock_relations, variance, mode). 'streams' may be omitted when Streams are passed.
    mode : Mode, preset name, or dict; overrides spec['mode'].
    """
    spec = copy.deepcopy(spec or {})
    if isinstance(data, (list, tuple)):
        spec.setdefault("streams", spec_from_streams(data))
        data = data_from_streams(data)
    if mode is None:
        mode = spec.get("mode")
    if isinstance(mode, str):
        mode = Mode.preset(mode)
    elif not isinstance(mode, Mode):
        mode = Mode.from_dict(mode)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        validate(data, spec, mode)                    # all data-dependent refusals happen here, before operators
        S = State(spec, mode, data)
        PIPELINE(S, mode)
        if mode.d.get("detector") == "slice":
            OP_SLICE(S, mode)
    return NetworkResult(S, _summary(S, mode))
