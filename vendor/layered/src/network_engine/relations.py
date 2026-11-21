"""The relation layer: how tuples connect and how well they agree.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .errors import UnitError, SchemaError, ClockError
from .manifold import qangle
from .stream import Stream
from .units import Unit, ONE


@dataclass(frozen=True)
class Coord:
    channel: str
    component: tuple     # index within the channel's shape (+ ('re'|'im') for complex)
    unit: Unit           # coherent-SI unit of this coordinate (scale 1)
    default_sigma: Optional[float]   # from declared range span, in coherent SI


def _layout(stream: Stream) -> list:
    coords = []
    for c in stream.channels:
        si_unit = Unit(c.unit.dims, 1.0, c.unit.extra, c.unit.dim_str())
        span = (c.hi - c.lo) * c.unit.scale if (c.lo is not None and c.hi is not None) else None
        for comp in (np.ndindex(*c.shape) if c.shape else [()]):
            parts = [("re",), ("im",)] if c.is_complex else [()]
            for p in parts:
                coords.append(Coord(c.name, tuple(comp) + p, si_unit, span))
    return coords


def _stalks(stream: Stream) -> np.ndarray:
    cols = []
    for c in stream.channels:
        x = np.asarray(stream.data[c.name]).reshape(stream.n, -1) * c.unit.scale
        if c.is_complex:
            x = np.stack([x.real, x.imag], axis=2).reshape(stream.n, -1)
        cols.append(x.astype(float))
    return np.concatenate(cols, axis=1) if cols else np.zeros((stream.n, 0))


@dataclass
class RelationBlock:
    kind: str
    src_stream: str
    dst_stream: str
    src: np.ndarray            # (m,) sample indices in src stream
    dst: np.ndarray            # (m,) sample indices in dst stream
    rows: int
    sigma: np.ndarray          # (rows,)
    row_units: list
    Fu: Optional[np.ndarray] = None   # (rows, d_src) for linear blocks
    Fv: Optional[np.ndarray] = None   # (rows, d_dst)
    rho: Optional[Callable] = None    # nonlinear: rho(Xu (m,d_src), Xv (m,d_dst)) -> (m, rows)
    note: str = ""

    @property
    def linear(self) -> bool:
        return self.rho is None


@dataclass
class RelationGraph:
    streams: dict = field(default_factory=dict)   # name -> Stream
    blocks: list = field(default_factory=list)

    def __post_init__(self):
        self._lay, self._X, self._base, self._next = {}, {}, {}, 0
        initial, self.streams = dict(self.streams), {}
        for nm, s in initial.items():
            self._register(nm, s)

    def _register(self, nm, s):
        if nm != s.name:
            raise SchemaError(f"graph key {nm!r} != stream name {s.name!r}")
        self.streams[nm] = s
        self._lay[nm] = _layout(s)
        self._X[nm] = _stalks(s)
        self._base[nm] = self._next
        self._next += s.n

    def add_stream(self, s: Stream) -> None:
        if s.name in self.streams:
            raise SchemaError(f"stream {s.name!r} already in graph")
        self._register(s.name, s)

    @property
    def n_nodes(self) -> int:
        return sum(s.n for s in self.streams.values())

    def node_id(self, stream: str, k):
        return self._base[stream] + np.asarray(k)

    # ---------------------------------------------------------------- helpers
    def _select(self, stream: str, channels) -> tuple:
        lay = self._lay[stream]
        idx = [i for i, c in enumerate(lay) if c.channel in channels]
        if not idx:
            raise SchemaError(f"no coordinates for {channels} in {stream!r}")
        return idx, [lay[i] for i in idx]

    def _sigmas(self, coords, sigma) -> np.ndarray:
        out = []
        for c in coords:
            if sigma is not None and c.channel in sigma:
                out.append(float(sigma[c.channel]))
            elif c.default_sigma is not None:
                out.append(float(c.default_sigma))
            else:
                raise SchemaError(f"channel {c.channel!r}: no sigma given and no declared range to derive one")
        return np.array(out)

    # ------------------------------------------------------- relation builders
    def add_linear(self, kind, src_stream, dst_stream, src, dst, Fu, Fv, row_units, sigma, note=""):
        """General linear relation with an explicit unit check per row."""
        Fu, Fv = np.atleast_2d(np.asarray(Fu, float)), np.atleast_2d(np.asarray(Fv, float))
        for F, st in ((Fu, src_stream), (Fv, dst_stream)):
            lay = self._lay[st]
            if F.shape != (len(row_units), len(lay)):
                raise SchemaError(f"restriction map shape {F.shape} != {(len(row_units), len(lay))}")
            for r, ru in enumerate(row_units):
                for j in np.nonzero(F[r])[0]:
                    if not lay[j].unit.same_dims(ru):
                        raise UnitError(f"row {r} has unit [{ru.dim_str()}] but combines coordinate "
                                        f"{lay[j].channel}{lay[j].component} of [{lay[j].unit.dim_str()}]")
        self.blocks.append(RelationBlock(kind, src_stream, dst_stream, np.asarray(src), np.asarray(dst), len(row_units),
                                         np.asarray(sigma, float), list(row_units), Fu, Fv, None, note))

    def time_adjacency(self, stream: str, channels, sigma: Optional[dict] = None) -> None:
        """Edges (k, k+1) comparing the selected Euclidean channels: r = x_{k+1} - x_k."""
        s = self.streams[stream]
        for c in channels:
            if s.spec(c).manifold.kind != "euclidean":
                return self._geodesic_adjacency(stream, channels, sigma)
        idx, coords = self._select(stream, channels)
        d = len(self._lay[stream])
        F = np.zeros((len(idx), d))
        F[np.arange(len(idx)), idx] = 1.0
        k = np.arange(s.n - 1)
        self.add_linear("time_adjacency", stream, stream, k, k + 1, F, F, [c.unit for c in coords],
                        self._sigmas(coords, sigma), f"channels={list(channels)}")

    def _geodesic_adjacency(self, stream, channels, sigma):
        s = self.streams[stream]
        if sigma is None or any(c not in sigma for c in channels):
            raise SchemaError("manifold channels need an explicit sigma (rad)")
        sl = {c: [i for i, co in enumerate(self._lay[stream]) if co.channel == c] for c in channels}
        kinds = {c: s.spec(c).manifold.kind for c in channels}

        def rho(Xu, Xv):
            cols = []
            for c in channels:
                a, b = Xu[:, sl[c]], Xv[:, sl[c]]
                cols.append(qangle(a, b) if kinds[c] == "unit_quaternion" else np.linalg.norm(b - a, axis=1))
            return np.stack(cols, axis=1)
        k = np.arange(s.n - 1)
        self.blocks.append(RelationBlock("time_adjacency", stream, stream, k, k + 1, len(channels),
                                         np.array([sigma[c] for c in channels], float), [ONE] * len(channels),
                                         rho=rho, note="geodesic"))

    def derived(self, src_stream: str, dst_stream: str, dmap, binding: dict, sigma: Optional[dict] = None) -> None:
        """Edges (src_k, dst_k): residual = recorded output - map(inputs). Same clock and t required."""
        a, b = self.streams[src_stream], self.streams[dst_stream]
        if a.clock != b.clock:
            raise ClockError("derived relation across different clocks")
        if a.n != b.n or not np.array_equal(a.t, b.t):
            raise SchemaError("derived relation needs identical time arrays")
        expect = dmap.apply_as_stream(a, binding, "__expect__")
        Xe = _stalks(expect)
        outs = [o.name for o in dmap.outputs]
        lay_b = self._lay[dst_stream]
        sel = {o: [i for i, c in enumerate(lay_b) if c.channel == o] for o in outs}
        lay_e = _layout(expect)
        sel_e = {o: [i for i, c in enumerate(lay_e) if c.channel == o] for o in outs}
        kinds = {o.name: o.manifold.kind for o in dmap.outputs}
        sig = []
        for o in dmap.outputs:
            if kinds[o.name] != "euclidean":
                if sigma is None or o.name not in sigma:
                    raise SchemaError(f"manifold output {o.name!r} needs explicit sigma (rad)")
                sig.append(sigma[o.name])
            else:
                sig += list(self._sigmas([c for c in lay_e if c.channel == o.name], sigma))

        def rho(Xu, Xv, _Xe=Xe, _idx=None):
            # Xu rows correspond to src samples given by the block's src index (all k here)
            cols = []
            for o in outs:
                got, exp = Xv[:, sel[o]], _Xe[:, sel_e[o]]
                if kinds[o] == "unit_quaternion":
                    cols.append(qangle(got, exp)[:, None])
                else:
                    cols.append(got - exp)
            return np.concatenate(cols, axis=1)
        k = np.arange(a.n)
        self.blocks.append(RelationBlock("derived", src_stream, dst_stream, k, k, len(sig), np.array(sig, float),
                                         [ONE] * len(sig), rho=rho, note=f"map={dmap.name}"))

    def equal_time(self, sa: str, sb: str, pairs, sigma: dict) -> None:
        """Edges (a_k, b_k) between two streams on one clock with identical t, comparing
        channel pairs [(ca, cb), ...]. Geodesic for manifold channels, difference otherwise.
        sigma is keyed by ca."""
        A, B = self.streams[sa], self.streams[sb]
        if A.clock != B.clock:
            raise ClockError("equal_time relation across different clocks")
        if A.n != B.n or not np.array_equal(A.t, B.t):
            raise SchemaError("equal_time relation needs identical time arrays")
        la, lb = self._lay[sa], self._lay[sb]
        ia = {ca: [i for i, c in enumerate(la) if c.channel == ca] for ca, _ in pairs}
        ib = {cb: [i for i, c in enumerate(lb) if c.channel == cb] for _, cb in pairs}
        for ca, cb in pairs:
            if not la[ia[ca][0]].unit.same_dims(lb[ib[cb][0]].unit):
                raise UnitError(f"equal_time: {ca} and {cb} have different dimensions")
        kinds = {ca: A.spec(ca).manifold.kind for ca, _ in pairs}

        def rho(Xu, Xv):
            cols = []
            for ca, cb in pairs:
                a, b = Xu[:, ia[ca]], Xv[:, ib[cb]]
                cols.append(qangle(a, b)[:, None] if kinds[ca] == "unit_quaternion" else b - a)
            return np.concatenate(cols, axis=1)
        sig = []
        for ca, _ in pairs:
            sig += [sigma[ca]] * (1 if kinds[ca] == "unit_quaternion" else len(ia[ca]))
        k = np.arange(A.n)
        self.blocks.append(RelationBlock("equal_time", sa, sb, k, k, len(sig), np.array(sig, float), [ONE] * len(sig),
                                         rho=rho, note=f"pairs={pairs}"))

    def causal(self, order, compare: Optional[dict] = None) -> None:
        """Edges for declared cross-stream relations a < b. With no `compare`, the edge
        carries order only (zero-row map). `compare` = {"channels": [...], "sigma": {...}}
        adds a linear comparison of identically laid-out channels."""
        groups = {}
        for ea, eb in order.relations:
            groups.setdefault((ea.stream, eb.stream), []).append((ea.index, eb.index))
        for (sa, sb), pairs in groups.items():
            src, dst = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            if compare is None:
                self.blocks.append(RelationBlock("causal", sa, sb, src, dst, 0, np.zeros(0), [],
                                                 np.zeros((0, len(self._lay[sa]))), np.zeros((0, len(self._lay[sb])))))
            else:
                ia, ca = self._select(sa, compare["channels"])
                ib, cb = self._select(sb, compare["channels"])
                Fu = np.zeros((len(ia), len(self._lay[sa]))); Fu[np.arange(len(ia)), ia] = 1
                Fv = np.zeros((len(ib), len(self._lay[sb]))); Fv[np.arange(len(ib)), ib] = 1
                self.add_linear("causal", sa, sb, src, dst, Fu, Fv, [c.unit for c in ca],
                                self._sigmas(ca, compare.get("sigma")))

    def selected_index(self, si, sigma: Optional[float] = None) -> None:
        """Edges (k, k+1) on the index channel. Two residual rows:
        [max(0, -dir*ds)/sigma  (reversal size, dimensionless after scaling),
         1 if |ds| <= flat_tol else 0  (flat indicator)].  Nonzero iff the interval is flagged."""
        nm = si.stream.name
        if nm not in self.streams:
            raise SchemaError("selected index stream not in graph")
        j = [i for i, c in enumerate(self._lay[nm]) if c.channel == si.channel][0]
        scale = si.stream.spec(si.channel).unit.scale
        sg = sigma if sigma is not None else self._sigmas([self._lay[nm][j]], None)[0]
        d, tol = si.direction, si.flat_tol * scale

        def rho(Xu, Xv):
            ds = Xv[:, j] - Xu[:, j]
            return np.stack([np.maximum(0.0, -d * ds) / sg, (np.abs(ds) <= tol).astype(float)], axis=1)
        k = np.arange(si.stream.n - 1)
        self.blocks.append(RelationBlock("selected_index", nm, nm, k, k + 1, 2, np.ones(2), [ONE, ONE], rho=rho,
                                         note=f"channel={si.channel}, direction={d}"))

    # ------------------------------------------------------------- evaluation
    def residuals(self, block: RelationBlock) -> np.ndarray:
        """Scaled residuals r/sigma, shape (m, rows)."""
        Xu = self._X[block.src_stream][block.src]
        Xv = self._X[block.dst_stream][block.dst]
        if block.rows == 0:
            return np.zeros((len(block.src), 0))
        R = (Xv @ block.Fv.T - Xu @ block.Fu.T) if block.linear else block.rho(Xu, Xv)
        return R / block.sigma

    def coboundary(self) -> sp.csr_matrix:
        """Row-scaled coboundary delta over linear blocks, acting on the global stalk vector."""
        offs, tot = {}, 0
        for nm, s in self.streams.items():
            offs[nm] = tot
            tot += s.n * len(self._lay[nm])
        rows, cols, vals, r0 = [], [], [], 0
        for b in self.blocks:
            if not b.linear or b.rows == 0:
                continue
            du, dv = len(self._lay[b.src_stream]), len(self._lay[b.dst_stream])
            for e, (u, v) in enumerate(zip(b.src, b.dst)):
                for (F, node, d, sgn, st) in ((b.Fu, u, du, -1.0, b.src_stream), (b.Fv, v, dv, 1.0, b.dst_stream)):
                    rr, cc = np.nonzero(F)
                    rows += list(r0 + e * b.rows + rr)
                    cols += list(offs[st] + node * d + cc)
                    vals += list(sgn * F[rr, cc] / b.sigma[rr])
            r0 += len(b.src) * b.rows
        return sp.csr_matrix((vals, (rows, cols)), shape=(r0, tot))

    def global_vector(self) -> np.ndarray:
        return np.concatenate([self._X[nm].ravel() for nm in self.streams])

    def laplacian(self) -> sp.csr_matrix:
        D = self.coboundary()
        return (D.T @ D).tocsr()

    def adjacency(self, weighted: bool = True) -> sp.csr_matrix:
        """Node-level graph; weight = exp(-||r_e/sigma_e||^2) (agreement), 1 for order-only edges."""
        N = self.n_nodes
        r, c, w = [], [], []
        for b in self.blocks:
            u, v = self.node_id(b.src_stream, b.src), self.node_id(b.dst_stream, b.dst)
            ww = np.exp(-np.sum(self.residuals(b) ** 2, axis=1)) if (weighted and b.rows) else np.ones(len(u))
            r += list(u) + list(v); c += list(v) + list(u); w += list(ww) * 2
        return sp.csr_matrix((w, (r, c)), shape=(N, N))

    def components(self) -> np.ndarray:
        """Connected components of the relation graph (structural grouping)."""
        return connected_components(self.adjacency(False), directed=False)[1]

    def fiedler_partition(self) -> np.ndarray:
        """Two-way split by the sign of the Fiedler vector of the agreement-weighted
        graph Laplacian. Dense eigendecomposition: intended for <= ~3000 nodes."""
        A = self.adjacency(True).toarray()
        Lg = np.diag(A.sum(1)) - A
        w, V = np.linalg.eigh(Lg)
        return (V[:, 1] >= 0).astype(int)

    def report(self, top: int = 5) -> dict:
        """First-class output: relational consistency per kind plus value checks."""
        rel, tot_E, radius = {}, 0.0, 0.0
        for i, b in enumerate(self.blocks):
            R = self.residuals(b)
            en = np.sqrt(np.sum(R ** 2, axis=1)) if b.rows else np.zeros(len(b.src))
            E = float(np.sum(en ** 2)); rad = float(en.max()) if len(en) else 0.0
            worst = np.argsort(-en)[:top]
            key = f"{i}:{b.kind}:{b.src_stream}->{b.dst_stream}"
            rel[key] = {"kind": b.kind, "linear": b.linear, "edges": int(len(b.src)), "rows": b.rows,
                        "energy": E, "radius": rad, "edges_nonzero": int(np.sum(en > 0)),
                        "worst": [{"src": int(b.src[j]), "dst": int(b.dst[j]), "norm": float(en[j])} for j in worst if en[j] > 0],
                        "note": b.note}
            tot_E += E; radius = max(radius, rad)
        values = {}
        for nm, s in self.streams.items():
            sat = s.saturation()
            values[nm] = {"n": s.n, "saturated_samples": {k: int(np.any(v.reshape(s.n, -1), axis=1).sum()) for k, v in sat.items()},
                          "manifold_max_residual": {c.name: float(c.manifold.residual(s.data[c.name]).max())
                                                    for c in s.channels if c.manifold.kind != "euclidean"},
                          "effective_time_resolution_s": s.effective_time_resolution_s()}
        comps = self.components()
        return {"relations": rel, "total_energy": tot_E, "consistency_radius": radius,
                "n_nodes": self.n_nodes, "n_components": int(comps.max() + 1) if len(comps) else 0, "values": values}
