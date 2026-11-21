"""Event timing and spacing between events.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .errors import SchemaError, ClockError, TimeAxisError
from .stream import Stream

DEFAULT_TICK_S = 1e-9


def to_ticks(t_s: np.ndarray, tick_s: float) -> np.ndarray:
    q = np.rint(np.asarray(t_s, float) / tick_s)
    if np.any(np.abs(q) > 2 ** 62):
        raise TimeAxisError("time / tick exceeds int64 range; choose a coarser tick")
    return q.astype(np.int64)


@dataclass
class EventSet:
    """One marked point process on one clock: sorted int64 ticks plus marks."""
    source: str                 # free-text provenance (not used for grouping)
    clock: str
    ticks: np.ndarray           # (n,) int64, non-decreasing
    tick_s: float = DEFAULT_TICK_S
    marks: dict = field(default_factory=dict)   # name -> (n, ...) array
    mark_scales: dict = field(default_factory=dict)  # name -> sigma (same unit as mark) for consistency energy

    def __post_init__(self):
        self.ticks = np.asarray(self.ticks, np.int64)
        if self.ticks.ndim != 1 or np.any(np.diff(self.ticks) < 0):
            raise TimeAxisError(f"{self.source}: event ticks must be 1-D non-decreasing")
        for k, v in self.marks.items():
            if len(v) != len(self.ticks):
                raise SchemaError(f"mark {k!r} length {len(v)} != {len(self.ticks)}")

    @property
    def n(self) -> int:
        return len(self.ticks)

    def shifted(self, dticks: int) -> "EventSet":
        return EventSet(self.source, self.clock, self.ticks + np.int64(dticks), self.tick_s, dict(self.marks), dict(self.mark_scales))


# ------------------------------------------------------------ event extraction
def sample_events(stream: Stream, channels=None, tick_s: float = DEFAULT_TICK_S) -> EventSet:
    """Every sample is an event; its tuple values are the marks."""
    names = channels or [c.name for c in stream.channels]
    return EventSet(f"{stream.name}:samples", stream.clock, to_ticks(stream.t * stream.time_unit.scale, tick_s), tick_s,
                    {n: np.asarray(stream.data[n]) for n in names})


def crossing_events(stream: Stream, channel: str, level: float, direction: str = "up",
                    tick_s: float = DEFAULT_TICK_S, component=None) -> EventSet:
    """Level crossings of a real scalar (or one component) with linear interpolation.
    Up-crossing between samples k-1, k: x[k-1] < level <= x[k]. Marks: direction (+1/-1),
    slope (unit/s) at the crossing. A crossing needs a previous sample, so a sample
    exactly at the level at index 0 is not an event."""
    x = np.asarray(stream.data[channel], float)
    if component is not None:
        x = x[:, component]
    if x.ndim != 1:
        raise SchemaError("crossing_events needs a scalar channel or a component")
    t = stream.t * stream.time_unit.scale
    a, b = x[:-1], x[1:]
    up = (a < level) & (b >= level)
    dn = (a > level) & (b <= level)
    sel = up if direction == "up" else dn if direction == "down" else (up | dn)
    k = np.nonzero(sel)[0]
    frac = (level - a[k]) / (b[k] - a[k])
    tc = t[k] + frac * (t[k + 1] - t[k])
    slope = (b[k] - a[k]) / (t[k + 1] - t[k])
    return EventSet(f"{stream.name}:{channel}:cross@{level}", stream.clock, to_ticks(tc, tick_s), tick_s,
                    {"direction": np.where(up[k], 1, -1), "slope": slope})


def change_events(stream: Stream, channel: str, threshold: float, tick_s: float = DEFAULT_TICK_S) -> EventSet:
    """Event at sample k when ||x_k - x_{k-1}|| > threshold. Mark: the jump vector."""
    x = np.asarray(stream.data[channel])
    d = np.diff(x.reshape(len(x), -1), axis=0)
    mag = np.linalg.norm(np.abs(d), axis=1)
    k = np.nonzero(mag > threshold)[0] + 1
    return EventSet(f"{stream.name}:{channel}:change>{threshold}", stream.clock,
                    to_ticks(stream.t[k] * stream.time_unit.scale, tick_s), tick_s,
                    {"jump": d[k - 1].reshape((len(k),) + x.shape[1:]), "value": x[k]})


def saturation_events(stream: Stream, channel: str, tick_s: float = DEFAULT_TICK_S) -> EventSet:
    """Entry into saturation (any component at a declared bound)."""
    f = stream.spec(channel).saturation(stream.data[channel]).reshape(stream.n, -1).any(axis=1)
    k = np.nonzero(f & ~np.r_[False, f[:-1]])[0]
    return EventSet(f"{stream.name}:{channel}:saturation", stream.clock,
                    to_ticks(stream.t[k] * stream.time_unit.scale, tick_s), tick_s, {"index": k})


# ------------------------------------------------------------ interval matrices
@dataclass
class IntervalMatrix:
    """Sparse D[i, j] = t_j - t_i (ticks) over related pairs (i in A, j in B)."""
    rows: np.ndarray    # (m,) int64
    cols: np.ndarray    # (m,) int64
    D: np.ndarray       # (m,) int64 ticks
    shape: tuple
    tick_s: float
    mode: str

    def seconds(self) -> np.ndarray:
        return self.D * self.tick_s

    def to_sparse(self) -> sp.csr_matrix:
        """CSR with D in seconds. Note: zero intervals are stored explicitly (see rows/cols)."""
        return sp.csr_matrix((self.seconds(), (self.rows, self.cols)), shape=self.shape)

    def pairs(self) -> set:
        return set(zip(self.rows.tolist(), self.cols.tolist()))


def interval_matrix(A: EventSet, B: EventSet, window_s: float, mode: str = "causal",
                    same: Optional[bool] = None, clock_relations=()) -> IntervalMatrix:
    """Pairs with 0 < D <= W ('causal': B after A) or |D| <= W ('symmetric').
    For the same set (same=True, default when A is B) the diagonal i == j is excluded.
    Cross-clock pairs require a declared ClockRelation (applied to B's ticks)."""
    if A.tick_s != B.tick_s:
        raise SchemaError("event sets must share a tick")
    tb = B.ticks
    if A.clock != B.clock:
        rel = [r for r in clock_relations if r.src == B.clock and r.dst == A.clock]
        if not rel:
            raise ClockError(f"no clock relation {B.clock!r} -> {A.clock!r}; intervals undefined")
        tb = to_ticks(rel[0].apply(B.ticks * B.tick_s), B.tick_s)
        order = np.argsort(tb, kind="stable")
        if np.any(order != np.arange(len(order))):
            raise ClockError("clock relation reorders events")
    same = (A is B) if same is None else same
    W = int(np.rint(window_s / A.tick_s))
    ta = A.ticks
    if mode == "causal":
        lo = np.searchsorted(tb, ta, side="right")
        hi = np.searchsorted(tb, ta + W, side="right")
    elif mode == "symmetric":
        lo = np.searchsorted(tb, ta - W, side="left")
        hi = np.searchsorted(tb, ta + W, side="right")
    else:
        raise SchemaError("mode must be 'causal' or 'symmetric'")
    cnt = hi - lo
    rows = np.repeat(np.arange(len(ta)), cnt)
    starts = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
    cols = np.arange(cnt.sum()) + starts
    D = tb[cols] - ta[rows]
    if same:
        keep = rows != cols
        rows, cols, D = rows[keep], cols[keep], D[keep]
    return IntervalMatrix(rows.astype(np.int64), cols.astype(np.int64), D.astype(np.int64),
                          (len(ta), len(tb)), A.tick_s, mode)


def next_k_matrix(A: EventSet, k: int = 1) -> IntervalMatrix:
    """Each event related to its next k events (k=1 gives the ISI chain)."""
    n = A.n
    rows = np.concatenate([np.arange(n - j) for j in range(1, k + 1)]) if n > 1 else np.zeros(0, np.int64)
    cols = np.concatenate([np.arange(j, n) for j in range(1, k + 1)]) if n > 1 else np.zeros(0, np.int64)
    return IntervalMatrix(rows, cols, A.ticks[cols] - A.ticks[rows], (n, n), A.tick_s, f"next{k}")


# ------------------------------------------------------------ ISI statistics
def isi_stats(E: EventSet, bins_per_decade: int = 4) -> dict:
    """First-class inter-event-interval statistics.
    CV = sigma/mu; burstiness B = (sigma - mu)/(sigma + mu) (-1 periodic, 0 Poisson, -> 1 bursty);
    LV = 3/(n-1) sum ((I_i - I_{i+1})/(I_i + I_{i+1}))^2 (1 for Poisson, 0 periodic);
    memory M = Pearson corr(I_i, I_{i+1}); histogram of log10(I / median I) (scale-free)."""
    I = np.diff(E.ticks).astype(np.float64)
    out = {"n_events": E.n, "n_intervals": len(I)}
    if len(I) < 3:
        return out | {"note": "fewer than 3 intervals"}
    mu, sd = I.mean(), I.std()
    a, b = I[:-1], I[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        lv_terms = np.where(a + b > 0, ((a - b) / (a + b)) ** 2, 0.0)
        M = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    med = np.median(I)
    pos = I[I > 0]
    edges = np.arange(np.floor(np.log10(pos.min() / med) * bins_per_decade),
                      np.ceil(np.log10(pos.max() / med) * bins_per_decade) + 1) / bins_per_decade if len(pos) else np.zeros(1)
    hist, _ = np.histogram(np.log10(pos / med), bins=edges) if len(edges) > 1 else (np.zeros(0), None)
    return out | {
        "mean_s": mu * E.tick_s, "median_s": med * E.tick_s, "std_s": sd * E.tick_s,
        "rate_hz": 1.0 / (mu * E.tick_s) if mu > 0 else float("inf"),
        "cv": sd / mu if mu > 0 else float("nan"),
        "burstiness": (sd - mu) / (sd + mu) if (sd + mu) > 0 else float("nan"),
        "lv": 3.0 * lv_terms.mean(), "memory": M, "zero_intervals": int(np.sum(I == 0)),
        "log10_isi_over_median_bin_edges": edges.tolist(), "log10_isi_over_median_hist": hist.tolist(),
    }


# ------------------------------------------------------------ interval-derived event graph
@dataclass
class EventGraph:
    """Nodes = events of all sets (concatenated). Edges = related pairs from interval
    matrices; weight w = exp(-|D| / tau). Default tau = median ISI over all sets'
    next-1 intervals (so weights are dimensionless and rescale-invariant)."""
    sets: list
    matrices: list = field(default_factory=list)   # (ia, ib, IntervalMatrix)
    tau_s: Optional[float] = None

    def __post_init__(self):
        self.base = np.r_[0, np.cumsum([s.n for s in self.sets])]
        if len({s.tick_s for s in self.sets}) > 1:
            raise SchemaError("all event sets must share a tick")

    def relate(self, ia: int, ib: int, window_s: float, mode: str = "causal", clock_relations=()) -> IntervalMatrix:
        M = interval_matrix(self.sets[ia], self.sets[ib], window_s, mode, same=(ia == ib), clock_relations=clock_relations)
        self.matrices.append((ia, ib, M))
        return M

    def tau_ticks(self) -> float:
        if self.tau_s is not None:
            return self.tau_s / self.sets[0].tick_s
        I = np.concatenate([np.diff(s.ticks) for s in self.sets if s.n > 1])
        I = I[I > 0]
        if not len(I):
            raise SchemaError("cannot derive tau: no positive intervals")
        return float(np.median(I))

    def edges(self):
        tau = self.tau_ticks()
        u, v, D = [], [], []
        for ia, ib, M in self.matrices:
            u.append(self.base[ia] + M.rows); v.append(self.base[ib] + M.cols); D.append(M.D)
        if not u:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.int64), np.zeros(0)
        u, v, D = np.concatenate(u), np.concatenate(v), np.concatenate(D)
        return u, v, D, np.exp(-np.abs(D) / tau)

    def adjacency(self) -> sp.csr_matrix:
        u, v, D, w = self.edges()
        N = int(self.base[-1])
        A = sp.coo_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(N, N)).tocsr()
        return A

    def laplacian(self) -> sp.csr_matrix:
        A = self.adjacency()
        return (sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsr()

    def components(self) -> np.ndarray:
        return connected_components(self.adjacency(), directed=False)[1]

    def fiedler_partition(self) -> np.ndarray:
        L = self.laplacian().toarray()
        w, V = np.linalg.eigh(L)
        return (V[:, 1] >= 0).astype(int)

    def mark_consistency(self, mark: str) -> dict:
        """Sheaf energy on the event graph with stalk = the named mark, restriction maps =
        identity on that mark, edge weight w: E = sum_e w_e ||(m_v - m_u)/sigma||^2.
        Only edges whose both ends carry the mark contribute. sigma from mark_scales (required)."""
        vals, have, sig = [], [], None
        for s in self.sets:
            if mark in s.marks:
                if mark not in s.mark_scales:
                    raise SchemaError(f"mark {mark!r} in {s.source!r} has no declared scale (sigma)")
                sig = s.mark_scales[mark] if sig is None else sig
                if s.mark_scales[mark] != sig:
                    raise SchemaError("mark scales differ across sets")
                vals.append(np.asarray(s.marks[mark], float).reshape(s.n, -1)); have.append(np.ones(s.n, bool))
            else:
                vals.append(None); have.append(np.zeros(s.n, bool))
        dims = {v.shape[1] for v in vals if v is not None}
        if len(dims) != 1:
            raise SchemaError("mark absent or with inconsistent dimension")
        d = dims.pop()
        X = np.concatenate([v if v is not None else np.zeros((h.size, d)) for v, h in zip(vals, have)])
        H = np.concatenate(have)
        u, v, D, w = self.edges()
        k = H[u] & H[v]
        r = np.linalg.norm((X[v[k]] - X[u[k]]) / sig, axis=1)
        return {"edges": int(k.sum()), "energy": float(np.sum(w[k] * r ** 2)),
                "radius": float(np.max(np.sqrt(w[k]) * r)) if k.any() else 0.0}

    def report(self) -> dict:
        u, v, D, w = self.edges()
        comps = self.components()
        return {"n_events": int(self.base[-1]), "n_edges": int(len(u)), "tau_s": self.tau_ticks() * self.sets[0].tick_s,
                "n_components": int(comps.max() + 1) if len(comps) else 0,
                "degree_mean": float(2 * len(u) / max(1, self.base[-1])),
                "isi": [isi_stats(s) for s in self.sets],
                "interval_s_quantiles": (np.quantile(np.abs(D) * self.sets[0].tick_s, [0.1, 0.5, 0.9]).tolist() if len(D) else [])}
