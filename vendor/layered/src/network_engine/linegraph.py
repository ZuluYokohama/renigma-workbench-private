"""Views of the network where relations themselves are the elements.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import ks_2samp

from .errors import SchemaError


@dataclass
class RelationNodes:
    """Level-l graph whose nodes are the edges of level l-1.
    u, v: endpoints (indices into the level below) of each node; data: per-node arrays."""
    n_below: int
    u: np.ndarray
    v: np.ndarray
    data: dict = field(default_factory=dict)
    level: int = 1

    @property
    def n(self) -> int:
        return len(self.u)

    def adjacency_pairs(self, cap: int | None = None):
        """Pairs (a, b), a < b, of relation nodes sharing an endpoint (deduplicated)."""
        ends = np.concatenate([self.u, self.v])
        ids = np.concatenate([np.arange(self.n), np.arange(self.n)])
        keep = np.r_[self.u != self.v, np.ones(self.n, bool)]   # self-loop counted once
        ends, ids = ends[keep], ids[keep]
        deg = np.bincount(ends, minlength=self.n_below)
        total = int(np.sum(deg * (deg - 1) // 2))
        if cap is not None and total > cap:
            return None, total
        order = np.lexsort((ids, ends))
        ends, ids = ends[order], ids[order]
        starts = np.r_[0, np.cumsum(deg)[:-1]]
        A, B = [], []
        for d in np.unique(deg[deg > 1]):
            vs = np.nonzero(deg == d)[0]
            block = ids[starts[vs][:, None] + np.arange(d)[None, :]]   # (#vertices, d)
            iu, ju = np.triu_indices(d, 1)
            A.append(block[:, iu].ravel()); B.append(block[:, ju].ravel())
        if not A:
            return np.zeros((0, 2), np.int64), 0
        P = np.stack([np.concatenate(A), np.concatenate(B)], 1)
        P.sort(axis=1)
        P = np.unique(P, axis=0)
        return P, total

    def degrees(self) -> np.ndarray:
        P, _ = self.adjacency_pairs()
        return np.bincount(P.ravel(), minlength=self.n)

    def lift(self, cap: int | None = None):
        """Next level: nodes = adjacency pairs of this level. Returns None if over cap."""
        P, total = self.adjacency_pairs(cap)
        if P is None:
            return None
        return RelationNodes(self.n, P[:, 0], P[:, 1], {}, self.level + 1)

    def dual_edges(self):
        """The level below, reconstructed from stored endpoints: edge multiset (u, v)."""
        return np.stack([self.u, self.v], 1)


def from_edges(n_nodes: int, u, v, data=None) -> RelationNodes:
    u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
    if len(u) != len(v) or (len(u) and (u.max() >= n_nodes or v.max() >= n_nodes or min(u.min(), v.min()) < 0)):
        raise SchemaError("edge endpoints out of range")
    return RelationNodes(n_nodes, u, v, dict(data or {}), 1)


def from_relation_graph(rg) -> RelationNodes:
    """One relation node per edge of every block of a RelationGraph, carrying kind, block id,
    interval t_v - t_u (s) and discrepancy ||r/sigma|| (0 for order-only edges)."""
    U, V, kind, blk, dt, disc = [], [], [], [], [], []
    for i, b in enumerate(rg.blocks):
        u, v = rg.node_id(b.src_stream, b.src), rg.node_id(b.dst_stream, b.dst)
        R = rg.residuals(b)
        su, sv = rg.streams[b.src_stream], rg.streams[b.dst_stream]
        tu = su.t[b.src] * su.time_unit.scale
        tv = sv.t[b.dst] * sv.time_unit.scale
        U.append(u); V.append(v); blk.append(np.full(len(u), i)); kind += [b.kind] * len(u)
        dt.append(tv - tu if su.clock == sv.clock else np.full(len(u), np.nan))
        disc.append(np.sqrt(np.sum(R ** 2, axis=1)) if b.rows else np.zeros(len(u)))
    return from_edges(rg.n_nodes, np.concatenate(U), np.concatenate(V),
                      {"kind": np.array(kind), "block": np.concatenate(blk), "interval_s": np.concatenate(dt),
                       "discrepancy": np.concatenate(disc)})


def from_event_graph(eg) -> RelationNodes:
    u, v, D, w = eg.edges()
    return from_edges(int(eg.base[-1]), u, v, {"interval_ticks": D, "interval_s": D * eg.sets[0].tick_s, "weight": w})


def level_stats(deg: np.ndarray) -> dict:
    deg = np.asarray(deg, float)
    m = deg.mean() if len(deg) else 0.0
    return {"n_nodes": int(len(deg)), "n_edges": int(deg.sum() // 2), "degree_mean": float(m),
            "degree_cv": float(deg.std() / m) if m > 0 else float("nan"),
            "degree_min": float(deg.min()) if len(deg) else 0.0, "degree_max": float(deg.max()) if len(deg) else 0.0}


def repeat(a: np.ndarray, b: np.ndarray, ks_tol: float = 0.10, cv_tol: float = 0.05) -> dict:
    """Pre-registered 'structure repeats' test between two samples (degrees or intervals),
    on the scale-free normalization x / mean(x)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b) or a.mean() <= 0 or b.mean() <= 0:
        return {"repeat": False, "reason": "empty or zero-mean"}
    na, nb = a / a.mean(), b / b.mean()
    ks = 0.0 if (np.ptp(na) == 0 and np.ptp(nb) == 0 and na[0] == nb[0]) else float(ks_2samp(na, nb).statistic)
    dcv = abs(na.std() - nb.std())
    return {"repeat": bool(ks <= ks_tol and dcv <= cv_tol), "ks": ks, "dcv": float(dcv)}


def iterate(G: RelationNodes, levels: int = 3, cap: int = 200_000) -> dict:
    """Iterate the relation-node construction. Level 0 = the tuple/event graph G's nodes
    (degree from G's edges); level l >= 1 = L^l. Stops before exceeding the cap."""
    deg0 = np.bincount(np.r_[G.u, G.v], minlength=G.n_below)
    out = {"levels": [level_stats(deg0)], "repeat": [], "capped": False, "cap": cap}
    prev_deg, cur = deg0, G
    for lvl in range(1, levels + 1):
        P, total = cur.adjacency_pairs(cap)
        if P is None:
            out["capped"] = True
            out["next_level_edges_would_be"] = total
            break
        d = np.bincount(P.ravel(), minlength=cur.n)
        out["levels"].append(level_stats(d))
        out["repeat"].append(repeat(prev_deg, d))
        prev_deg = d
        if lvl < levels:
            cur = RelationNodes(cur.n, P[:, 0], P[:, 1], {}, cur.level + 1)
    return out
