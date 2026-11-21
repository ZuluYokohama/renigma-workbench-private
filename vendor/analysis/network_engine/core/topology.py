"""Clique complexes and exact GF(2) homology on a shared vertex set.

Chains are Python integers used as bit vectors over a global simplex index,
so complexes on the same vertices (two layers and their intersection) live in
one chain space and the maps between their homology groups can be ranked.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any
import numpy as np


class Complex:
    """A simplicial complex stored as sorted vertex tuples per dimension."""

    def __init__(self, n_vertices: int, simplices: dict[int, set[tuple[int, ...]]]):
        self.n_vertices = n_vertices
        self.simplices = {p: set(s) for p, s in simplices.items()}
        self.max_dim = max(self.simplices) if self.simplices else 0

    def __and__(self, other: "Complex") -> "Complex":
        if self.n_vertices != other.n_vertices:
            raise ValueError(f"complexes must share a vertex set ({self.n_vertices} vs {other.n_vertices} vertices)")
        dims = range(min(self.max_dim, other.max_dim) + 1)
        return Complex(self.n_vertices, {p: self.simplices.get(p, set()) & other.simplices.get(p, set()) for p in dims})

    def count(self, p: int) -> int:
        """Number of p-simplices."""
        return len(self.simplices.get(p, set()))

    def is_closed(self) -> bool:
        """Every face of every simplex is present (the complex is well formed)."""
        for p in range(1, self.max_dim + 1):
            faces = self.simplices.get(p - 1, set())
            for s in self.simplices.get(p, set()):
                if any(f not in faces for f in combinations(s, p)):
                    return False
        return True


def clique_complex(adjacency: np.ndarray, max_dim: int = 2) -> Complex:
    """Fill every clique of at most max_dim + 1 vertices (Gardinazzi et al., Eq. 1)."""
    a = np.asarray(adjacency) != 0
    n = a.shape[0]
    nbrs = [set(np.flatnonzero(a[i]).tolist()) - {i} for i in range(n)]
    simplices: dict[int, set[tuple[int, ...]]] = {0: {(i,) for i in range(n)}}
    current = simplices[0]
    for p in range(1, max_dim + 1):
        nxt = set()
        for s in current:
            common = set.intersection(*(nbrs[v] for v in s)) if s else set()
            for v in common:
                if v > s[-1]:
                    nxt.add(s + (v,))
        simplices[p] = nxt
        current = nxt
    return Complex(n, simplices)


class _Index:
    """Global bit position of every simplex in the union of several complexes."""

    def __init__(self, complexes: list[Complex]):
        self.pos: dict[int, dict[tuple[int, ...], int]] = {}
        top = max((c.max_dim for c in complexes), default=0)
        for p in range(top + 1):
            union = set().union(*(c.simplices.get(p, set()) for c in complexes))
            self.pos[p] = {s: i for i, s in enumerate(sorted(union))}

    def chain(self, p: int, simplices) -> int:
        """Bit vector of the given p-simplices."""
        v = 0
        for s in simplices:
            v |= 1 << self.pos[p][s]
        return v

    def boundary(self, s: tuple[int, ...]) -> int:
        """Bit vector of the boundary faces of a simplex."""
        p = len(s) - 1
        if p == 0:
            return 0
        return self.chain(p - 1, combinations(s, p))


class _Echelon:
    """Reduced echelon basis over GF(2); normal_form is the quotient map C -> C/span."""

    def __init__(self):
        self.rows: dict[int, int] = {}

    def normal_form(self, v: int) -> int:
        """Reduce a vector modulo the span (the quotient map)."""
        for pivot, row in self.rows.items():
            if (v >> pivot) & 1:
                v ^= row
        return v

    def add(self, v: int) -> bool:
        """Add a vector to the span; return whether the rank grew."""
        v = self.normal_form(v)
        if not v:
            return False
        pivot = v.bit_length() - 1
        for key, row in self.rows.items():
            if (row >> pivot) & 1:
                self.rows[key] = row ^ v
        self.rows[pivot] = v
        return True

    @property
    def rank(self) -> int:
        """Dimension of the span."""
        return len(self.rows)


def _rank(vectors) -> int:
    e = _Echelon()
    for v in vectors:
        e.add(v)
    return e.rank


def _cycles_and_boundaries(c: Complex, idx: _Index, p: int) -> tuple[list[int], list[int]]:
    """A basis of the p-cycles Z_p and generators of the p-boundaries B_p."""
    cells = sorted(c.simplices.get(p, set()))
    if p == 0:
        cycles = [idx.chain(0, [s]) for s in cells]
    else:
        # Kernel of the boundary map by elimination with combination tracking.
        pivots: dict[int, tuple[int, int]] = {}
        cycles = []
        for s in cells:
            vec, comb = idx.boundary(s), idx.chain(p, [s])
            while vec:
                top = vec.bit_length() - 1
                if top not in pivots:
                    pivots[top] = (vec, comb)
                    break
                pv, pc = pivots[top]
                vec, comb = vec ^ pv, comb ^ pc
            if not vec:
                cycles.append(comb)
    boundaries = [idx.boundary(s) for s in c.simplices.get(p + 1, set())]
    return cycles, boundaries


def betti_numbers(c: Complex) -> dict[int, int]:
    """beta_p = dim Z_p - rank B_p for p = 0..max_dim (the top one is of the truncated complex)."""
    idx = _Index([c])
    out = {}
    for p in range(c.max_dim + 1):
        z, b = _cycles_and_boundaries(c, idx, p)
        out[p] = len(z) - _rank(b)
    return out


def euler_characteristic(c: Complex) -> int:
    """Alternating sum of simplex counts."""
    return sum((-1) ** p * c.count(p) for p in range(c.max_dim + 1))


def interlayer_persistence(a: Complex, b: Complex, p: int = 1) -> dict[str, float]:
    """Exact adjacent-layer inter-layer persistence (Gardinazzi et al., Eq. 7).

    For the zigzag A <- A&B -> B with induced maps f, g on H_p, the number of
    bars spanning all three terms is rank f + rank g - rank (f, g). Z_p(A, B)
    divides that count by beta_p(A), and is 0 when beta_p(A) is 0.
    """
    inter = a & b
    idx = _Index([a, b, inter])
    z_i, b_i = _cycles_and_boundaries(inter, idx, p)
    _, b_a = _cycles_and_boundaries(a, idx, p)
    _, b_b = _cycles_and_boundaries(b, idx, p)
    ea, eb = _Echelon(), _Echelon()
    for v in b_a:
        ea.add(v)
    for v in b_b:
        eb.add(v)
    shift = max(len(idx.pos.get(p, {})), 1)
    in_a = [ea.normal_form(z) for z in z_i]
    in_b = [eb.normal_form(z) for z in z_i]
    rank_f, rank_g = _rank(in_a), _rank(in_b)
    rank_fg = _rank(x | (y << shift) for x, y in zip(in_a, in_b))
    spanning = rank_f + rank_g - rank_fg
    beta_a = betti_numbers(a).get(p, 0)
    beta_b = betti_numbers(b).get(p, 0)
    beta_i = len(z_i) - _rank(b_i)
    return {
        "p": p,
        "bars_spanning_A_to_B": spanning,
        "beta_A": beta_a,
        "beta_intersection": beta_i,
        "beta_B": beta_b,
        "Z_p": spanning / beta_a if beta_a else 0.0,
    }
