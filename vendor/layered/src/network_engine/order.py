"""Ordering events across streams without a shared clock.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import bisect

from .errors import CausalOrderError, SchemaError


@dataclass(frozen=True, order=True)
class Event:
    stream: str
    index: int


@dataclass
class CausalOrder:
    lengths: dict                                  # stream name -> number of samples
    relations: list = field(default_factory=list)  # (Event a, Event b): a precedes b

    def __post_init__(self):
        self.validate()

    def _nodes(self):
        per = defaultdict(set)
        for a, b in self.relations:
            for e in (a, b):
                if e.stream not in self.lengths:
                    raise SchemaError(f"unknown stream {e.stream!r}")
                if not 0 <= e.index < self.lengths[e.stream]:
                    raise SchemaError(f"event {e} out of range")
                per[e.stream].add(e.index)
        return {k: sorted(v) for k, v in per.items()}

    def _graph(self):
        per = self._nodes()
        succ = defaultdict(set)
        for s, idxs in per.items():
            for i, j in zip(idxs, idxs[1:]):
                succ[Event(s, i)].add(Event(s, j))
        for a, b in self.relations:
            if a == b:
                raise CausalOrderError(f"reflexive relation {a} < {a}")
            succ[a].add(b)
        nodes = {Event(s, i) for s, idxs in per.items() for i in idxs}
        return per, succ, nodes

    def validate(self) -> None:
        per, succ, nodes = self._graph()
        indeg = {n: 0 for n in nodes}
        for a in succ:
            for b in succ[a]:
                indeg[b] += 1
        q = deque(n for n, d in indeg.items() if d == 0)
        seen = 0
        while q:
            n = q.popleft()
            seen += 1
            for m in succ[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    q.append(m)
        if seen != len(nodes):
            stuck = sorted(n for n, d in indeg.items() if d > 0)[:6]
            raise CausalOrderError(f"relations contain a cycle; events involved include {stuck}")

    def add(self, a: Event, b: Event) -> "CausalOrder":
        return CausalOrder(dict(self.lengths), self.relations + [(a, b)])

    def precedes(self, a: Event, b: Event) -> bool:
        """a < b in the generated partial order."""
        if a.stream == b.stream:
            return a.index < b.index
        per, succ, _ = self._graph()
        idxs = per.get(a.stream, [])
        k = bisect.bisect_left(idxs, a.index)
        if k == len(idxs):
            return False
        start = Event(a.stream, idxs[k])
        seen, q = {start}, deque([start])
        while q:
            n = q.popleft()
            if n.stream == b.stream and n.index <= b.index:
                return True
            for m in succ[n]:
                if m not in seen:
                    seen.add(m)
                    q.append(m)
        return False

    def concurrent(self, a: Event, b: Event) -> bool:
        return a != b and not self.precedes(a, b) and not self.precedes(b, a)

    def to_json(self) -> dict:
        return {"lengths": self.lengths, "relations": [[[a.stream, a.index], [b.stream, b.index]] for a, b in self.relations]}
