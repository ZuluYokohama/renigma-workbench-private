"""Generalized EquationGraph with configurable boundary/sink ports and lineage coherence."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable
import numpy as np

from .checks import Check

DEFAULT_BOUNDARY_TYPES = ("ensemble",)
DEFAULT_SINK_TYPE = "relation_map"


@dataclass(frozen=True)
class Node:
    """One cited equation or procedure with typed ports, parameters and runtime checks."""
    id: str
    title: str
    source: str
    locator: str
    fidelity: str  # "stated", "named", "pattern", "adapter"
    kind: str      # "boundary", "operator", "diagnostic", "policy"
    inputs: tuple[str, ...]
    output: str | None
    fn: Callable[..., tuple[Any, list[Check]]] | None = None
    params: dict[str, tuple] = field(default_factory=dict)
    note: str = ""

    def run(self, state: dict[str, Any], **params: Any) -> tuple[Any, list[Check]]:
        if self.fn is None:
            raise RuntimeError(f"Node {self.id} has no executable function")
        args = [state[t] for t in self.inputs]
        ctx = state.get("_ctx")
        if ctx is not None:
            return self.fn(*args, ctx=ctx, **params)
        return self.fn(*args, **params)

    def card(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "source": self.source,
            "locator": self.locator,
            "fidelity": self.fidelity,
            "inputs": list(self.inputs),
            "output": self.output,
            "params": {k: list(v) for k, v in self.params.items()},
            "note": self.note,
        }


class EquationGraph:
    """Directed operator graph with typed flow edges, lineage coherence, and configurable boundary/sink."""

    def __init__(
        self,
        nodes: dict[str, Node] | None = None,
        *,
        boundary_types: tuple[str, ...] = DEFAULT_BOUNDARY_TYPES,
        sink_type: str = DEFAULT_SINK_TYPE,
        equivalent: tuple[tuple[str, str], ...] | None = None,
        controls: dict[str, tuple[str, ...] | str] | None = None,
    ):
        self.nodes = dict(nodes or {})
        self.boundary_types = tuple(boundary_types)
        self.sink_type = sink_type
        self.equivalent = tuple(equivalent or ())
        self.controls = dict(controls or {})
        self.edges = self._edges()

    def _provides(self, node: Node) -> tuple[str, ...]:
        if node.kind == "boundary":
            return self.boundary_types
        return (node.output,) if node.output else ()

    def _edges(self) -> list[dict[str, Any]]:
        edges = []
        for a in self.nodes.values():
            for b in self.nodes.values():
                if a.id == b.id or b.kind in ("boundary", "policy"):
                    continue
                shared = sorted(set(self._provides(a)) & set(b.inputs))
                if shared:
                    edges.append({"from": a.id, "to": b.id, "type": "flow", "ports": shared})
        for a, b in self.equivalent:
            if a in self.nodes and b in self.nodes:
                edges.append({"from": a, "to": b, "type": "equivalent", "ports": []})
        operators = [n.id for n in self.nodes.values() if n.kind == "operator"]
        for p, targets in self.controls.items():
            if p not in self.nodes:
                continue
            resolved = operators if targets == "*operators*" else [t for t in targets if t in self.nodes]
            for t in resolved:
                edges.append({"from": p, "to": t, "type": "controls", "ports": []})
        return edges

    def chains(self, max_len: int = 7) -> list[tuple[str, ...]]:
        """Operator sequences from boundary_types to sink_type with no dangling terms."""
        ops = [n for n in self.nodes.values() if n.kind == "operator"]
        found: dict[frozenset, tuple[str, ...]] = {}
        root = {f"boundary:{t}": (t, frozenset()) for t in self.boundary_types}

        def coherent(versions: dict[str, tuple[str, frozenset[str]]], inputs: dict[str, str]) -> bool:
            for own, v in inputs.items():
                for t in inputs:
                    if t == own:
                        continue
                    seen = [u for u in versions[v][1] if versions[u][0] == t]
                    latest = [u for u in seen if not any(u in versions[o][1] for o in seen)]
                    if latest and inputs[t] != latest[0]:
                        return False
            return True

        def dfs(
            chain: tuple[str, ...],
            avail: dict[str, str],
            versions: dict[str, tuple[str, frozenset[str]]],
            consumed: set[str],
            wiring: frozenset,
        ) -> None:
            for node in ops:
                if node.id in chain or not all(t in avail for t in node.inputs):
                    continue
                inputs = {t: avail[t] for t in node.inputs}
                if not coherent(versions, inputs):
                    continue
                now_consumed = consumed | set(inputs.values())
                prev = avail.get(node.output)
                if prev is not None and not prev.startswith("boundary:") and prev not in now_consumed:
                    continue  # would overwrite a term nobody used
                step = (node.id, tuple(sorted(inputs.items())))
                new_chain, new_wiring = chain + (node.id,), wiring | {step}
                if node.output == self.sink_type:
                    produced = {v for v in versions if not v.startswith("boundary:")}
                    if produced <= now_consumed:
                        found.setdefault(frozenset(new_wiring), new_chain)
                    continue
                if len(new_chain) < max_len:
                    vid = node.id
                    lineage = frozenset(inputs.values()).union(*(versions[v][1] for v in inputs.values()))
                    dfs(
                        new_chain,
                        {**avail, node.output: vid},
                        {**versions, vid: (node.output, lineage)},
                        now_consumed,
                        new_wiring,
                    )

        dfs((), {t: f"boundary:{t}" for t in self.boundary_types}, root, set(), frozenset())
        return sorted(found.values(), key=lambda c: (len(c), c))

    def configurations(self, max_len: int = 7) -> list[tuple[tuple[str, dict], ...]]:
        out = []
        for chain in self.chains(max_len):
            grids = []
            for nid in chain:
                params = self.nodes[nid].params
                keys = sorted(params)
                grids.append([dict(zip(keys, vals)) for vals in product(*(params[k] for k in keys))])
            for combo in product(*grids):
                out.append(tuple(zip(chain, combo)))
        return out

    def adjacency(self) -> tuple[list[str], np.ndarray]:
        ids = sorted(self.nodes)
        pos = {n: i for i, n in enumerate(ids)}
        w = np.zeros((len(ids), len(ids)), dtype=float)
        for e in self.edges:
            i, j = pos[e["from"]], pos[e["to"]]
            w[i, j] = w[j, i] = 1.0
        return ids, w

    def summary(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        fidelity: dict[str, int] = {}
        etypes: dict[str, int] = {}
        for n in self.nodes.values():
            kinds[n.kind] = kinds.get(n.kind, 0) + 1
            fidelity[n.fidelity] = fidelity.get(n.fidelity, 0) + 1
        for e in self.edges:
            etypes[e["type"]] = etypes.get(e["type"], 0) + 1
        return {"nodes": len(self.nodes), "by_kind": kinds, "by_fidelity": fidelity, "edges_by_type": etypes}

    def to_mermaid(self) -> str:
        style = {"flow": "-->", "equivalent": "<-.->", "controls": "-.->"}
        lines = ["flowchart LR"]
        for n in self.nodes.values():
            lines.append(f'  {n.id}["{n.id}<br/><small>{n.source}: {n.locator}</small>"]')
        for e in self.edges:
            label = "|" + ",".join(e["ports"]) + "|" if e["ports"] else ""
            lines.append(f"  {e['from']} {style[e['type']]}{label} {e['to']}")
        return "\n".join(lines)


SCANNER_CONTROLS: dict[str, tuple[str, ...] | str] = {
    "speculate_verify": "*operators*",
    "coarse_gate": ("homological_affinity",),
    "recursive_split_stability": ("topological_map", "spectral_map"),
    "stability_consensus": ("topological_map", "spectral_map"),
}


def get_scanner_nodes() -> dict[str, Node]:
    """Return dictionary of standard relational scanner nodes."""
    from network_engine.affinity import geometry_affinity, homological_affinity, mi_affinity, precision_partial
    from network_engine.spectral import (
        knn_support,
        spectral_map,
        subsystem_diffusion_map,
        subsystem_eigenmap,
        subsystem_laplacian,
        subsystem_spectral_cut,
        subsystem_transition,
        topological_map,
    )

    nodes = [
        Node(
            id="inbound_network",
            title="Three-layer inbound configurator: ingest, causal state lift, port projection",
            source="adapter",
            locator="network_engine.inbound",
            fidelity="adapter",
            kind="boundary",
            inputs=(),
            output="ensemble",
        ),
        Node(
            id="mi_affinity",
            title="Pairwise normalised mutual information NMI(S_i, S_j)",
            source="ml_cheatsheet",
            locator="Sec. 2.8.3, Eq. 2.54; identity 2.57",
            fidelity="stated",
            kind="operator",
            inputs=("ensemble",),
            output="affinity",
            fn=mi_affinity,
            params={"bins": (4,)},
            note="Computed on calibration-fitted dominant projections; normalised by sqrt(H(X)H(Y)).",
        ),
        Node(
            id="precision_partial",
            title="Tikhonov-regularised precision partial correlation",
            source="ml_cheatsheet",
            locator="Sec. 7.4 ridge regularisation applied to sample covariance inversion",
            fidelity="named",
            kind="operator",
            inputs=("ensemble",),
            output="affinity",
            fn=precision_partial,
            params={"lam": (0.05, 0.35)},
            note="Separates direct conditional linear couplings from indirect chains.",
        ),
        Node(
            id="geometry_affinity",
            title="Gaussian RBF kernel over internal state-distance matrices",
            source="petersen",
            locator="Lecture 14.3, p. 78 (applied to normalised pairwise state distance matrices)",
            fidelity="pattern",
            kind="operator",
            inputs=("ensemble",),
            output="affinity",
            fn=geometry_affinity,
            note="Compares subsystems with unequal state dimensions via internal distance geometry.",
        ),
        Node(
            id="homological_affinity",
            title="Exact GF(2) adjacent-layer persistence across subsystem clique complexes",
            source="gardinazzi",
            locator="Eq. 1 and Eq. 7",
            fidelity="stated",
            kind="operator",
            inputs=("ensemble",),
            output="affinity",
            fn=homological_affinity,
            params={"local_k": (5, 7)},
            note="Combines H_1 spanning-bar ratio with 1-skeleton Jaccard overlap on shared calibration landmarks.",
        ),
        Node(
            id="knn_support",
            title="Symmetrised top-k subsystem affinity support",
            source="gardinazzi",
            locator="Sec. 3, kNN graph G_l",
            fidelity="stated",
            kind="operator",
            inputs=("affinity",),
            output="affinity",
            fn=knn_support,
            params={"k": (2, 3)},
        ),
        Node(
            id="laplacian",
            title="Subsystem graph Laplacian L = D - W",
            source="petersen",
            locator="Def. 19.4; Eqs. 85-86",
            fidelity="stated",
            kind="operator",
            inputs=("affinity",),
            output="laplacian",
            fn=subsystem_laplacian,
        ),
        Node(
            id="spectral_cut",
            title="Subsystem sweep cut minimising Ncut",
            source="petersen",
            locator="Def. 19.5; Props. 19.1-19.2; Eqs. 87-91",
            fidelity="stated",
            kind="operator",
            inputs=("affinity", "laplacian"),
            output="partition",
            fn=subsystem_spectral_cut,
        ),
        Node(
            id="laplacian_eigenmap",
            title="Normalised-Laplacian subsystem coordinates",
            source="petersen",
            locator="Spectral clustering step 2; Eq. 91",
            fidelity="stated",
            kind="operator",
            inputs=("affinity", "laplacian"),
            output="embedding",
            fn=subsystem_eigenmap,
            params={"p": (2,)},
        ),
        Node(
            id="transition",
            title="Subsystem random-walk transition matrix M = D^-1 W",
            source="petersen",
            locator="Sec. 20.3, Eq. 102",
            fidelity="stated",
            kind="operator",
            inputs=("affinity",),
            output="transition",
            fn=subsystem_transition,
        ),
        Node(
            id="diffusion_map",
            title="Truncated subsystem diffusion map phi_t^(p)",
            source="petersen",
            locator="Defs. 20.2-20.3; Props. 20.1-20.2",
            fidelity="stated",
            kind="operator",
            inputs=("affinity", "transition"),
            output="embedding",
            fn=subsystem_diffusion_map,
            params={"t": (1, 2), "p": (2,)},
        ),
        Node(
            id="topological_map",
            title="Topological relationship map assembler (supports disconnected islands)",
            source="gardinazzi",
            locator="Eq. 1 clique Betti numbers + Laplacian component nullity",
            fidelity="pattern",
            kind="operator",
            inputs=("affinity", "laplacian"),
            output="relation_map",
            fn=topological_map,
        ),
        Node(
            id="spectral_map",
            title="Spectral relationship map assembler (coordinates, Ncut partition and backbone Betti)",
            source="adapter",
            locator="network_engine.spectral.spectral_map",
            fidelity="adapter",
            kind="operator",
            inputs=("affinity", "embedding", "partition"),
            output="relation_map",
            fn=spectral_map,
        ),
        Node(
            id="speculate_verify",
            title="Speculate, then verify: reject any chain with a failed node check",
            source="siip_landscape",
            locator="Plan-Execute-Verify protocol",
            fidelity="pattern",
            kind="policy",
            inputs=(),
            output=None,
        ),
        Node(
            id="coarse_gate",
            title="Closed merit gate admitting candidate pairs to Stage-2 homology within budget",
            source="siip_landscape",
            locator="Bounded resource gate before expensive verification",
            fidelity="pattern",
            kind="policy",
            inputs=(),
            output=None,
        ),
        Node(
            id="recursive_split_stability",
            title="Recursive halving of calibration rows; worst-segment edge rank agreement kept",
            source="rlm",
            locator="Sec. 1 and Fig. 2 recursive context decomposition",
            fidelity="pattern",
            kind="policy",
            inputs=(),
            output=None,
        ),
        Node(
            id="stability_consensus",
            title="Stability-weighted consensus across surviving operator chains",
            source="adapter",
            locator="network_engine.meta",
            fidelity="adapter",
            kind="policy",
            inputs=(),
            output=None,
        ),
    ]
    return {n.id: n for n in nodes}


def scanner_graph(nodes: dict[str, Node] | None = None) -> EquationGraph:
    """Construct the generalized EquationGraph for subsystem relationship scanning."""
    return EquationGraph(
        nodes or get_scanner_nodes(),
        boundary_types=DEFAULT_BOUNDARY_TYPES,
        sink_type=DEFAULT_SINK_TYPE,
        equivalent=(),
        controls=SCANNER_CONTROLS,
    )

