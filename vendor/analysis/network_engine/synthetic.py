"""Deterministic heterogeneous multi-subsystem benchmark fixtures (simulated)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import numpy as np

from network_engine.inbound.ingest import RawSpec


@dataclass(frozen=True)
class SyntheticBenchmark:
    """Ground-truth metadata and declarative specifications for synthetic benchmark."""
    specs: dict[str, RawSpec]
    clusters: dict[str, tuple[str, ...]]
    undirected_edges: set[tuple[str, str]]
    directed_edges: set[tuple[str, str]]

    def ground_truth_adjacency(self, node_order: list[str]) -> np.ndarray:
        """Construct binary symmetric ground-truth adjacency matrix for given node order."""
        n = len(node_order)
        adj = np.zeros((n, n), dtype=float)
        idx_map = {name: i for i, name in enumerate(node_order)}
        for u, v in self.undirected_edges:
            if u in idx_map and v in idx_map:
                i, j = idx_map[u], idx_map[v]
                adj[i, j] = adj[j, i] = 1.0
        return adj


def coupled_subsystems(n: int = 180, seed: int = 20261110) -> dict[str, RawSpec]:
    """Six heterogeneous inbound sources across two coupled clusters and one independent control.

    Ground-truth generative structure:
      Cluster A (oscillatory / phase-coupled):
        - sub_alpha: 2D state trace [sin(wt), cos(wt)] + noise (raw lift)
        - sub_beta:  1D scalar driven nonlinearly by sub_alpha[0] (causal jet lift [x, dx, d2x])
        - sub_gamma: irregularly sampled relay of 0.75*beta + 0.45*alpha[1] (causal hold align)
      Cluster B (regime / quadratic-coupled):
        - sub_delta: 3D slow regime process (raw lift)
        - sub_epsilon: 1D scalar nonlinearly coupled to sub_delta (causal delay lift)
      Uncoupled control:
        - sub_noise: independent AR(1) Gaussian noise (raw lift)
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 18.0, n)
    idx_full = np.arange(n, dtype=float)

    # Cluster A
    a0 = np.sin(1.15 * t) + 0.30 * np.cos(2.30 * t) + rng.normal(0.0, 0.10, n)
    a1 = np.cos(1.15 * t) - 0.25 * np.sin(2.30 * t) + rng.normal(0.0, 0.10, n)
    alpha = np.column_stack([a0, a1])

    beta = 0.85 * a0 + 0.35 * (a0 ** 2 - 0.5) + rng.normal(0.0, 0.10, n)

    # Irregularly sampled subsystem (drops ~20% of interior ticks deterministically from RNG)
    keep = np.ones(n, dtype=bool)
    drop_candidates = rng.choice(np.arange(2, n - 2), size=max(n // 6, 4), replace=False)
    keep[drop_candidates] = False
    gamma_full = 0.75 * beta + 0.45 * a1 + rng.normal(0.0, 0.10, n)

    # Cluster B (independent of Cluster A)
    d0 = np.sin(0.47 * t + 0.9) + 0.60 * np.sin(1.73 * t) + rng.normal(0.0, 0.11, n)
    d1 = 0.80 * d0 + 0.40 * np.cos(0.91 * t) + rng.normal(0.0, 0.11, n)
    d2 = -0.65 * d0 + 0.50 * d1 + rng.normal(0.0, 0.11, n)
    delta = np.column_stack([d0, d1, d2])

    epsilon = 0.80 * d0 + 0.45 * d1 + 0.25 * np.tanh(1.5 * d2) + rng.normal(0.0, 0.11, n)

    # Independent noise subsystem
    noise = np.empty(n, dtype=float)
    noise[0] = rng.normal(0.0, 1.0)
    for i in range(1, n):
        noise[i] = 0.25 * noise[i - 1] + rng.normal(0.0, 0.95)

    return {
        "sub_alpha": RawSpec(values=alpha, index=idx_full, lift="raw", role="cluster_A_driver"),
        "sub_beta": RawSpec(values=beta, index=idx_full, lift="jet", role="cluster_A_follower"),
        "sub_gamma": RawSpec(
            values=gamma_full[keep],
            index=idx_full[keep],
            lift="raw",
            role="cluster_A_irregular_relay",
        ),
        "sub_delta": RawSpec(values=delta, index=idx_full, lift="raw", role="cluster_B_driver"),
        "sub_epsilon": RawSpec(
            values=epsilon,
            index=idx_full,
            lift="delay",
            delay_steps=3,
            delay_tau=1,
            role="cluster_B_follower",
        ),
        "sub_noise": RawSpec(values=noise, index=idx_full, lift="raw", role="independent_control"),
    }


def generate_benchmark(n: int = 180, seed: int = 20261110) -> SyntheticBenchmark:
    """Generate coupled subsystems along with explicit ground-truth metadata."""
    specs = coupled_subsystems(n=n, seed=seed)
    clusters = {
        "cluster_A": ("sub_alpha", "sub_beta", "sub_gamma"),
        "cluster_B": ("sub_delta", "sub_epsilon"),
        "control": ("sub_noise",),
    }
    undirected_edges = {
        ("sub_alpha", "sub_beta"),
        ("sub_beta", "sub_gamma"),
        ("sub_alpha", "sub_gamma"),
        ("sub_delta", "sub_epsilon"),
    }
    directed_edges = {
        ("sub_alpha", "sub_beta"),
        ("sub_beta", "sub_gamma"),
        ("sub_alpha", "sub_gamma"),
        ("sub_delta", "sub_epsilon"),
    }
    return SyntheticBenchmark(
        specs=specs,
        clusters=clusters,
        undirected_edges=undirected_edges,
        directed_edges=directed_edges,
    )
