"""Headless device compute/memory block allocator, policy sub-env spawner, and universe matriculator.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import numpy as np

from .errors import SchemaError
from .markov_ito_projection import (
    discrete_ito_price_structure_band,
    discrete_to_global_projection,
    horizon_visibility_graph,
    nekrasov_vs_markov_dependency_proof,
)
from .slicing.blocks import ALIGN
from .slicing.detect import Multipliers, detect as slice_detect

DEFAULT_UNIVERSE: tuple[str, ...] = ("NVDA", "MSFT", "AAPL", "AMD", "META", "GOOGL", "AMZN", "TSLA", "SPY", "QQQ")
POLICY_GRID: tuple[dict[str, object], ...] = (
    {"policy_id": "POL_SUBCRITICAL_BAND", "window_samples": 16, "step_frac": 0.25, "weight_basis": "observed", "mult": (3.0, 2.0, 2.0)},
    {"policy_id": "POL_CRITICAL_HARVEST", "window_samples": 24, "step_frac": 0.25, "weight_basis": "physical", "mult": (2.5, 1.8, 1.8)},
    {"policy_id": "POL_SUPERCRITICAL_GUARD", "window_samples": 12, "step_frac": 0.125, "weight_basis": "observed", "mult": (2.0, 1.5, 1.5)},
    {"policy_id": "POL_MANIFOLD_ARBITRAGE", "window_samples": 32, "step_frac": 0.25, "weight_basis": "auto", "mult": (3.5, 2.2, 2.0)},
)


@dataclass(frozen=True)
class SubEnvAllocation:
    """Isolated policy-mapped sub-environment descriptor and 64-byte arena block slice."""
    subenv_id: str
    policy_id: str
    assigned_tickers: tuple[str, ...]
    arena_offset_bytes: int
    arena_length_bytes: int
    window_samples: int
    weight_basis: str

    def to_json(self) -> dict[str, object]:
        return {
            "subenv_id": self.subenv_id, "policy_id": self.policy_id,
            "assigned_tickers": list(self.assigned_tickers),
            "arena_offset_bytes": self.arena_offset_bytes,
            "arena_length_bytes": self.arena_length_bytes,
            "window_samples": self.window_samples,
            "weight_basis": self.weight_basis,
        }


class BlockArena:
    """Preallocated 64-byte aligned memory arena for headless sub-environment block allocation."""

    def __init__(self, total_blocks: int = 64, block_bytes: int = 4096) -> None:
        if total_blocks < 4 or block_bytes % ALIGN != 0:
            raise SchemaError("BlockArena needs >= 4 blocks and block_bytes divisible by 64")
        self.total_blocks = int(total_blocks)
        self.block_bytes = int(block_bytes)
        self.capacity_bytes = self.total_blocks * self.block_bytes
        self._buf = bytearray(self.capacity_bytes)
        self._next_block = 0
        self.allocations: list[SubEnvAllocation] = []

    def allocate_subenv(
        self, subenv_id: str, policy: dict[str, object], tickers: tuple[str, ...], n_blocks: int = 2
    ) -> SubEnvAllocation:
        """Carve out a 64-byte aligned arena region and bind a policy sub-environment."""
        if n_blocks < 1 or self._next_block + n_blocks > self.total_blocks:
            raise SchemaError("BlockArena capacity exceeded")
        off = self._next_block * self.block_bytes
        length = n_blocks * self.block_bytes
        self._next_block += n_blocks
        alloc = SubEnvAllocation(
            subenv_id=subenv_id,
            policy_id=str(policy["policy_id"]),
            assigned_tickers=tickers,
            arena_offset_bytes=off,
            arena_length_bytes=length,
            window_samples=int(str(policy["window_samples"])),
            weight_basis=str(policy["weight_basis"]),
        )
        self.allocations.append(alloc)
        return alloc

    def write_f64_into_slice(self, alloc: SubEnvAllocation, arr: np.ndarray) -> int:
        """Write float64 array into the sub-environment's preallocated 64-byte aligned slice."""
        raw = np.ascontiguousarray(arr, dtype=np.float64).tobytes()
        if len(raw) > alloc.arena_length_bytes:
            raise SchemaError("array exceeds subenv arena block allocation")
        off = alloc.arena_offset_bytes
        self._buf[off : off + len(raw)] = raw
        return len(raw)


def probe_device_resources() -> dict[str, object]:
    """Probe local container CPU core count and alignment parameters."""
    cores = os.cpu_count() or 1
    return {
        "cpu_cores_available": int(cores),
        "cache_line_align_bytes": ALIGN,
        "execution_mode": "headless_container_kernel",
    }


def _evaluate_ticker_node(
    ticker: str, t: np.ndarray, px: np.ndarray, flow: np.ndarray
) -> dict[str, object]:
    """Search across POLICY_GRID for optimal parameter/window alignment and price-band status."""
    best_pol = POLICY_GRID[0]
    best_score = -1e9
    for pol in POLICY_GRID:
        m_tup = pol["mult"]
        mult = Multipliers(float(m_tup[0]), float(m_tup[1]), float(m_tup[2]))  # type: ignore[index]
        sl = slice_detect(t, px, flow, mult=mult)
        n_chg = len(sl.changes.get("relation", [])) + len(sl.changes.get("scale", []))
        stability = 1.0 / (1.0 + 0.25 * float(n_chg))
        if stability > best_score:
            best_score = stability
            best_pol = pol
    strike = round(float(px[-1]) * 1.02, 2)
    quoted_opt = float(px[-1]) * 0.032
    band = discrete_ito_price_structure_band(px, strike=strike, tau_yr=21.0 / 252.0, quoted_option_px=quoted_opt)
    mk = nekrasov_vs_markov_dependency_proof(px, n_states=3)
    hvg = horizon_visibility_graph(px)
    return {
        "ticker": ticker,
        "selected_policy": best_pol["policy_id"],
        "selected_window_samples": best_pol["window_samples"],
        "selected_weight_basis": best_pol["weight_basis"],
        "structural_stability_score": best_score,
        "price_band_verdict": band.to_json(),
        "markov_stationary_up_prob": float(mk["perron_frobenius_stationary"][2]),
        "markov_mixing_gap": float(mk["spectral_mixing_gap"]),
        "hvg_mean_ricci_curvature": float(hvg["mean_ricci_curvature"]),
    }


def matriculate_equity_universe(
    tickers: tuple[str, ...] = DEFAULT_UNIVERSE, n_samples: int = 64, seed: int = 77
) -> dict[str, object]:
    """Allocate sub-env blocks and evaluate an array of equities matriculating on the graph."""
    if not tickers or len(tickers) > 32 or n_samples < 24:
        raise SchemaError("invalid tickers or n_samples for matriculate_equity_universe")
    dev = probe_device_resources()
    arena = BlockArena(total_blocks=max(32, len(tickers) * 4), block_bytes=4096)
    t = np.arange(n_samples, dtype=np.float64) * 3600.0
    ret_cols: list[np.ndarray] = []
    node_reports: list[dict[str, object]] = []
    subenvs: list[dict[str, object]] = []
    for idx, tkr in enumerate(tickers):
        rng = np.random.default_rng(seed + idx * 53 + ord(tkr[0]))
        drift = 0.0018 if idx % 2 == 0 else -0.0009
        ret = drift + 0.012 * np.sin(np.linspace(0, 3.0 * np.pi, n_samples) + idx * 0.4) + rng.normal(0.0, 0.007, n_samples)
        px = (120.0 + idx * 35.0) * np.exp(np.cumsum(ret))
        flow = np.gradient(px) * 1.5 + rng.normal(0.0, 0.4, n_samples)
        ret_cols.append(ret)
        rep = _evaluate_ticker_node(tkr, t, px, flow)
        pol_obj = next(p for p in POLICY_GRID if p["policy_id"] == rep["selected_policy"])
        alloc = arena.allocate_subenv(f"subenv_{idx:02d}_{tkr}", pol_obj, (tkr,), n_blocks=2)
        bytes_written = arena.write_f64_into_slice(alloc, np.column_stack([t, px, flow]))
        subenvs.append(alloc.to_json() | {"bytes_committed": bytes_written})
        node_reports.append(rep)
    ret_mat = np.column_stack(ret_cols)
    global_proj = discrete_to_global_projection(ret_mat, list(tickers))
    in_band_tickers = [r["ticker"] for r in node_reports if bool(r["price_band_verdict"]["spot_in_band"])]  # type: ignore[index]
    return {
        "device_resources": dev,
        "arena_capacity_bytes": arena.capacity_bytes,
        "arena_allocated_bytes": arena._next_block * arena.block_bytes,
        "spawned_subenvs": subenvs,
        "global_markov_projection": global_proj,
        "tickers_inside_provable_band": in_band_tickers,
        "matriculated_nodes": node_reports,
    }
