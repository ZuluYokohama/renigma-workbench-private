"""Headless container entry point: runs multi-ticker arena matriculation and kernel verification.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import sys

from .subenv_policy_allocator import DEFAULT_UNIVERSE, matriculate_equity_universe
from .trading_horizon import run_horizon_engine


def run_container_cycle(tickers: tuple[str, ...] = DEFAULT_UNIVERSE) -> dict[str, object]:
    """Execute one full headless device cycle: universe matriculation + lead-hub kernel run."""
    universe_res = matriculate_equity_universe(tickers=tickers, n_samples=64)
    lead_tkr = str(universe_res["global_markov_projection"]["lead_hub_ticker"])  # type: ignore[index]
    lead_kernel = run_horizon_engine(lead_tkr, horizon="1D", preset="clock_default", lock_dir="LONG", n_samples=64)
    return {
        "container_mode": "headless_device_kernel_v1",
        "lead_hub_ticker": lead_tkr,
        "lead_kernel_mode_hash": lead_kernel["mode_hash"],
        "lead_all_property_checks_hold": lead_kernel["all_property_checks_hold"],
        "universe_matriculation": universe_res,
    }


if __name__ == "__main__":
    doc = run_container_cycle()
    sys.stdout.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
