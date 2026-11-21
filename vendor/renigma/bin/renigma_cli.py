#!/usr/bin/env python3
"""
Renigma v4.2 Full-Feature CLI
Supports:
  --mode adaptive     (Run causal adaptive value-search on CSV or sample feed, supporting NaN cells)
  --mode tiers        (Run 6-Tier 2D->4D->8D->16D->32D->64D progression ablation on CSV)
  --mode orbitlock    (Execute native C11 OrbitLock v6.0 cislunar propagator probe)
  --mode veriseam     (Execute native C11 VeriSeam v3.0 paraphrase-poisoning gate probe)
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from renigma_sdk import (  # noqa: E402
    RenigmaAdaptiveEngine,
    VALUE_MODE_MAP,
    run_orbitlock_probe,
    run_veriseam_probe,
)


def parse_float_or_nan(val: str) -> float:
    s = val.strip()
    if not s or s.lower() in ("nan", "na", "null", "none"):
        return float("nan")
    return float(s)


def load_csv_returns(csv_path: str):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        raw_header = next(reader)
        first_data = next(reader)
        start_col = 0
        try:
            parse_float_or_nan(first_data[0])
        except ValueError:
            start_col = 1
        headers = raw_header[start_col:]
        rows.append([parse_float_or_nan(x) for x in first_data[start_col:]])
        for line in reader:
            if not line:
                continue
            rows.append([parse_float_or_nan(x) for x in line[start_col:]])
    return headers, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Renigma v4.2 Unified C11 CLI")
    parser.add_argument("--mode", default="adaptive", choices=["adaptive", "tiers", "orbitlock", "veriseam"])
    parser.add_argument("--csv", type=str, default=str(ROOT / "data" / "sample_26stream_regime.csv"))
    parser.add_argument("--objective", type=str, default="sharpe_calmar", choices=list(VALUE_MODE_MAP.keys()))
    parser.add_argument("--tier", type=int, default=6, choices=[1, 2, 3, 4, 5, 6])
    args = parser.parse_args()

    if args.mode == "orbitlock":
        print(json.dumps(run_orbitlock_probe(3600.0), indent=2))
        return
    if args.mode == "veriseam":
        print(json.dumps({
            "poisoned_3doc_paraphrase": run_veriseam_probe(True),
            "clean_4stream_consensus": run_veriseam_probe(False),
        }, indent=2))
        return

    headers, rows = load_csv_returns(args.csv)
    n_streams = len(rows[0])

    if args.mode == "tiers":
        ladder = {}
        for tr in range(1, 7):
            eng = RenigmaAdaptiveEngine(n_streams, min(6, n_streams), objective=args.objective, coupling_tier=tr)
            r = eng.run_walkforward(rows)
            ladder[f"tier_{tr}"] = {
                "final_index": r["final_index"],
                "total_return_pct": r["total_return_pct"],
                "annualized_sharpe": r["annualized_sharpe"],
                "max_drawdown_pct": r["max_drawdown_pct"],
                "receipt_hex": r["receipt_hex"],
            }
        print(json.dumps({"csv": args.csv, "objective": args.objective, "six_tier_ladder": ladder}, indent=2))
        return

    eng = RenigmaAdaptiveEngine(n_streams, min(6, n_streams), objective=args.objective, coupling_tier=args.tier)
    res = eng.run_walkforward(rows, include_heatmap=False)
    res["streams"] = headers
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
