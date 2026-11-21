#!/usr/bin/env python3
"""
Renigma v4.3 Live & Historical Ingestion Daemon
Pulls open-source historical/live feeds (`open_meteo_iso`, `fred_macro`, `eia_v2_rto`,
or `yfinance` tickers if installed), pipes them through the zero-heap C11 `librenigma_v4.so`
adaptive value-search engine, and optionally exports CSV or POSTs to the local GUI Studio.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from renigma_sdk import RenigmaAdaptiveEngine, VALUE_MODE_MAP  # noqa: E402
from renigma_connectors import (  # noqa: E402
    CONNECTOR_REGISTRY,
    fetch_eia_rto_demand,
    fetch_fred_macro_matrix,
    fetch_open_meteo_iso_matrix,
)


def pull_yfinance_tickers(tickers: list[str], period: str = "1y", interval: str = "1wk") -> dict:
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install yfinance (`pip install yfinance`) for Yahoo Finance pulls.") from exc

    df = yf.download(tickers, period=period, interval=interval, auto_adjust=True, progress=False)["Close"]
    df_ret = df.pct_change().iloc[1:]
    headers = list(df_ret.columns)
    rows = df_ret.to_numpy().tolist()
    return {
        "source": f"yfinance_{period}_{interval}",
        "headers": headers,
        "timestamps": [str(idx)[:10] for idx in df_ret.index],
        "sector_map": [i % 6 for i in range(len(headers))],
        "role_sign": [1.0 if i < len(headers) // 2 else -1.0 for i in range(len(headers))],
        "returns": rows,
    }


def save_feed_csv(feed: dict, out_csv: Path) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"] + list(feed["headers"]))
        for idx, row in enumerate(feed["returns"]):
            ts = feed["timestamps"][idx] if idx < len(feed["timestamps"]) else f"T{idx+1}"
            w.writerow([ts] + row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Renigma v4.3 Open-Source & Live Ingestion Runner")
    parser.add_argument(
        "--source",
        default="list",
        choices=["list", "open_meteo_iso", "fred_macro", "eia_v2_rto", "yfinance"],
        help="Open-source feed connector to run (use 'list' to inspect registry)",
    )
    parser.add_argument("--tickers", default="GEV,ETN,TSM,ASML,NVDA,META,MSFT,GOOGL,CEG,VST,SPY,HYG")
    parser.add_argument("--objective", default="sharpe_calmar", choices=list(VALUE_MODE_MAP.keys()))
    parser.add_argument("--save-csv", default=None, help="Optional output CSV path for Studio upload")
    args = parser.parse_args()

    if args.source == "list":
        print(json.dumps(CONNECTOR_REGISTRY, indent=2))
        return

    if args.source == "open_meteo_iso":
        feed = fetch_open_meteo_iso_matrix()
    elif args.source == "fred_macro":
        feed = fetch_fred_macro_matrix()
    elif args.source == "eia_v2_rto":
        feed = fetch_eia_rto_demand()
    else:
        t_list = [t.strip() for t in args.tickers.split(",") if t.strip()]
        feed = pull_yfinance_tickers(t_list)

    if args.save_csv:
        save_feed_csv(feed, Path(args.save_csv))

    n_streams = len(feed["headers"])
    eng = RenigmaAdaptiveEngine(
        n_streams=n_streams,
        n_sectors=min(6, n_streams),
        sector_map=feed["sector_map"],
        role_sign=feed["role_sign"],
        objective=args.objective,
        coupling_tier=6,
    )
    res = eng.run_walkforward(feed["returns"])
    res["feed_source"] = feed["source"]
    res["streams"] = feed["headers"]
    res["periods_evaluated"] = len(feed["returns"])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
