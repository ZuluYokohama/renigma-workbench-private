"""
RENIGMA v4.3 Open-Source Historical & Live Stream Connectors
Adapts public REST, bulk CSV/JSON, and WebSocket streams into aligned, causal
multi-stream return/delta matrices for `librenigma_v4.so` (preserving non-imputed NaNs
whenever an asynchronous feed has not ticked yet).

Supported Open-Source & Free-Tier Feeds:
  1. Open-Meteo (Zero-Key Historical & Live 6-ISO Power Hub Weather/Thermal Load)
  2. FRED API v2 / Series Observations (Macro, Treasury Yields, SOFR, HY OAS)
  3. U.S. EIA Open Data API v2 (Hourly RTO Electricity Demand, Generation & NatGas)
  4. Yahoo Finance / `yfinance` (Equities, Sector ETFs, VIX/VVIX, Commodity Futures)
  5. SEC EDGAR XBRL CompanyFacts (`data.sec.gov`, Zero-Key with User-Agent header)
  6. GridStatus (`gridstatus` OSS Python package: ERCOT, PJM, CAISO, MISO, NYISO LMPs)
  7. AISStream.io (`wss://stream.aisstream.io/v0/stream` Suez/Panama/Hormuz vessel queues)
  8. RIPE RIS Live (`wss://ris-live.ripe.net/v1/ws/` Zero-Key live global BGP announcements)
  9. NASA JPL Horizons (`ssd.jpl.nasa.gov/api/horizons.api`) & CelesTrak GP JSON (6-digit NORAD)
 10. OpenRouter (`openrouter.ai/api/v1`) & local `llama.cpp` multi-model streams -> VeriSeam Gate
"""

from __future__ import annotations
import json
import math
import os
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple


# Six major North American ISO / hyperscale data-center power hubs
ISO_POWER_HUBS = [
    {"code": "PJM_Ashburn",   "lat": 39.0438, "lon": -77.4874, "sector": 2, "role":  1.0},
    {"code": "ERCOT_Houston", "lat": 29.7604, "lon": -95.3698, "sector": 2, "role":  1.0},
    {"code": "CAISO_SanJose", "lat": 37.3382, "lon": -121.8863,"sector": 1, "role": -1.0},
    {"code": "MISO_Chicago",  "lat": 41.8781, "lon": -87.6298, "sector": 3, "role": -1.0},
    {"code": "NYISO_NYC",     "lat": 40.7128, "lon": -74.0060, "sector": 5, "role": -1.0},
    {"code": "SPP_OKC",       "lat": 35.4676, "lon": -97.5164, "sector": 0, "role":  1.0},
]


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> object:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "RenigmaEngine/4.3 (research@example.com)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def series_to_causal_changes(values: Sequence[float], relative: bool = True) -> List[float]:
    """
    Converts a raw price/yield/load series into causal step-over-step fractional changes
    (or scaled first differences when values cross zero), preserving non-imputed NaNs.
    """
    out: List[float] = []
    for t in range(1, len(values)):
        prev_v = values[t - 1]
        cur_v  = values[t]
        if prev_v is None or cur_v is None or not (math.isfinite(prev_v) and math.isfinite(cur_v)):
            out.append(float("nan"))
        elif relative and abs(prev_v) > 1e-6 and prev_v > 0 and cur_v > 0:
            out.append((cur_v - prev_v) / prev_v)
        else:
            out.append((cur_v - prev_v) * 0.01)
    return out


def fetch_open_meteo_iso_matrix(past_days: int = 5, forecast_days: int = 2) -> Dict[str, object]:
    """
    Zero-key live & historical hourly grid-weather stressor pull from Open-Meteo across 6 US ISOs.
    Builds 12 coupled streams (Cooling/Heating Thermal Stress + Wind Generation Proxy per ISO).
    """
    lats = ",".join(str(h["lat"]) for h in ISO_POWER_HUBS)
    lons = ",".join(str(h["lon"]) for h in ISO_POWER_HUBS)
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        "&hourly=temperature_2m,wind_speed_10m"
        f"&past_days={int(past_days)}&forecast_days={int(forecast_days)}"
    )
    payload = _http_get_json(url)
    locations = payload if isinstance(payload, list) else [payload]

    headers: List[str] = []
    sector_map: List[int] = []
    role_sign: List[float] = []
    cols: List[List[float]] = []
    timestamps: List[str] = []

    for idx, hub in enumerate(ISO_POWER_HUBS):
        loc = locations[min(idx, len(locations) - 1)]
        hourly = loc.get("hourly", {})
        if not timestamps:
            timestamps = list(hourly.get("time", []))[1:]
        temps = [abs(float(x) - 18.0) + 5.0 if x is not None else float("nan") for x in hourly.get("temperature_2m", [])]
        winds = [float(x) + 1.0 if x is not None else float("nan") for x in hourly.get("wind_speed_10m", [])]

        headers.extend([f"{hub['code']}_ThermalLoad", f"{hub['code']}_WindGen"])
        sector_map.extend([hub["sector"], (hub["sector"] + 3) % 6])
        role_sign.extend([1.0, -1.0])
        cols.append(series_to_causal_changes(temps, relative=True))
        cols.append(series_to_causal_changes(winds, relative=True))

    n_steps = min(len(c) for c in cols)
    rows = [[cols[i][t] for i in range(len(cols))] for t in range(n_steps)]
    return {
        "source": "Open-Meteo_6_ISO_Grid_Feed",
        "headers": headers,
        "timestamps": timestamps[:n_steps],
        "sector_map": sector_map,
        "role_sign": role_sign,
        "returns": rows,
    }


def fetch_fred_macro_matrix(
    series_ids: Sequence[str] = ("DGS2", "DGS10", "SOFR", "BAMLH0A0HYM2", "VIXCLS", "DTWEXBGS"),
    api_key: Optional[str] = None,
    limit: int = 120,
) -> Dict[str, object]:
    """
    Pulls aligned daily/weekly macro & credit series from St. Louis Fed FRED API.
    Requires `FRED_API_KEY` env var or `api_key` parameter; leaves missing holidays as NaN
    so `librenigma_v4.so` dynamically contracts the graph without forward-fill bias.
    """
    key = api_key or os.environ.get("FRED_API_KEY", "")
    if not key:
        raise RuntimeError("Set FRED_API_KEY environment variable (free at fred.stlouisfed.org/docs/api/fred/).")

    by_date: Dict[str, List[float]] = {}
    for s_idx, sid in enumerate(series_ids):
        q = urllib.parse.urlencode({
            "series_id": sid,
            "api_key": key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": limit,
        })
        url = f"https://api.stlouisfed.org/fred/series/observations?{q}"
        data = _http_get_json(url)
        for obs in reversed(data.get("observations", [])):
            dt = obs["date"]
            if dt not in by_date:
                by_date[dt] = [float("nan")] * len(series_ids)
            val_str = obs.get("value", ".")
            by_date[dt][s_idx] = float(val_str) if val_str not in (".", "", None) else float("nan")

    sorted_dates = sorted(by_date.keys())
    cols = [
        series_to_causal_changes([by_date[d][i] for d in sorted_dates], relative=False)
        for i in range(len(series_ids))
    ]
    n_steps = len(sorted_dates) - 1
    rows = [[cols[i][t] for i in range(len(series_ids))] for t in range(n_steps)]
    return {
        "source": "FRED_Macro_Credit_Feed",
        "headers": list(series_ids),
        "timestamps": sorted_dates[1:],
        "sector_map": [i % 6 for i in range(len(series_ids))],
        "role_sign": [1.0 if i < 3 else -1.0 for i in range(len(series_ids))],
        "returns": rows,
    }


def fetch_eia_rto_demand(
    regions: Sequence[str] = ("PJM", "ERCO", "CISO", "MISO", "NYIS", "SWPP"),
    api_key: Optional[str] = None,
    length: int = 96,
) -> Dict[str, object]:
    """
    Pulls hourly RTO electricity demand from U.S. EIA Open Data API v2 (`electricity/rto/region-data/data`).
    Requires free `EIA_API_KEY` from eia.gov/opendata/.
    """
    key = api_key or os.environ.get("EIA_API_KEY", "")
    if not key:
        raise RuntimeError("Set EIA_API_KEY environment variable (free at eia.gov/opendata/register.php).")

    by_period: Dict[str, List[float]] = {}
    for idx, reg in enumerate(regions):
        url = (
            "https://api.eia.gov/v2/electricity/rto/region-data/data/"
            f"?api_key={urllib.parse.quote(key)}&frequency=hourly&data[0]=value"
            f"&facets[respondent][]={reg}&facets[type][]=D"
            f"&sort[0][column]=period&sort[0][direction]=desc&length={int(length)}"
        )
        res = _http_get_json(url)
        records = res.get("response", {}).get("data", [])
        for rec in reversed(records):
            per = rec["period"]
            if per not in by_period:
                by_period[per] = [float("nan")] * len(regions)
            v = rec.get("value")
            by_period[per][idx] = float(v) if v is not None else float("nan")

    periods = sorted(by_period.keys())
    cols = [
        series_to_causal_changes([by_period[p][i] for p in periods], relative=True)
        for i in range(len(regions))
    ]
    n_steps = len(periods) - 1
    return {
        "source": "EIA_v2_Hourly_RTO_Demand",
        "headers": [f"EIA_{r}_Demand" for r in regions],
        "timestamps": periods[1:],
        "sector_map": list(range(len(regions))),
        "role_sign": [1.0 if i % 2 == 0 else -1.0 for i in range(len(regions))],
        "returns": [[cols[i][t] for i in range(len(regions))] for t in range(n_steps)],
    }


def fetch_celestrak_gp_json(group: str = "stations") -> List[Dict[str, object]]:
    """
    Zero-key CelesTrak GP JSON element pull (supports 6-digit NORAD catalog numbers >= 100,000).
    """
    url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={urllib.parse.quote(group)}&FORMAT=json"
    data = _http_get_json(url)
    return data if isinstance(data, list) else []


def fetch_jpl_horizons_vectors(command: str = "301", center: str = "500@3", step_size: str = "1h") -> str:
    """
    Zero-key NASA JPL Horizons REST API state-vector pull (e.g. COMMAND='301' Moon or cislunar probe
    relative to Earth-Moon barycenter '500@3') for seeding `OrbitLock v6.0`.
    """
    q = urllib.parse.urlencode({
        "format": "json",
        "COMMAND": f"'{command}'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": f"'{center}'",
        "START_TIME": "'2026-11-20'",
        "STOP_TIME": "'2026-11-22'",
        "STEP_SIZE": f"'{step_size}'",
    })
    url = f"https://ssd.jpl.nasa.gov/api/horizons.api?{q}"
    payload = _http_get_json(url)
    return str(payload.get("result", ""))


CONNECTOR_REGISTRY = {
    "open_meteo_iso": {
        "vertical": "Climate Grid & Power Load",
        "auth": "Zero-Key (CC BY 4.0)",
        "endpoint": "https://api.open-meteo.com/v1/forecast",
    },
    "fred_macro": {
        "vertical": "Macro, Sovereign Credit & Repo",
        "auth": "Free API Key (FRED_API_KEY)",
        "endpoint": "https://api.stlouisfed.org/fred/series/observations",
    },
    "eia_v2_rto": {
        "vertical": "Power Grid & Energy Demand",
        "auth": "Free API Key (EIA_API_KEY)",
        "endpoint": "https://api.eia.gov/v2/electricity/rto/region-data/data/",
    },
    "celestrak_gp_json": {
        "vertical": "Space Custody (OrbitLock v6.0)",
        "auth": "Zero-Key JSON GP",
        "endpoint": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
    },
    "jpl_horizons": {
        "vertical": "Cislunar Ephemeris (OrbitLock v6.0)",
        "auth": "Zero-Key REST",
        "endpoint": "https://ssd.jpl.nasa.gov/api/horizons.api",
    },
}
