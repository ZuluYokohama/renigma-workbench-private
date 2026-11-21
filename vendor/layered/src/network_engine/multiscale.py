"""How each channel's variability behaves across scales, and how that ties to the network.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import numpy as np

from .dynamics import windows, regime_changes

SCALES = (2, 4, 8, 16, 32, 64)


def haar_variance(x, scales=SCALES) -> np.ndarray:
    x = np.asarray(x, float)
    c = np.r_[0.0, np.cumsum(x)]
    V = []
    for L in scales:
        n = (len(x) // (2 * L)) * 2 * L
        if n == 0:
            V.append(np.nan); continue
        s = c[np.arange(0, n + 1, L)]
        m = np.diff(s) / L                     # block means
        d = m[1::2] - m[0::2]                  # non-overlapping Haar differences
        V.append(d.var() if len(d) > 1 else np.nan)
    return np.array(V)


def haar_exponent(x, scales=SCALES) -> float:
    V = haar_variance(x, scales)
    ok = np.isfinite(V) & (V > 0)
    return float(np.polyfit(np.log2(np.array(scales)[ok]), np.log2(V[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")


def variance_scale_series(stream, channel, width, step, scales=SCALES, delta_min=0.5) -> dict:
    t = stream.t * stream.time_unit.scale
    tr = t - t[0]
    x = np.asarray(stream.data[channel], float)
    W = windows(tr, width, step)
    a, V, mid = [], [], []
    for (t0, t1) in W:
        k = (tr >= t0) & (tr < t1)
        V.append(haar_variance(x[k], scales)); a.append(haar_exponent(x[k], scales)); mid.append((t0 + t1) / 2)
    a, mid = np.array(a), np.array(mid)
    return {"channel": channel, "scales_samples": list(scales), "validity_windows_rel_s": W, "t_mid_rel_s": mid.tolist(),
            "alpha": a.tolist(), "haar_variance": np.array(V).tolist(),
            "regime": regime_changes(a, mid, int(np.ceil(width / step)), delta_min=delta_min)}


def variance_scale_network(series: list) -> dict:
    """Nodes (channel, scale); edges: adjacent scale slopes and correlations
    between channels on the same scale and aligned validity windows."""
    nodes = [(s["channel"], scale) for s in series for scale in s["scales_samples"]]
    log_variances = []
    edges = []
    for item in series:
        name = item["channel"]
        scales = item["scales_samples"]
        values = np.asarray(item["haar_variance"], dtype=float)
        if values.size == 0:
            values = np.empty((0, len(scales)))
        support = np.isfinite(values) & (values > 0)
        # Zero is a valid variance, but its logarithm has no finite value.
        logs = np.log2(values, out=np.full_like(values, np.nan), where=support)
        log_variances.append(logs)
        for j, (left_scale, right_scale) in enumerate(zip(scales, scales[1:])):
            slope = (logs[:, j + 1] - logs[:, j]) / (np.log2(right_scale) - np.log2(left_scale))
            valid = np.isfinite(slope)
            edges.append({"a": (name, left_scale), "b": (name, right_scale), "kind": "scale",
                          "slope_mean": float(slope[valid].mean()) if valid.any() else float("nan"),
                          "slope_series": slope.tolist()})
    for i, first in enumerate(series):
        for k in range(i + 1, len(series)):
            second = series[k]
            first_logs, second_logs = log_variances[i], log_variances[k]
            if len(first_logs) < 2 or len(first_logs) != len(second_logs):
                continue
            if first.get("validity_windows_rel_s") != second.get("validity_windows_rel_s"):
                continue
            second_scales = {scale: col for col, scale in enumerate(second["scales_samples"])}
            for col, scale in enumerate(first["scales_samples"]):
                if scale not in second_scales:
                    continue
                x = first_logs[:, col]
                y = second_logs[:, second_scales[scale]]
                if np.isfinite(x).all() and np.isfinite(y).all() and x.std() > 0 and y.std() > 0:
                    edges.append({"a": (first["channel"], scale), "b": (second["channel"], scale), "kind": "cross",
                                  "corr": float(np.corrcoef(x, y)[0, 1])})
    return {"nodes": nodes, "edges": edges}


def couple(scale_series: dict, relation_series: dict, tol_s: float = 30.0) -> dict:
    """Pre-registered comparison: regime-change alignment of alpha(t) vs a relation's F(t),
    plus (exploratory) the correlation of the two series over common windows."""
    ca = [c["t_rel"] for c in scale_series["regime"]["changes"]]
    cf = [c["t_rel"] for c in relation_series["regime"]["changes"]]
    if ca and cf:
        gap = min(abs(a - b) for a in ca for b in cf)
        cls = "aligned" if gap <= tol_s else "not_aligned"
    elif ca or cf:
        gap, cls = None, "not_aligned"
    else:
        gap, cls = None, "no_change_either"
    a, f = np.array(scale_series["alpha"]), np.array(relation_series["F"])
    n = min(len(a), len(f))
    r = float(np.corrcoef(a[:n], f[:n])[0, 1]) if n > 2 and a[:n].std() > 0 and f[:n].std() > 0 else float("nan")
    return {"classification": cls, "scale_changes_t": ca, "relation_changes_t": cf, "nearest_gap_s": gap,
            "series_corr_exploratory": r}
