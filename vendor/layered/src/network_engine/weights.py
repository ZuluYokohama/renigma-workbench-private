"""Every value as a weight on a declared or observed range.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import numpy as np

from .errors import SchemaError


def screen(x, spec) -> dict:
    """Flag raw values against a ChannelSpec's physical bounds without raising."""
    x = np.asarray(x, float)
    v = spec._bounded_values(x)
    tol = spec._tols()
    below = (v < spec.lo - tol) if spec.lo is not None else np.zeros(v.shape, bool)
    above = (v > spec.hi + tol) if spec.hi is not None else np.zeros(v.shape, bool)
    return {"below": below, "above": above, "outside": below | above, "n_outside": int((below | above).sum())}


def physical_weights(x, spec) -> np.ndarray:
    if spec.lo is None or spec.hi is None:
        raise SchemaError(f"{spec.name}: physical basis needs declared lo and hi")
    return (spec._bounded_values(np.asarray(x, float)) - spec.lo) / (spec.hi - spec.lo)


def observed_weights(x, expanding: bool = True) -> dict:
    """Observed-range weights. expanding=True: range = min/max of samples 0..k (dynamic,
    causal); the first samples, where the range is zero, get weight NaN."""
    x = np.asarray(x, float)
    if expanding:
        lo = np.minimum.accumulate(x, axis=0); hi = np.maximum.accumulate(x, axis=0)
    else:
        lo = np.broadcast_to(x.min(axis=0), x.shape); hi = np.broadcast_to(x.max(axis=0), x.shape)
    span = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(span > 0, (x - lo) / np.where(span > 0, span, 1), np.nan)
    return {"w": w, "lo": lo, "hi": hi, "span": span}


def stream_weights(stream, basis: dict) -> dict:
    """basis: channel -> 'physical' | 'observed'. Returns per-channel weights and the
    per-tuple mean weight (mean over all components of the listed channels)."""
    out, cols = {}, []
    for ch, b in basis.items():
        spec = stream.spec(ch)
        if b == "physical":
            w = physical_weights(stream.data[ch], spec)
        elif b == "observed":
            w = observed_weights(np.asarray(stream.data[ch], float))["w"]
        else:
            raise SchemaError(f"{ch}: basis must be 'physical' or 'observed'")
        out[ch] = {"basis": b, "w": w}
        cols.append(np.asarray(w, float).reshape(stream.n, -1))
    out["__tuple_mean__"] = np.nanmean(np.concatenate(cols, 1), axis=1) if cols else np.zeros(stream.n)
    return out


def relation_node_weights(u, v, tuple_weight) -> np.ndarray:
    """Relation-node weight = mean of its two endpoint tuples' weights (modeling choice)."""
    tw = np.asarray(tuple_weight, float)
    return 0.5 * (tw[np.asarray(u)] + tw[np.asarray(v)])
