"""Build the viewer demo from SYNTHETIC example data only (made up, clearly labelled).

    python -m network_engine.viewer.demo OUTPUT_FOLDER

Writes one result folder per example plus OUTPUT_FOLDER/viewer.html.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from network_engine.kernel import run
from network_engine.examples import selected_index_synthetic as EX1, nine_axis_synthetic as EX2
import network_engine.kernel.plugins.nine_axis_maps  # noqa: F401  (registers the nine-axis maps)
from network_engine.viewer import build_html


def example_guide():
    st, _ = EX1.make()
    spec = {"selected_indices": [{"stream": "series", "channel": "s", "direction": 1}],
            "relations": [{"type": "time_adjacency", "stream": "series", "channels": ["y"]},
                          {"type": "selected_index", "index": 0, "sigma": 1.0}]}
    clock = {"primary_index": {"kind": "clock"}, "relation_types": ["time_adjacency", "selected_index", "interval"]}
    guide = {"preset": "index_default", "windows": {"basis": "declared", "width": 2.0, "step": 0.5, "interval_window": 0.6}}
    return [("SYNTHETIC · example 1 · guided series (by time)", [st], spec, clock),
            ("SYNTHETIC · example 1 · guided series (by guide position)", [st], spec, guide)]


def example_nine_axis():
    st, _ = EX2.make()
    B = EX2.BIND
    d1, d5 = float(np.deg2rad(1.0)), float(np.deg2rad(5.0))
    spec = {"derived_streams": [{"map": "complementary_fusion", "src": "unit0", "out": "fused", "binding": B},
                                {"map": "gyro_only", "src": "unit0", "out": "rate_path", "binding": B},
                                {"map": "reference_only", "src": "unit0", "out": "reference_path", "binding": {"f": "a", "m": "b"}}],
            "relations": [{"type": "derived", "src": "unit0", "dst": "fused", "map": "complementary_fusion", "binding": B, "sigma": {"q": d1}},
                          {"type": "time_adjacency", "stream": "fused", "channels": ["q"], "sigma": {"q": d1}},
                          {"type": "equal_time", "a": "rate_path", "b": "reference_path", "pairs": [["q", "q"]], "sigma": {"q": d5}}],
            "event_relations": [{"a": "s", "b": "s", "window": 0.05}, {"a": "x", "b": "x", "window": 10.0},
                                {"a": "sat", "b": "s", "window": 0.05, "mode": "symmetric"}],
            "mode": {"events": [{"id": "s", "stream": "unit0", "kind": "samples", "channels": ["w"]},
                                {"id": "sat", "stream": "unit0", "kind": "saturation", "channel": "w"},
                                {"id": "x", "stream": "unit0", "kind": "crossings", "channel": "w", "component": 0, "level": 0.0, "direction": "up"}],
                     "windows": {"basis": "declared", "width": 5.0, "step": 1.0, "interval_window": 0.05}}}
    return [("SYNTHETIC · example 2 · nine-axis motion sensor", [st], spec, None)]


def example_gaps_and_switch():
    """Made-up 60 s record: a channel only valid while the guide rises, one only valid in a state, and a gain switch at 30 s."""
    rng = np.random.default_rng(7)
    t = np.round(np.arange(0.0, 60.0, 0.1), 10)
    n = len(t)
    s = np.array([v if v < 15 else (15.0 if v < 25 else (15.0 - (v - 25) if v < 40 else (v - 40))) for v in t])
    rising = np.zeros(n, bool)
    rising[1:] = np.diff(s) > 0
    y = np.where(rising, np.sin(t), np.nan)
    state = np.where((t < 20) | (t >= 35), 1.0, 0.0)
    z = np.where(state == 1, np.cos(t), np.nan)
    x = rng.normal(size=n)
    w = np.where(t < 30, 1.0, 2.5) * x + 0.05 * rng.normal(size=n)
    data = {"g": {"t": t, "s": s, "y": y, "state": state, "z": z, "x": x, "w": w}}
    spec = {"streams": [{"name": "g", "clock": "c", "channels": [{"name": c, "unit": u} for c, u in
                         [("s", "m"), ("y", "1"), ("state", "1"), ("z", "1"), ("x", "1"), ("w", "1")]]}],
            "selected_indices": [{"stream": "g", "channel": "s", "direction": 1}],
            "availability": [{"stream": "g", "channel": "y", "when": {"index": "increasing"}},
                             {"stream": "g", "channel": "z", "when": {"channel": "state", "op": "==", "value": 1}}],
            "relations": [{"type": "time_adjacency", "stream": "g", "channels": ["y"], "sigma": {"y": 1.0}},
                          {"type": "time_adjacency", "stream": "g", "channels": ["z"], "sigma": {"z": 1.0}},
                          {"type": "dynamic_linear", "stream": "g", "src": "x", "dst": "w", "sigma": 0.1},
                          {"type": "time_adjacency", "stream": "g", "channels": ["x", "w"], "sigma": {"x": 1.0, "w": 1.0}}]}
    mode = {"availability_enforcement": "gate",
            "events": [{"id": "zc", "stream": "g", "kind": "crossings", "channel": "z", "level": 0.0, "direction": "up"}],
            "windows": {"basis": "declared", "width": 5.0, "step": 1.0, "interval_window": 0.5}}
    return [("SYNTHETIC · example 3 · gaps, on/off channels and a gain switch", data, spec, mode)]


def _save_inputs(d, data, spec, mode):
    """Also keep the SYNTHETIC inputs (data.npz + spec.json) so the command-line examples can rerun them."""
    from network_engine.kernel.io import save_npz, save_spec
    from network_engine.kernel.pipeline import spec_from_streams, data_from_streams
    spec = dict(spec)
    if isinstance(data, (list, tuple)):
        spec.setdefault("streams", spec_from_streams(data))
        data = data_from_streams(data)
    if isinstance(mode, dict):
        spec["mode"] = mode
    save_npz(os.path.join(d, "data.npz"), data)
    save_spec(os.path.join(d, "spec.json"), spec)


def build(out_root: str) -> str:
    out_root = os.path.abspath(out_root)
    outs, labels = [], []
    for k, (label, data, spec, mode) in enumerate(example_guide() + example_nine_axis() + example_gaps_and_switch(), 1):
        d = os.path.join(out_root, f"run{k}")
        r = run(data, spec, mode)
        r.save(d)
        _save_inputs(d, data, spec, mode)
        r.save_involvement(d, label)
        outs.append(d)
        labels.append(label)
    return build_html(outs, os.path.join(out_root, "viewer.html"), labels)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m network_engine.viewer.demo OUTPUT_FOLDER")
    print("viewer ->", build(sys.argv[1]))
