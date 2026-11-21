"""SYNTHETIC example 1 (fixed seed, no real data): an alternate index that advances, pauses, backs up and re-advances.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from network_engine import ChannelSpec, Stream, SelectedIndex, RelationGraph, parse  # noqa: E402

# (duration_s, kind, rate in index-units per s); kind: +1 increasing, 0 flat, -1 decreasing
PLAN = [(60, 1, 0.20), (25, 0, 0.0), (80, 1, 0.15), (20, -1, 0.40), (40, 1, 0.30),
        (15, 0, 0.0), (30, 1, 0.25), (10, -1, 0.10), (50, 1, 0.20)]


def make(seed: int = 7):
    rng = np.random.default_rng(seed)
    t_list, s_list, labels = [0.0], [100.0], []
    for dur, kind, rate in PLAN:
        t_end = t_list[-1] + dur
        while True:
            dt = rng.uniform(0.5, 1.5)            # irregular sampling
            if t_list[-1] + dt > t_end:
                break
            t_list.append(t_list[-1] + dt)
            s_list.append(s_list[-1] if kind == 0 else s_list[-1] + kind * rate * dt)
            labels.append(kind)
    t, s = np.array(t_list), np.array(s_list)
    y = 50 + 10 * np.sin(t / 30.0)                  # an accompanying bounded channel
    st = Stream("series", "clock0", t,
                (ChannelSpec("s", parse("m"), description="selected index (SYNTHETIC)"),
                 ChannelSpec("y", parse("1"), lo=0.0, hi=100.0, description="accompanying channel (SYNTHETIC)")),
                {"s": s, "y": y}, meta={"SYNTHETIC": True, "seed": seed})
    return st, np.array(labels)


def main():
    st, truth = make()
    si = SelectedIndex(st, "s", direction=1)
    spans = si.segment()
    g = RelationGraph({st.name: st})
    g.time_adjacency("series", ["y"])
    g.selected_index(si, sigma=1.0)
    rep = g.report()
    print(f"SYNTHETIC: n={st.n}, spans={len(spans)}")
    for sp in spans:
        print(f"  span {sp.id}: {sp.kind:<10} valid={sp.valid!s:<5} reason={sp.reason:<8} revisit={sp.revisit!s:<5} "
              f"t=[{sp.t_range[0]:.1f},{sp.t_range[1]:.1f}] s=[{sp.s_range[0]:.2f},{sp.s_range[1]:.2f}]")
    q = np.linspace(105, 120, 4)
    for r in si.reindex(q, ["y"]):
        print(f"  reindex span {r['span']} revisit={r['revisit']}: s={np.round(r['s'], 2)} t={np.round(r['t'], 2)}")
    print("  relational consistency:", {k: (v['energy'], v['edges_nonzero']) for k, v in rep["relations"].items()})
    out = os.path.join(os.path.dirname(__file__), "selected_index_instance.json")
    with open(out, "w") as f:
        json.dump({"streams": [st.to_json()], "selected_indices": [{"stream": "series", "channel": "s", "direction": 1, "flat_tol": 0.0}]}, f)
    print("  wrote", out)


if __name__ == "__main__":
    main()
