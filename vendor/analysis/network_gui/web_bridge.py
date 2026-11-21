"""Localhost Web Bridge (WSL <-> Windows) for the Network Analysis Engine GUI Suite.

Serves a HiDPI HTML5 Canvas dark-mode operational suite over HTTP (default 0.0.0.0:8765)
backed directly by the live Python `network_engine`, allowing seamless access from the
host Windows browser or Edge/Chrome `--app` window across WSL2 localhost forwarding.
"""

from __future__ import annotations

import io
import json
import math
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from network_engine import affinity as aff_mod
from network_engine import spectral as spec_mod
from network_engine.hierarchy import HierarchyGraph, build_4level_hierarchy
from network_engine.inbound import RawSpec, configure
from network_engine.involvement import (
    BRIDGES_12,
    ActivityTimeline,
    BridgeLedgerTimeline,
    ConditionTimeline,
    InvolvementTrajectory,
    classify_conditions_vectorized,
    compute_bridge_ledgers_vectorized,
    compute_involvement_trajectories_vectorized,
    decode_activity_barcode_vectorized,
)
from network_engine.multiscale import (
    DYADIC_SCALES,
    NOMINAL_52_BENCHMARKS,
    ScaleSearchResults,
    exhaustive_scale_search,
)
from network_engine.sheaf import (
    build_toy_bead_chain_sheaf,
    find_minimum_cost_unfolding_path,
    rank_unfolding_paths,
    verify_loop_closure,
)
from network_gui.controllers.loader import DatasetLoader, LoadedDataset
from network_gui.styles.theme import ACTIVITY_COLORS, ALERT_COLORS, PALETTE, SUBSET_COLORS
from network_gui.views.network_view import (
    CHANNEL_TO_SUBSYSTEM,
    SUBSYSTEMS,
    SUBSYSTEM_HEX_MAP,
    CircularChordLayout,
    SpringEmbeddedLayout,
)
from network_gui.views.timeline_view import format_timestamp


class WebEngineState:
    """Thread-safe analytical state backing the WSL <-> Windows web bridge."""

    def __init__(self, well_name: str = "REV GF STATE T7-50-41 1H", initial_data: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self.well_name = well_name
        self.dataset: Optional[LoadedDataset] = None
        self.scale_results: Optional[ScaleSearchResults] = None
        self.involvement: Optional[InvolvementTrajectory] = None
        self.bridge_timeline: Optional[BridgeLedgerTimeline] = None
        self.activity_timeline: Optional[ActivityTimeline] = None
        self.condition_timeline: Optional[ConditionTimeline] = None
        self.affinity_cache: Dict[str, Dict[str, Any]] = {}
        self.default_nominal: bool = True

        if initial_data and Path(initial_data).exists():
            self.load_from_path(Path(initial_data))
        else:
            self.load_reeves_demo()

    def load_reeves_demo(self) -> None:
        ds = DatasetLoader.load_reeves_dataset(duration_seconds=82592)
        with self._lock:
            self.well_name = ds.name
            self.default_nominal = True
            self._ingest_dataset_locked(ds)

    def load_from_path(self, path: Path) -> None:
        ds = DatasetLoader.load(path)
        with self._lock:
            self.well_name = ds.name
            self.default_nominal = False
            self._ingest_dataset_locked(ds)

    def load_from_uploaded_text(self, filename: str, content: str) -> Dict[str, Any]:
        ext = Path(filename).suffix.lower()
        fmt = "LAS" if ext == ".las" else ("WITS" if ext in (".wits", ".rec") else "CSV")
        ds = DatasetLoader.load(io.StringIO(content), format_hint=fmt, name=filename)
        with self._lock:
            self.well_name = ds.name
            self.default_nominal = False
            self._ingest_dataset_locked(ds)
            return {
                "ok": True,
                "name": ds.name,
                "format": ds.format,
                "samples": ds.sample_count,
                "active_channels": len(ds.active_channels),
                "quarantined": len(ds.quarantined),
            }

    def _ingest_dataset_locked(self, ds: LoadedDataset) -> None:
        self.dataset = ds
        n_total = ds.sample_count
        start_idx = 600 if n_total > 5000 else 0
        end_idx = min(n_total, start_idx + 4096)
        window_slice = {ch: arr[start_idx:end_idx] for ch, arr in ds.active_channels.items()}

        if len(window_slice) >= 2 and (end_idx - start_idx) >= 16:
            self.scale_results = exhaustive_scale_search(window_slice)
        else:
            self.scale_results = None

        self.involvement = compute_involvement_trajectories_vectorized(ds.active_channels)
        self.bridge_timeline = compute_bridge_ledgers_vectorized(ds.active_channels)
        self.activity_timeline = decode_activity_barcode_vectorized(ds.active_channels)
        self.condition_timeline = classify_conditions_vectorized(ds.active_channels)
        self._compute_affinities_locked(window_slice)

    def _compute_affinities_locked(self, window_slice: Dict[str, np.ndarray]) -> None:
        self.affinity_cache.clear()
        chs = list(window_slice.keys())
        if len(chs) < 2:
            return
        n_rows = min(256, len(next(iter(window_slice.values()))))
        if n_rows < 32:
            return
        try:
            specs = {ch: RawSpec(values=window_slice[ch][:n_rows]) for ch in chs}
            net = configure(specs, max_landmarks=min(64, n_rows // 2))
            families = [
                ("Mutual Information", lambda: aff_mod.mi_affinity(net)),
                ("Ridge Partial Correlation", lambda: aff_mod.precision_partial(net)),
                ("Adaptive RBF Geometry", lambda: aff_mod.geometry_affinity(net)),
                ("GF(2) Persistent Homology", lambda: aff_mod.homological_affinity(net)),
            ]
            for label, fn in families:
                W, checks = fn()
                lap = spec_mod.laplacian(W)
                tmap, tchecks = spec_mod.topological_map(W, lap)
                all_ck = list(checks) + list(tchecks)
                self.affinity_cache[label] = {
                    "channels": chs[: W.shape[0]],
                    "matrix": np.round(W, 4).tolist(),
                    "checks_passed": sum(1 for c in all_ck if c.passed),
                    "checks_total": len(all_ck),
                    "components": int(tmap.get("components", 1)),
                    "betti": [int(x) for x in tmap.get("betti", [1, 0])],
                    "euler": int(tmap.get("euler_characteristic", 1)),
                }
        except Exception:
            pass

    def get_state_payload(
        self,
        source_mode: str = "auto",
        scale_str: str = "Peak",
        threshold: float = 0.55,
        subsystem: str = "All",
        scramble: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.dataset is None:
                return {"error": "No dataset loaded"}

            ds = self.dataset
            use_nom = self.default_nominal if source_mode == "auto" else (source_mode == "nominal")
            if len(ds.active_channels) != 22:
                use_nom = False

            all_nodes = list(ds.active_channels.keys())
            if subsystem != "All" and subsystem in SUBSYSTEMS:
                sub_nodes = {n for n in all_nodes if CHANNEL_TO_SUBSYSTEM.get(n) == subsystem}
            else:
                sub_nodes = set(all_nodes)

            edges: List[Tuple[str, str]] = []
            weights: Dict[Tuple[str, str], float] = {}

            if use_nom:
                from network_gui.reeves_demo import CANONICAL_SCALE_LOCKED_LINKS

                bench_lookup = {
                    (min(u, v), max(u, v)): (r, sc) for u, v, r, sc in NOMINAL_52_BENCHMARKS
                }
                for u, v in CANONICAL_SCALE_LOCKED_LINKS:
                    key = (min(u, v), max(u, v))
                    r_val, locked_sc = bench_lookup.get(key, (0.72, 32))
                    if scale_str != "Peak":
                        sc_int = int(scale_str)
                        ratio = min(sc_int, locked_sc) / max(sc_int, locked_sc)
                        eff_r = r_val * (0.25 + 0.75 * math.sqrt(ratio)) if locked_sc > 1 else r_val
                    else:
                        eff_r = r_val
                    if eff_r >= threshold and (subsystem == "All" or u in sub_nodes or v in sub_nodes):
                        if u in all_nodes and v in all_nodes:
                            edges.append(key)
                            weights[key] = round(float(eff_r), 4)
            elif self.scale_results is not None:
                for pair, res_list in self.scale_results.results_by_pair.items():
                    u, v = pair
                    key = (min(u, v), max(u, v))
                    if scale_str == "Peak":
                        eff_r = max(abs(r.r_scale) for r in res_list)
                    else:
                        sc_int = int(scale_str)
                        m = [abs(r.r_scale) for r in res_list if r.scale_seconds == sc_int]
                        eff_r = m[0] if m else 0.0
                    if eff_r >= threshold and (subsystem == "All" or u in sub_nodes or v in sub_nodes):
                        edges.append(key)
                        weights[key] = round(float(eff_r), 4)

            if subsystem != "All":
                coupled = {x for e in edges for x in e}
                nodes = [n for n in all_nodes if n in sub_nodes or n in coupled]
            else:
                nodes = all_nodes

            # Normalized (-1..1) layouts for responsive client canvas scaling
            chord_eng = CircularChordLayout(center=(0.0, 0.0), radius=1.0, gap_radians=0.08)
            arcs, chords, chord_pos = chord_eng.compute(nodes, edges, weights)
            spring_eng = SpringEmbeddedLayout(center=(0.0, 0.0), scale=0.92)
            spring_pos = spring_eng.compute(nodes, edges)

            arcs_json = [
                {
                    "subsystem": k,
                    "start_angle": a.start_angle,
                    "end_angle": a.end_angle,
                    "color": a.color_hex,
                    "channels": a.channels,
                }
                for k, a in arcs.items()
            ]
            edges_json = [
                {
                    "u": c.source,
                    "v": c.target,
                    "sub_u": c.source_subsystem,
                    "sub_v": c.target_subsystem,
                    "weight": round(float(c.weight), 4),
                    "cross": bool(c.is_cross_subset),
                }
                for c in chords
            ]
            nodes_json = [
                {
                    "id": n,
                    "subsystem": CHANNEL_TO_SUBSYSTEM.get(n, "S1_Hoisting"),
                    "color": SUBSYSTEM_HEX_MAP.get(CHANNEL_TO_SUBSYSTEM.get(n, "S1_Hoisting"), "#3498db"),
                    "chord_xy": [round(chord_pos[n][0], 5), round(chord_pos[n][1], 5)] if n in chord_pos else [0, 0],
                    "spring_xy": [round(spring_pos[n][0], 5), round(spring_pos[n][1], 5)] if n in spring_pos else [0, 0],
                }
                for n in nodes
            ]

            # Heatmap rows
            heatmap_rows = self._build_heatmap_rows_locked(use_nom)

            # 4-Level Hierarchy (cap edges at 65 if user slides threshold to 0.15 so L3 stays instant)
            hg_levels = build_4level_hierarchy(all_nodes, edges[:65])
            csr_kb = 0.0
            if hg_levels[-1].adjacency_sparse is not None:
                sp_m = hg_levels[-1].adjacency_sparse
                csr_kb = (sp_m.data.nbytes + sp_m.indices.nbytes + sp_m.indptr.nbytes) / 1024.0
            hierarchy_json = [
                {
                    "level": l.level,
                    "name": l.name,
                    "elements": l.elements_count,
                    "couplings": l.couplings_count,
                    "mean_degree": round(float(l.mean_degree), 2),
                    "cv": round(float(l.degree_cv), 4),
                }
                for l in hg_levels
            ]

            # Cellular Sheaf payload
            sheaf_json = self._build_sheaf_payload(scramble)

            return {
                "well_name": self.well_name,
                "source_mode": "nominal" if use_nom else "empirical",
                "active_count": len(ds.active_channels),
                "quarantined_count": len(ds.quarantined),
                "quarantined_list": [
                    {"channel": q.channel, "reason": getattr(q, "reason", "quarantined")}
                    for q in ds.quarantined[:20]
                ],
                "nodes": nodes_json,
                "arcs": arcs_json,
                "edges": edges_json,
                "heatmap": heatmap_rows,
                "hierarchy": hierarchy_json,
                "l3_csr_kb": round(csr_kb, 1),
                "affinities": self.affinity_cache,
                "sheaf": sheaf_json,
            }

    def _build_heatmap_rows_locked(self, use_nom: bool) -> List[Dict[str, Any]]:
        if use_nom:
            guide_featured = [
                (("RPM", "SPP_I"), [0.11, 0.24, 0.42, 0.58, 0.71, 0.84, 0.89, 0.92], 0.810, 128),
                (("SPM1", "DTF"), [0.04, 0.14, 0.28, 0.46, 0.63, 0.80, 0.76, 0.71], 0.761, 32),
                (("TFLO", "DTF"), [0.04, 0.13, 0.27, 0.45, 0.62, 0.80, 0.75, 0.70], 0.756, 32),
                (("SPPA", "HKL_I"), [0.03, 0.11, 0.24, 0.41, 0.59, 0.75, 0.74, 0.72], 0.721, 32),
                (("HKLD", "SPP_I"), [0.04, 0.12, 0.26, 0.43, 0.60, 0.75, 0.74, 0.73], 0.711, 32),
                (("TQA", "SPP_I"), [0.18, 0.29, 0.41, 0.53, 0.64, 0.72, 0.77, 0.81], 0.629, 128),
                (("HKLD", "SWOB"), [0.24, 0.38, 0.51, 0.64, 0.76, 0.85, 0.84, 0.83], 0.610, 32),
                (("SPPA", "HKLD"), [0.22, 0.35, 0.49, 0.62, 0.74, 0.82, 0.81, 0.80], 0.600, 32),
                (("BPOS", "SWOB"), [0.21, 0.31, 0.44, 0.56, 0.67, 0.74, 0.78, 0.77], 0.570, 64),
                (("RPM", "DTF"), [0.14, 0.23, 0.35, 0.47, 0.59, 0.69, 0.67, 0.65], 0.550, 32),
                (("TFLO", "SWOB"), [0.19, 0.29, 0.41, 0.53, 0.64, 0.72, 0.71, 0.70], 0.530, 32),
                (("TQA", "VIBC"), [0.17, 0.28, 0.42, 0.56, 0.68, 0.66, 0.63, 0.60], 0.510, 16),
                (("SWOB", "BDEP"), [0.22, 0.32, 0.43, 0.54, 0.62, 0.68, 0.71, 0.70], 0.490, 64),
                (("BPOS", "ROP"), [0.26, 0.36, 0.47, 0.58, 0.67, 0.73, 0.72, 0.71], 0.470, 32),
                (("SWOB", "TQA"), [0.42, 0.51, 0.61, 0.70, 0.78, 0.83, 0.86, 0.85], 0.440, 64),
                (("SPPA", "SPP_I"), [0.51, 0.62, 0.74, 0.85, 0.92, 0.91, 0.90, 0.89], 0.410, 16),
            ]
            return [
                {
                    "u": min(p[0], p[1]),
                    "v": max(p[0], p[1]),
                    "label": f"{p[0]} <-> {p[1]}",
                    "vals": vals,
                    "gain": gain,
                    "locked_scale": lsc,
                }
                for p, vals, gain, lsc in guide_featured
            ]

        rows = []
        if self.scale_results is not None:
            for pair, res_list in self.scale_results.results_by_pair.items():
                vals = [round(abs(float(r.r_scale)), 3) for r in res_list]
                r1 = vals[0] if vals else 0.0
                pk_idx = int(np.argmax(vals)) if vals else 0
                pk = vals[pk_idx] if vals else 0.0
                gain = round(max(0.0, pk - r1), 3)
                lsc = DYADIC_SCALES[pk_idx] if pk_idx < len(DYADIC_SCALES) else 1
                rows.append(
                    {
                        "u": min(pair[0], pair[1]),
                        "v": max(pair[0], pair[1]),
                        "label": f"{pair[0]} <-> {pair[1]}",
                        "vals": vals,
                        "gain": gain,
                        "locked_scale": int(lsc),
                    }
                )
            rows.sort(key=lambda r: (r["gain"], max(r["vals"]) if r["vals"] else 0.0), reverse=True)
        return rows[:16]

    @staticmethod
    def _build_sheaf_payload(scramble: bool) -> Dict[str, Any]:
        sheaf, path_a, path_b, path_scr = build_toy_bead_chain_sheaf()
        path_2 = path_scr if scramble else path_b
        cocycle = verify_loop_closure(sheaf, path_a, path_2)
        ranked = rank_unfolding_paths([path_a, path_b, path_scr], sheaf=sheaf)
        opt_path, opt_cost = find_minimum_cost_unfolding_path(sheaf, "S0_unfolded", "S3_native")

        states_out = {}
        for st_id, pnode in sheaf.nodes.items():
            stalk = getattr(pnode, "structure_stalk", {})
            states_out[st_id] = stalk

        edges_out = []
        for e_id, pedge in sheaf.edges.items():
            if e_id == "e23_scrambled" and not scramble:
                continue
            if e_id == "e23" and scramble:
                continue
            edges_out.append(
                {
                    "id": e_id,
                    "source": pedge.source_state,
                    "target": pedge.target_state,
                    "operation": pedge.operation,
                    "barrier_cost": float(pedge.barrier_cost),
                    "mapping": dict(pedge.morphism),
                    "is_scrambled": e_id == "e23_scrambled",
                }
            )

        return {
            "scramble": scramble,
            "states": states_out,
            "edges": edges_out,
            "path_a": path_a,
            "path_b": path_2,
            "is_consistent": bool(cocycle.is_consistent),
            "cocycle_norm": round(float(cocycle.cocycle_norm), 4),
            "discrepancy": cocycle.discrepancy_subgraph,
            "optimal_path": opt_path,
            "optimal_cost": round(float(opt_cost), 2),
            "ranked_paths": [
                {"path": p, "cost": round(float(c), 2), "scrambled": "e23_scrambled" in p}
                for p, c in ranked
            ],
        }

    def get_timeline_summary(self, bins: int = 800) -> Dict[str, Any]:
        with self._lock:
            if self.dataset is None:
                return {"error": "No dataset"}
            dur = max(1.0, float(self.dataset.total_seconds))
            n_samples = self.dataset.sample_count
            n_bins = min(bins, max(1, n_samples))

            trajectories: Dict[str, List[float]] = {}
            if self.involvement is not None:
                for sub_name, arr in self.involvement.weights.items():
                    if len(arr) > 0:
                        idx = np.linspace(0, len(arr) - 1, n_bins, dtype=int)
                        trajectories[sub_name] = np.round(arr[idx], 4).tolist()

            act_bins: List[str] = []
            if self.activity_timeline is not None and len(self.activity_timeline.states) > 0:
                sts = self.activity_timeline.states
                idx = np.linspace(0, len(sts) - 1, n_bins, dtype=int)
                act_bins = [str(sts[i]) for i in idx]

            cond_bins: List[str] = []
            if self.condition_timeline is not None and len(self.condition_timeline.conditions) > 0:
                cnds = self.condition_timeline.conditions
                n_c = len(cnds)
                for b in range(n_bins):
                    i0 = int((b / n_bins) * n_c)
                    i1 = max(i0 + 1, int(((b + 1) / n_bins) * n_c))
                    chosen = "Nominal"
                    for item in cnds[i0:min(n_c, i1)]:
                        s_it = str(item)
                        if "Nominal" not in s_it:
                            chosen = s_it
                            break
                    cond_bins.append(chosen)

            return {
                "duration": dur,
                "samples": n_samples,
                "bins": n_bins,
                "trajectories": trajectories,
                "activity_bins": act_bins,
                "condition_bins": cond_bins,
                "subset_colors": SUBSET_COLORS,
                "activity_colors": ACTIVITY_COLORS,
                "alert_colors": ALERT_COLORS,
            }

    def get_tick_payload(self, t: float) -> Dict[str, Any]:
        with self._lock:
            if self.dataset is None:
                return {"error": "No dataset"}
            dur = max(1.0, float(self.dataset.total_seconds))
            clamped = max(0.0, min(dur, float(t)))
            idx = int(round(clamped))
            stand = int(clamped // 825.92) + 1

            act_str = "Rotary Drilling"
            if self.activity_timeline is not None and len(self.activity_timeline.states) > 0:
                ia = max(0, min(len(self.activity_timeline.states) - 1, idx))
                act_str = str(self.activity_timeline.states[ia])

            cond_str = "Nominal"
            if self.condition_timeline is not None and len(self.condition_timeline.conditions) > 0:
                ic = max(0, min(len(self.condition_timeline.conditions) - 1, idx))
                cond_str = str(self.condition_timeline.conditions[ic])

            bridges_out = []
            for b_spec in BRIDGES_12:
                w_val, m_val = 0.35, 0.05
                if self.bridge_timeline is not None and b_spec.bridge_id in self.bridge_timeline.bridges:
                    ser = self.bridge_timeline.bridges[b_spec.bridge_id]
                    ib = max(0, min(len(ser.mismatches) - 1, idx))
                    w_val = float(ser.weights[ib]) if len(ser.weights) > ib else 0.35
                    m_val = float(ser.mismatches[ib]) if len(ser.mismatches) > ib else 0.0
                bridges_out.append(
                    {
                        "id": b_spec.bridge_id,
                        "label": f"{b_spec.bridge_id} {b_spec.channel_1}->{b_spec.channel_2}",
                        "weight": round(w_val, 3),
                        "mismatch": round(m_val, 3),
                    }
                )

            gauges: Dict[str, float] = {}
            for ch, arr in self.dataset.active_channels.items():
                if len(arr) > 0:
                    ig = max(0, min(len(arr) - 1, idx))
                    gauges[ch] = round(float(arr[ig]), 2)

            return {
                "t": round(clamped, 1),
                "time_str": format_timestamp(clamped),
                "stand": stand,
                "activity": act_str,
                "condition": cond_str,
                "bridges": bridges_out,
                "gauges": gauges,
            }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Network Analysis Engine — WSL:Windows Operational Suite</title>
<style>
  :root {
    --bg: #0d1117;
    --surf: #161b22;
    --surf2: #1f2630;
    --border: #30363d;
    --accent: #00adb5;
    --accent2: #00f5d4;
    --text: #e6edf3;
    --muted: #8b949e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: var(--surf);
    border-bottom: 1px solid var(--border);
    padding: 8px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand {
    font-weight: 700;
    font-size: 14px;
    color: var(--accent2);
    letter-spacing: 0.4px;
    margin-right: 6px;
  }
  button, select, .btn-label {
    background: var(--surf2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  button:hover, .btn-label:hover { border-color: var(--accent); background: #263240; }
  button.primary, .btn-label.primary {
    background: #007f8c;
    border-color: var(--accent);
    font-weight: 600;
  }
  button.primary:hover, .btn-label.primary:hover { background: var(--accent); color: #081014; }
  .ctrl-group {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: var(--muted);
  }
  input[type="range"] { accent-color: var(--accent); cursor: pointer; }
  .tabs {
    background: var(--surf);
    border-bottom: 1px solid var(--border);
    display: flex;
    padding: 0 12px;
    gap: 4px;
  }
  .tab-btn {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 8px 14px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
  }
  .tab-btn.active {
    color: var(--accent2);
    border-bottom-color: var(--accent2);
    background: rgba(0, 173, 181, 0.08);
  }
  main { flex: 1; overflow: hidden; position: relative; }
  .tab-pane {
    display: none;
    width: 100%;
    height: 100%;
    padding: 8px;
    gap: 8px;
  }
  .tab-pane.active { display: grid; }
  #tab1.active {
    grid-template-columns: 1fr 1.08fr;
    grid-template-rows: 1.18fr 0.92fr;
  }
  #tab2.active {
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr;
  }
  #tab3.active {
    grid-template-columns: 1.45fr 1fr;
    grid-template-rows: 1fr;
  }
  .card {
    background: var(--surf);
    border: 1px solid var(--border);
    border-radius: 7px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    min-height: 0;
  }
  .card-hdr {
    padding: 6px 10px;
    background: rgba(255,255,255,0.02);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
    color: var(--accent);
  }
  .card-sub { color: var(--muted); font-weight: 400; font-size: 11.5px; }
  .canvas-wrap { flex: 1; position: relative; min-height: 0; }
  canvas { width: 100%; height: 100%; display: block; }
  .playback-bar {
    padding: 6px 10px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    background: #12171f;
  }
  .pb-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  #scrubber { width: 100%; height: 6px; }
  .pill {
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    background: #1e293b;
  }
  footer {
    background: var(--surf);
    border-top: 1px solid var(--border);
    padding: 5px 14px;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--muted);
  }
  pre.inspector {
    flex: 1;
    padding: 12px;
    overflow: auto;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 12px;
    line-height: 1.5;
    color: #dbeafe;
    background: #0b0f15;
  }
</style>
</head>
<body>
<header>
  <div class="brand" id="wellTitle">NETWORK ANALYSIS ENGINE — [Well: REV GF STATE T7-50-41 1H]</div>
  <label class="btn-label primary">
    Upload CSV / LAS / WITS
    <input type="file" id="fileInput" accept=".csv,.las,.wits,.rec" style="display:none" />
  </label>
  <button id="btnReeves">Reeves 23h Demo</button>
  <button id="btnLayout">Layout: Circular Chord</button>
  <button id="btnSource">Links: Guide 52-Link Web</button>
  <div class="ctrl-group">
    <span>Scale:</span>
    <select id="selScale">
      <option value="Peak">Peak L*</option>
      <option value="1">1s</option>
      <option value="2">2s</option>
      <option value="4">4s</option>
      <option value="8">8s</option>
      <option value="16">16s</option>
      <option value="32">32s</option>
      <option value="64">64s</option>
      <option value="128">128s</option>
    </select>
  </div>
  <div class="ctrl-group">
    <span>Subset:</span>
    <select id="selSubset">
      <option value="All">All Subsystems</option>
      <option value="S1_Hoisting">S1 Hoisting</option>
      <option value="S2_Rotary">S2 Rotary & Bit</option>
      <option value="S3_Hydraulics">S3 Hydraulics</option>
      <option value="S4_Depth">S4 Depth Carrier</option>
      <option value="S5_Telemetry">S5 Downhole Telemetry</option>
    </select>
  </div>
  <div class="ctrl-group">
    <span>|r| &ge; <strong id="lblThresh" style="color:#00f5d4">0.55</strong></span>
    <input type="range" id="rngThresh" min="0.15" max="0.90" step="0.05" value="0.55" style="width:85px" />
  </div>
  <div style="margin-left:auto;display:flex;gap:8px;align-items:center">
    <span class="pill" id="quarPill">Active: 22 | Quarantined: 18</span>
    <span class="pill" id="condPill" style="background:#143826;color:#2ecc71">Nominal</span>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" data-tab="tab1">1. Live Rig &amp; Relational Network Suite</button>
  <button class="tab-btn" data-tab="tab2">2. 4-Level Hierarchy (L⁰&rarr;L³) &amp; 4 Affinity Families</button>
  <button class="tab-btn" data-tab="tab3">3. Cellular Sheaf Process Stalks &amp; Cocycle Gate</button>
</div>

<main>
  <!-- TAB 1 -->
  <section id="tab1" class="tab-pane active">
    <div class="card">
      <div class="card-hdr">
        <span>[TOPOLOGY VIEW] Relational Network &amp; Cross-Subset Couplings</span>
        <span class="card-sub" id="nodeInfo">Click any channel node to inspect neighbors &amp; live gauge</span>
      </div>
      <div class="canvas-wrap"><canvas id="cvNet"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>[DYADIC HEATMAP] Multi-Scale Search (1s &rarr; 128s) Sorted by Structural Gain</span>
        <span class="card-sub" id="hmInfo">Click a pair row to highlight bridge</span>
      </div>
      <div class="canvas-wrap"><canvas id="cvHm"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>[BRIDGE LEDGER] 12 Physical Bridges: Weight W_a (Cyan) vs Mismatch |&Delta;z_a| (Crimson)</span>
        <span class="card-sub" id="bridgeInfo">Thresholds: 0.50 Pack-Off | 0.65 Hydr-Rotary Break</span>
      </div>
      <div class="canvas-wrap"><canvas id="cvBridge"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>[23H TIMELINE &amp; BARCODES] W_G(t) Trajectories + Activity &amp; Condition Ribbons</span>
        <span class="card-sub" id="tlInfo">Time: 00:00:00 (0s) | Stand #1</span>
      </div>
      <div class="canvas-wrap"><canvas id="cvTl"></canvas></div>
      <div class="playback-bar">
        <input type="range" id="scrubber" min="0" max="82592" step="1" value="0" />
        <div class="pb-row">
          <button id="btnPlay" class="primary">Play</button>
          <button id="btnBack">&laquo; 1s</button>
          <button id="btnFwd">1s &raquo;</button>
          <button id="btnStop">Stop</button>
          <div class="ctrl-group">
            <span>Speed:</span>
            <select id="selSpeed">
              <option value="1">1x</option>
              <option value="5">5x</option>
              <option value="20" selected>20x</option>
              <option value="100">100x</option>
            </select>
          </div>
          <div class="ctrl-group" style="margin-left:auto">
            <span>Jump:</span>
            <button data-jump="120">Conn Spike (120s)</button>
            <button data-jump="270">Bridge Break (270s)</button>
            <button data-jump="405">Pack-Off (405s)</button>
            <button data-jump="520">Stick-Slip (520s)</button>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab2" class="tab-pane">
    <div class="card">
      <div class="card-hdr">
        <span>[4-LEVEL STRUCTURAL HIERARCHY] Iterated Line-Graph Functor (G⁰ &rarr; G¹ &rarr; G² &rarr; G³)</span>
        <span class="card-sub" id="hierInfo">Degree CV Contraction</span>
      </div>
      <div class="canvas-wrap"><canvas id="cvHier"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>[4 AFFINITY FAMILIES &amp; SPECTRAL / GF(2) HOMOLOGY]</span>
        <select id="selAffinity">
          <option value="Mutual Information">Mutual Information</option>
          <option value="Ridge Partial Correlation">Ridge Partial Correlation</option>
          <option value="Adaptive RBF Geometry">Adaptive RBF Geometry</option>
          <option value="GF(2) Persistent Homology">GF(2) Persistent Homology</option>
        </select>
      </div>
      <div class="canvas-wrap"><canvas id="cvAff"></canvas></div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="tab3" class="tab-pane">
    <div class="card">
      <div class="card-hdr">
        <span>[CELLULAR SHEAF BASE SPACE] Process Graph + Embedded Structure-Graph Stalks</span>
        <button id="btnScramble" class="primary">Inject Scrambled-Edge Control: OFF</button>
      </div>
      <div class="canvas-wrap"><canvas id="cvSheaf"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>[COCYCLE GATE &amp; UNFOLDING PATHWAY SCORER]</span>
        <span class="card-sub">Click a state circle to inspect its stalk</span>
      </div>
      <pre class="inspector" id="sheafText">Loading cellular sheaf report...</pre>
    </div>
  </section>
</main>

<footer>
  <span id="statusMsg">Connected to WSL2 Python Network Analysis Engine</span>
  <span id="gaugeStrip">Gauges: --</span>
</footer>

<script>
const SCALES = ["1s","2s","4s","8s","16s","32s","64s","128s"];
let appState = null;
let tlSummary = null;
let tickData = null;
let layoutMode = "chord";
let sourceMode = "auto";
let selectedNode = null;
let highlightedPair = null;
let selectedSheafState = "S3_native";
let scrambleControl = false;
let currentTime = 0;
let playing = false;
let playTimer = null;
let nodeHitboxes = [];
let hmRowPairs = [];
let sheafHitboxes = [];

function corrColor(v) {
  if (!Number.isFinite(v)) return "#334155";
  const a = Math.min(1, Math.max(0, Math.abs(v)));
  if (a < 0.20) return "#1b2636";
  if (a < 0.40) return "#1f4e5f";
  if (a < 0.55) return "#007f8c";
  if (a < 0.70) return "#00adb5";
  if (a < 0.82) return "#2ecc71";
  if (a < 0.90) return "#f1c40f";
  return "#e67e22";
}

function alertColor(cond) {
  const s = (cond || "").toLowerCase();
  if (s.includes("break")) return "#e74c3c";
  if (s.includes("pack")) return "#9b59b6";
  if (s.includes("stick")) return "#f39c12";
  return "#2ecc71";
}

function activityColor(act) {
  const s = (act || "").toLowerCase();
  if (s.includes("rotary") || s.includes("drlg") || s.includes("drilling")) return "#27ae60";
  if (s.includes("ream")) return "#16a085";
  if (s.includes("circ")) return "#2980b9";
  if (s.includes("conn")) return "#f39c12";
  return "#7f8c8d";
}

function prepCanvas(id) {
  const cv = document.getElementById(id);
  const rect = cv.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(200, rect.width);
  const h = Math.max(120, rect.height);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { cv, ctx, w, h };
}

async function fetchFullState() {
  const scale = document.getElementById("selScale").value;
  const thresh = document.getElementById("rngThresh").value;
  const sub = document.getElementById("selSubset").value;
  const scr = scrambleControl ? "1" : "0";
  const res = await fetch(`/api/state?mode=${sourceMode}&scale=${scale}&threshold=${thresh}&subsystem=${sub}&scramble=${scr}`);
  appState = await res.json();
  document.getElementById("wellTitle").textContent = `NETWORK ANALYSIS ENGINE — [Well: ${appState.well_name}]`;
  document.getElementById("quarPill").textContent = `Active: ${appState.active_count} | Quarantined: ${appState.quarantined_count}`;
  document.getElementById("btnSource").textContent = appState.source_mode === "nominal" ? "Links: Guide 52-Link Web" : "Links: Live Window Search";
  renderAll();
}

async function fetchTimelineSummary() {
  const res = await fetch("/api/timeline_summary");
  tlSummary = await res.json();
  const sc = document.getElementById("scrubber");
  sc.max = Math.round(tlSummary.duration || 82592);
  drawTimeline();
}

async function seekTo(t) {
  const maxD = tlSummary ? tlSummary.duration : 82592;
  currentTime = Math.max(0, Math.min(maxD, t));
  document.getElementById("scrubber").value = Math.round(currentTime);
  const res = await fetch(`/api/tick?t=${currentTime}`);
  tickData = await res.json();

  const cCol = alertColor(tickData.condition);
  const pill = document.getElementById("condPill");
  pill.textContent = tickData.condition;
  pill.style.color = cCol;
  pill.style.background = cCol + "22";

  document.getElementById("tlInfo").textContent =
    `Time: ${tickData.time_str} (${tickData.t}s) | Stand #${tickData.stand} | ${tickData.activity}`;

  const g = tickData.gauges || {};
  const keys = ["HKLD","SWOB","TQA","RPM","ROP","SPPA","TFLO","BDEP","DTF"];
  const parts = keys.filter(k => k in g).map(k => `${k}: ${g[k]}`);
  document.getElementById("gaugeStrip").textContent = parts.join("  |  ");

  updateNodeBanner();
  drawBridges();
  drawTimeline();
}

function updateNodeBanner() {
  if (!selectedNode || !appState) {
    document.getElementById("nodeInfo").textContent = "Click any channel node to inspect neighbors & live gauge";
    return;
  }
  const nbrs = [];
  for (const e of appState.edges) {
    if (e.u === selectedNode) nbrs.push(e.v);
    else if (e.v === selectedNode) nbrs.push(e.u);
  }
  const gv = (tickData && tickData.gauges && selectedNode in tickData.gauges)
    ? ` = ${tickData.gauges[selectedNode]}` : "";
  document.getElementById("nodeInfo").textContent =
    `${selectedNode}${gv} | deg=${nbrs.length} [${nbrs.slice(0,6).join(", ")}${nbrs.length>6?"...":""}]`;
}

function drawNetwork() {
  if (!appState) return;
  const { ctx, w, h } = prepCanvas("cvNet");
  const cx = w * 0.5, cy = h * 0.52;
  const rad = Math.min(w, h) * 0.35;
  nodeHitboxes = [];

  const posMap = {};
  for (const n of appState.nodes) {
    const xy = layoutMode === "chord" ? n.chord_xy : n.spring_xy;
    posMap[n.id] = [cx + xy[0] * rad, cy + xy[1] * rad, n];
  }

  if (layoutMode === "chord") {
    const arcR = rad + 18;
    for (const a of appState.arcs) {
      ctx.beginPath();
      ctx.arc(cx, cy, arcR, a.start_angle, a.end_angle);
      ctx.strokeStyle = a.color;
      ctx.lineWidth = 6;
      ctx.stroke();

      const mid = 0.5 * (a.start_angle + a.end_angle);
      const lx = cx + (arcR + 22) * Math.cos(mid);
      const ly = cy + (arcR + 22) * Math.sin(mid);
      ctx.fillStyle = a.color;
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(a.subsystem.replace("_", " "), lx, ly);
    }
  }

  // Draw edges / Bezier chords
  const nbrSet = new Set();
  for (const e of appState.edges) {
    if (!posMap[e.u] || !posMap[e.v]) continue;
    const [x1, y1] = posMap[e.u];
    const [x2, y2] = posMap[e.v];
    const isPairHi = highlightedPair && (
      (highlightedPair[0] === e.u && highlightedPair[1] === e.v) ||
      (highlightedPair[0] === e.v && highlightedPair[1] === e.u)
    );
    const isNodeHi = selectedNode && (e.u === selectedNode || e.v === selectedNode);
    if (isNodeHi) { nbrSet.add(e.u); nbrSet.add(e.v); }
    const isHi = isPairHi || isNodeHi;

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    if (layoutMode === "chord") {
      ctx.quadraticCurveTo(cx, cy, x2, y2);
    } else {
      ctx.lineTo(x2, y2);
    }
    if ((selectedNode || highlightedPair) && !isHi) {
      ctx.strokeStyle = "rgba(51, 65, 85, 0.32)";
      ctx.lineWidth = 1.0;
    } else if (isHi) {
      ctx.strokeStyle = e.cross ? "#00f5d4" : "#f1c40f";
      ctx.lineWidth = 2.8;
    } else {
      ctx.strokeStyle = e.cross ? corrColor(e.weight) : posMap[e.u][2].color + "aa";
      ctx.lineWidth = 1.2 + Math.max(0, e.weight - 0.5) * 2.2;
    }
    ctx.stroke();
  }

  // Draw nodes
  for (const n of appState.nodes) {
    const [nx, ny] = posMap[n.id];
    const isSel = n.id === selectedNode;
    const isNbr = nbrSet.has(n.id) || (highlightedPair && highlightedPair.includes(n.id));
    const r = isSel ? 8.5 : (isNbr ? 7.2 : 5.8);
    ctx.beginPath();
    ctx.arc(nx, ny, r, 0, Math.PI * 2);
    ctx.fillStyle = n.color;
    ctx.fill();
    ctx.lineWidth = isSel ? 2.5 : 1.2;
    ctx.strokeStyle = (isSel || isNbr) ? "#ffffff" : "#0b0f15";
    ctx.stroke();
    nodeHitboxes.push({ id: n.id, x: nx, y: ny, r: r + 6 });

    let lx = nx, ly = ny - 12;
    if (layoutMode === "chord") {
      const ang = Math.atan2(ny - cy, nx - cx);
      lx = nx - 20 * Math.cos(ang);
      ly = ny - 20 * Math.sin(ang);
    }
    ctx.fillStyle = (!(selectedNode || highlightedPair) || isSel || isNbr) ? "#f8fafc" : "#64748b";
    ctx.font = "bold 10.5px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(n.id, lx, ly);
  }

  const crossCnt = appState.edges.filter(e => e.cross).length;
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 11.5px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`Nodes: ${appState.nodes.length}  |  Active Couplings: ${appState.edges.length} (${crossCnt} Cross-Subset Bridges)`, 10, 16);
}

function drawHeatmap() {
  if (!appState) return;
  const { ctx, w, h } = prepCanvas("cvHm");
  const rows = appState.heatmap || [];
  hmRowPairs = rows.map(r => [r.u, r.v]);
  if (!rows.length) return;

  const padL = 115, padR = 98, padT = 26, padB = 8;
  const gw = Math.max(120, w - padL - padR);
  const gh = Math.max(100, h - padT - padB);
  const cw = gw / 8;
  const rh = gh / rows.length;

  ctx.font = "bold 11px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  const curSc = document.getElementById("selScale").value + "s";
  SCALES.forEach((sl, j) => {
    ctx.fillStyle = (sl === curSc) ? "#00f5d4" : "#94a3b8";
    ctx.fillText(sl, padL + (j + 0.5) * cw, 14);
  });
  ctx.fillStyle = "#00adb5";
  ctx.fillText("Gain @ L*", w - padR / 2, 14);

  rows.forEach((r, i) => {
    const y0 = padT + i * rh;
    const ym = y0 + 0.5 * rh;
    const isHi = highlightedPair && highlightedPair[0] === r.u && highlightedPair[1] === r.v;

    ctx.textAlign = "right";
    ctx.font = isHi ? "bold 11px Segoe UI, sans-serif" : "11px Segoe UI, sans-serif";
    ctx.fillStyle = isHi ? "#00f5d4" : "#e2e8f0";
    ctx.fillText(r.label, padL - 8, ym + 3);

    r.vals.slice(0, 8).forEach((v, j) => {
      const x0 = padL + j * cw;
      ctx.fillStyle = corrColor(v);
      ctx.fillRect(x0 + 1, y0 + 1, cw - 2, rh - 2);
      if (isHi) {
        ctx.strokeStyle = "#00f5d4";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(x0 + 1, y0 + 1, cw - 2, rh - 2);
      }
      if (cw >= 32 && rh >= 14) {
        ctx.fillStyle = v >= 0.72 ? "#090d12" : "#e2e8f0";
        ctx.font = "10px Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(v.toFixed(2), x0 + 0.5 * cw, ym + 3);
      }
    });

    ctx.textAlign = "left";
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.fillStyle = r.gain >= 0.45 ? "#2ecc71" : "#cbd5e1";
    ctx.fillText(`+${r.gain.toFixed(2)} @${r.locked_scale}s`, padL + gw + 8, ym + 3);
  });
}

function drawBridges() {
  const { ctx, w, h } = prepCanvas("cvBridge");
  const bridges = (tickData && tickData.bridges) ? tickData.bridges : [];
  if (!bridges.length) return;

  const padL = 152, padR = 54, padT = 22, padB = 8;
  const bw = Math.max(100, w - padL - padR);
  const rh = (h - padT - padB) / bridges.length;
  const maxS = 1.2;

  [[0.50, "#9b59b6", "0.50"], [0.65, "#e74c3c", "0.65"]].forEach(([th, col, lbl]) => {
    const tx = padL + (th / maxS) * bw;
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = col;
    ctx.beginPath();
    ctx.moveTo(tx, padT - 4);
    ctx.lineTo(tx, h - padB);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = col;
    ctx.font = "bold 10px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(lbl, tx, 12);
  });

  bridges.forEach((b, i) => {
    const y0 = padT + i * rh;
    const ym = y0 + 0.5 * rh;
    ctx.textAlign = "right";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10.5px Segoe UI, sans-serif";
    ctx.fillText(b.label, padL - 8, ym + 3);

    const wLen = Math.min(bw, (b.weight / maxS) * bw);
    ctx.fillStyle = "#00adb5";
    ctx.fillRect(padL, y0 + 2, Math.max(2, wLen), Math.max(2, 0.45 * rh - 1));

    const mLen = Math.min(bw, (b.mismatch / maxS) * bw);
    ctx.fillStyle = b.mismatch > 0.65 ? "#e74c3c" : (b.mismatch > 0.50 ? "#9b59b6" : "#f43f5e");
    ctx.fillRect(padL, ym + 1, Math.max(2, mLen), Math.max(2, 0.45 * rh - 1));

    ctx.textAlign = "left";
    ctx.fillStyle = b.mismatch > 0.50 ? "#ff6b6b" : "#94a3b8";
    ctx.font = b.mismatch > 0.50 ? "bold 10.5px Segoe UI" : "10.5px Segoe UI";
    ctx.fillText(b.mismatch.toFixed(2), padL + bw + 6, ym + 3);
  });
}

function drawTimeline() {
  if (!tlSummary) return;
  const { ctx, w, h } = prepCanvas("cvTl");
  const padL = 52, padR = 10;
  const pw = Math.max(100, w - padL - padR);

  const tY0 = 8, tY1 = h * 0.58;
  const aY0 = h * 0.63, aY1 = h * 0.79;
  const cY0 = h * 0.83, cY1 = h * 0.97;

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("W_G(t)", 6, 0.5 * (tY0 + tY1));
  ctx.fillText("Activity", 6, 0.5 * (aY0 + aY1) + 3);
  ctx.fillText("Alert", 6, 0.5 * (cY0 + cY1) + 3);

  const trajs = tlSummary.trajectories || {};
  for (const [sub, arr] of Object.entries(trajs)) {
    if (!arr.length) continue;
    ctx.beginPath();
    arr.forEach((v, k) => {
      const px = padL + (k / Math.max(1, arr.length - 1)) * pw;
      const py = tY1 - (Math.min(0.65, Math.max(0, v)) / 0.65) * (tY1 - tY0);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = (tlSummary.subset_colors && tlSummary.subset_colors[sub]) || "#00adb5";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  const actB = tlSummary.activity_bins || [];
  const bwA = pw / Math.max(1, actB.length);
  actB.forEach((st, i) => {
    ctx.fillStyle = activityColor(st);
    ctx.fillRect(padL + i * bwA, aY0, bwA + 0.8, aY1 - aY0);
  });

  const cndB = tlSummary.condition_bins || [];
  const bwC = pw / Math.max(1, cndB.length);
  cndB.forEach((cn, i) => {
    ctx.fillStyle = alertColor(cn);
    ctx.fillRect(padL + i * bwC, cY0, bwC + 0.8, cY1 - cY0);
  });

  const cx = padL + (currentTime / Math.max(1, tlSummary.duration)) * pw;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, 2);
  ctx.lineTo(cx, h - 2);
  ctx.stroke();
}

function drawHierarchy() {
  if (!appState || !appState.hierarchy) return;
  const { ctx, w, h } = prepCanvas("cvHier");
  const lvls = appState.hierarchy;
  const cvs = lvls.map(l => l.cv);
  document.getElementById("hierInfo").textContent =
    `CV: ${cvs.map(v => v.toFixed(4)).join(" → ")} | L3 CSR: ${appState.l3_csr_kb} KB`;

  const padL = 56, padR = 28;
  const bY0 = 34, bY1 = h * 0.50;
  const maxLog = Math.max(1, Math.log10(Math.max(1, ...lvls.map(l => l.couplings)) * 2));
  const colW = (w - padL - padR) / 4;
  const titles = ["L0 Raw Channels", "L1 Direct Links", "L2 Link-Triplets", "L3 Meta-Web"];

  ctx.fillStyle = "#00adb5";
  ctx.font = "bold 12px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Log10 Structural Expansion (Blue = Elements, Purple = Active Couplings)", padL, 18);

  lvls.forEach((l, i) => {
    const gx = padL + (i + 0.5) * colW;
    const bw = Math.min(36, colW * 0.28);
    const eh = (Math.log10(Math.max(1, l.elements)) / maxLog) * (bY1 - bY0);
    const ch = (Math.log10(Math.max(1, l.couplings)) / maxLog) * (bY1 - bY0);

    ctx.fillStyle = "#3498db";
    ctx.fillRect(gx - bw - 3, bY1 - eh, bw, eh);
    ctx.fillStyle = "#9b59b6";
    ctx.fillRect(gx + 3, bY1 - ch, bw, ch);

    ctx.textAlign = "center";
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.fillStyle = "#93c5fd";
    ctx.fillText(l.elements.toLocaleString(), gx - bw / 2 - 3, bY1 - eh - 6);
    ctx.fillStyle = "#d8b4fe";
    ctx.fillText(l.couplings.toLocaleString(), gx + bw / 2 + 3, bY1 - ch - 6);
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(titles[i], gx, bY1 + 16);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.fillText(`avg deg ${l.mean_degree}`, gx, bY1 + 32);
  });

  const cY0 = h * 0.63, cY1 = h - 34;
  ctx.fillStyle = "#2ecc71";
  ctx.font = "bold 12px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Monotonic Degree CV Tightening Across Iterated Line Graphs", padL, cY0 - 16);

  const maxCV = Math.max(0.75, ...cvs) * 1.12;
  ctx.beginPath();
  const pts = cvs.map((v, i) => [
    padL + (i + 0.5) * colW,
    cY1 - (v / maxCV) * (cY1 - cY0)
  ]);
  pts.forEach(([px, py], i) => { if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
  ctx.strokeStyle = "#2ecc71";
  ctx.lineWidth = 3;
  ctx.stroke();

  pts.forEach(([px, py], i) => {
    ctx.beginPath();
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#00f5d4";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 11.5px Segoe UI, sans-serif";
    ctx.fillText(`CV = ${cvs[i].toFixed(4)}`, px, py - 12);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`Level L${i}`, px, cY1 + 16);
  });
}

function drawAffinity() {
  if (!appState || !appState.affinities) return;
  const { ctx, w, h } = prepCanvas("cvAff");
  const fam = document.getElementById("selAffinity").value;
  const entry = appState.affinities[fam];
  if (!entry) return;

  const chs = entry.channels;
  const mat = entry.matrix;
  const n = chs.length;
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 11.5px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(
    `Checks: ${entry.checks_passed}/${entry.checks_total} PASS  |  Islands: ${entry.components}  |  Betti β0=${entry.betti[0]}, β1=${entry.betti[1]||0}  |  Euler χ=${entry.euler}`,
    14, 18
  );

  const padL = 62, padT = 48, padB = 16;
  const sz = Math.min(w - padL - 20, h - padT - padB);
  const cell = sz / Math.max(1, n);
  let vmax = 1e-6;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) vmax = Math.max(vmax, Math.abs(mat[i][j]));

  for (let i = 0; i < n; i++) {
    ctx.textAlign = "right";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.fillText(chs[i], padL - 5, padT + (i + 0.65) * cell);
    for (let j = 0; j < n; j++) {
      ctx.fillStyle = i === j ? "#0f172a" : corrColor(Math.abs(mat[i][j]) / vmax);
      ctx.fillRect(padL + j * cell, padT + i * cell, cell - 0.8, cell - 0.8);
    }
  }
}

function drawSheaf() {
  if (!appState || !appState.sheaf) return;
  const { ctx, w, h } = prepCanvas("cvSheaf");
  const sh = appState.sheaf;
  sheafHitboxes = [];

  const coords = {
    "S0_unfolded": [w * 0.16, h * 0.52],
    "S1_foldA": [w * 0.50, h * 0.23],
    "S2_foldB": [w * 0.50, h * 0.80],
    "S3_native": [w * 0.84, h * 0.52],
  };
  const rBox = Math.min(58, Math.min(w, h) * 0.13);

  ctx.fillStyle = sh.is_consistent ? "#2ecc71" : "#ff6b6b";
  ctx.font = "bold 12.5px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(
    sh.is_consistent
      ? "LOOP-CLOSURE GATE: PASS (Cocycle ||c|| = 0.0000 — Commuting Stalk Morphisms Agree)"
      : `LOOP-CLOSURE GATE: NONZERO COCYCLE OBSTRUCTION (||c|| = ${sh.cocycle_norm.toFixed(4)} at S3_native)`,
    14, 20
  );

  sh.edges.forEach(e => {
    const [x0, y0] = coords[e.source];
    const [x1, y1] = coords[e.target];
    const ang = Math.atan2(y1 - y0, x1 - x0);
    const sx = x0 + (rBox + 5) * Math.cos(ang), sy = y0 + (rBox + 5) * Math.sin(ang);
    const tx = x1 - (rBox + 8) * Math.cos(ang), ty = y1 - (rBox + 8) * Math.sin(ang);
    const col = e.is_scrambled ? "#e74c3c" : (e.id === "e01" || e.id === "e13" ? "#00adb5" : "#2ecc71");

    ctx.strokeStyle = col;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    // Arrowhead
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - 11 * Math.cos(ang - 0.35), ty - 11 * Math.sin(ang - 0.35));
    ctx.lineTo(tx - 11 * Math.cos(ang + 0.35), ty - 11 * Math.sin(ang + 0.35));
    ctx.closePath();
    ctx.fillStyle = col;
    ctx.fill();

    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${e.id}: ${e.operation} (cost=${e.barrier_cost})`, 0.5 * (sx + tx), 0.5 * (sy + ty) - 12);
  });

  for (const [st, [sx, sy]] of Object.entries(coords)) {
    const isSel = st === selectedSheafState;
    const bad = st === "S3_native" && !sh.is_consistent;
    ctx.beginPath();
    ctx.arc(sx, sy, rBox, 0, Math.PI * 2);
    ctx.fillStyle = "#1e293b";
    ctx.fill();
    ctx.lineWidth = (isSel || bad) ? 3 : 1.8;
    ctx.strokeStyle = bad ? "#e74c3c" : (isSel ? "#00f5d4" : "#475569");
    ctx.stroke();
    sheafHitboxes.push({ id: st, x: sx, y: sy, r: rBox });

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 12px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(st, sx, sy - rBox - 12);

    const bPos = {
      b1: [sx - rBox * 0.45, sy + rBox * 0.28],
      b2: [sx, sy - rBox * 0.42],
      b3: [sx + rBox * 0.45, sy + rBox * 0.28],
    };
    const stalk = sh.states[st] || {};
    const seen = new Set();
    for (const [bu, nbrs] of Object.entries(stalk)) {
      for (const bv of nbrs) {
        const key = [bu, bv].sort().join("-");
        if (seen.has(key) || !bPos[bu] || !bPos[bv]) continue;
        seen.add(key);
        ctx.beginPath();
        ctx.moveTo(bPos[bu][0], bPos[bu][1]);
        ctx.lineTo(bPos[bv][0], bPos[bv][1]);
        ctx.strokeStyle = key === "b1-b3" ? "#f1c40f" : "#94a3b8";
        ctx.lineWidth = key === "b1-b3" ? 2.5 : 1.6;
        ctx.stroke();
      }
    }
    for (const [bid, [bx, by]] of Object.entries(bPos)) {
      const flag = bad && (bid === "b1" || bid === "b3");
      ctx.beginPath();
      ctx.arc(bx, by, 10.5, 0, Math.PI * 2);
      ctx.fillStyle = flag ? "#e74c3c" : "#00adb5";
      ctx.fill();
      ctx.fillStyle = "#090d12";
      ctx.font = "bold 9.5px Segoe UI, sans-serif";
      ctx.fillText(bid, bx, by + 3);
    }
  }

  const lines = [
    "=== CELLULAR SHEAF CONSISTENCY REPORT ===",
    `Base Space States : ${Object.keys(sh.states).join(", ")}`,
    `Confluent Path 1  : ${sh.path_a.join(" -> ")}`,
    `Confluent Path 2  : ${sh.path_b.join(" -> ")}`,
    `Loop-Closure Gate : ${sh.is_consistent ? "CONSISTENT (PASS)" : "INCONSISTENT (FAIL)"}`,
    `Cocycle Norm ||c||: ${sh.cocycle_norm.toFixed(4)}`,
  ];
  if (sh.discrepancy) {
    lines.push(`Mismatched Nodes  : ${JSON.stringify(sh.discrepancy.nodes)}`);
    lines.push(`Path 1 Stalk Map  : ${JSON.stringify(sh.discrepancy.path_a_mapping)}`);
    lines.push(`Path 2 Stalk Map  : ${JSON.stringify(sh.discrepancy.path_b_mapping)}`);
  }
  lines.push(
    "",
    `=== INSPECTED STATE STALK: ${selectedSheafState} ===`,
    JSON.stringify(sh.states[selectedSheafState], null, 2),
    "",
    "=== PATHWAY & UNFOLDING BARRIER RANKING ===",
    `Optimal Dijkstra  : ${sh.optimal_path.join(" -> ")} (cost = ${sh.optimal_cost})`
  );
  sh.ranked_paths.forEach((rp, idx) => {
    lines.push(`  #${idx+1}: ${rp.path.join(" -> ")} | Barrier = ${rp.cost}${rp.scrambled ? " [SCRAMBLED CONTROL]" : ""}`);
  });
  document.getElementById("sheafText").textContent = lines.join("\n");
}

function renderAll() {
  drawNetwork();
  drawHeatmap();
  drawBridges();
  drawTimeline();
  drawHierarchy();
  drawAffinity();
  drawSheaf();
}

// Event Wiring
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    renderAll();
  });
});

document.getElementById("btnLayout").addEventListener("click", e => {
  layoutMode = layoutMode === "chord" ? "spring" : "chord";
  e.target.textContent = layoutMode === "chord" ? "Layout: Circular Chord" : "Layout: Force Spring";
  drawNetwork();
});

document.getElementById("btnSource").addEventListener("click", () => {
  sourceMode = (appState && appState.source_mode === "nominal") ? "empirical" : "nominal";
  fetchFullState();
});

document.getElementById("selScale").addEventListener("change", fetchFullState);
document.getElementById("selSubset").addEventListener("change", fetchFullState);
document.getElementById("selAffinity").addEventListener("change", drawAffinity);

document.getElementById("rngThresh").addEventListener("input", e => {
  document.getElementById("lblThresh").textContent = Number(e.target.value).toFixed(2);
  fetchFullState();
});

document.getElementById("btnScramble").addEventListener("click", e => {
  scrambleControl = !scrambleControl;
  e.target.textContent = `Inject Scrambled-Edge Control: ${scrambleControl ? "ON (Fails Gate)" : "OFF"}`;
  fetchFullState();
});

document.getElementById("cvNet").addEventListener("click", e => {
  const r = e.target.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  let hit = null;
  for (const hb of nodeHitboxes) {
    if (Math.hypot(mx - hb.x, my - hb.y) <= hb.r) { hit = hb.id; break; }
  }
  selectedNode = hit;
  highlightedPair = null;
  updateNodeBanner();
  drawNetwork();
  drawHeatmap();
});

document.getElementById("cvHm").addEventListener("click", e => {
  const r = e.target.getBoundingClientRect();
  const my = e.clientY - r.top;
  const padT = 26, padB = 8;
  if (!hmRowPairs.length || my < padT || my > r.height - padB) return;
  const idx = Math.min(hmRowPairs.length - 1, Math.max(0, Math.floor((my - padT) / ((r.height - padT - padB) / hmRowPairs.length))));
  highlightedPair = hmRowPairs[idx];
  selectedNode = null;
  document.getElementById("hmInfo").textContent = `Highlighted Bridge: ${highlightedPair[0]} <-> ${highlightedPair[1]}`;
  drawHeatmap();
  drawNetwork();
});

document.getElementById("cvTl").addEventListener("click", e => {
  if (!tlSummary) return;
  const r = e.target.getBoundingClientRect();
  const padL = 52, padR = 10;
  const frac = Math.max(0, Math.min(1, (e.clientX - r.left - padL) / Math.max(100, r.width - padL - padR)));
  seekTo(Math.round(frac * tlSummary.duration));
});

document.getElementById("cvSheaf").addEventListener("click", e => {
  const r = e.target.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  for (const hb of sheafHitboxes) {
    if (Math.hypot(mx - hb.x, my - hb.y) <= hb.r) {
      selectedSheafState = hb.id;
      drawSheaf();
      break;
    }
  }
});

document.getElementById("scrubber").addEventListener("input", e => seekTo(Number(e.target.value)));
document.getElementById("btnBack").addEventListener("click", () => seekTo(currentTime - 1));
document.getElementById("btnFwd").addEventListener("click", () => seekTo(currentTime + 1));
document.getElementById("btnStop").addEventListener("click", () => {
  playing = false;
  if (playTimer) clearInterval(playTimer);
  document.getElementById("btnPlay").textContent = "Play";
  seekTo(0);
});
document.getElementById("btnPlay").addEventListener("click", e => {
  playing = !playing;
  e.target.textContent = playing ? "Pause" : "Play";
  if (playing) {
    playTimer = setInterval(() => {
      const sp = Number(document.getElementById("selSpeed").value);
      const maxD = tlSummary ? tlSummary.duration : 82592;
      if (currentTime + sp * 0.25 >= maxD) {
        playing = false;
        clearInterval(playTimer);
        document.getElementById("btnPlay").textContent = "Play";
        seekTo(maxD);
      } else {
        seekTo(currentTime + Math.max(1, Math.round(sp * 0.25)));
      }
    }, 200);
  } else if (playTimer) {
    clearInterval(playTimer);
  }
});

document.querySelectorAll("[data-jump]").forEach(btn => {
  btn.addEventListener("click", () => seekTo(Number(btn.dataset.jump)));
});

document.getElementById("btnReeves").addEventListener("click", async () => {
  document.getElementById("statusMsg").textContent = "Loading Reeves 23h Well...";
  await fetch("/api/reload_reeves", { method: "POST" });
  sourceMode = "auto";
  await fetchTimelineSummary();
  await fetchFullState();
  await seekTo(0);
  document.getElementById("statusMsg").textContent = "Loaded Reeves Co. Well REV GF STATE T7-50-41 1H";
});

document.getElementById("fileInput").addEventListener("change", async e => {
  const file = e.target.files[0];
  if (!file) return;
  document.getElementById("statusMsg").textContent = `Uploading & analyzing ${file.name}...`;
  const text = await file.text();
  const res = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
    method: "POST",
    body: text
  });
  const out = await res.json();
  if (out.ok) {
    sourceMode = "empirical";
    await fetchTimelineSummary();
    await fetchFullState();
    await seekTo(0);
    document.getElementById("statusMsg").textContent =
      `Loaded ${out.name} (${out.samples} samples, ${out.active_channels} active, ${out.quarantined} quarantined)`;
  } else {
    alert("Dataset load error: " + (out.error || "Unknown error"));
  }
});

window.addEventListener("resize", renderAll);

(async () => {
  await fetchTimelineSummary();
  await fetchFullState();
  await seekTo(0);
})();
</script>
</body>
</html>
"""


def run_web_bridge(
    host: str = "0.0.0.0",
    port: int = 8765,
    well_name: str = "REV GF STATE T7-50-41 1H",
    initial_data: Optional[str] = None,
) -> int:
    """Starts the ThreadingHTTPServer WSL<->Windows GUI bridge."""
    engine_state = WebEngineState(well_name=well_name, initial_data=initial_data)

    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # Quiet clean logs

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                mode = qs.get("mode", ["auto"])[0]
                scale = qs.get("scale", ["Peak"])[0]
                thresh = float(qs.get("threshold", ["0.55"])[0])
                sub = qs.get("subsystem", ["All"])[0]
                scr = qs.get("scramble", ["0"])[0] == "1"
                self._send_json(engine_state.get_state_payload(mode, scale, thresh, sub, scr))
                return

            if parsed.path == "/api/timeline_summary":
                self._send_json(engine_state.get_timeline_summary())
                return

            if parsed.path == "/api/tick":
                t_val = float(qs.get("t", ["0"])[0])
                self._send_json(engine_state.get_tick_payload(t_val))
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/api/reload_reeves":
                engine_state.load_reeves_demo()
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/upload":
                filename = qs.get("name", ["uploaded.csv"])[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw_text = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    out = engine_state.load_from_uploaded_text(filename, raw_text)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), BridgeHandler)
    print(f"Network Analysis Engine WSL<->Windows GUI Bridge active at: http://localhost:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
