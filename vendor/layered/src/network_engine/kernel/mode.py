"""Mode: the user-chosen settings the whole run is wrapped in.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from ..errors import SchemaError


class ModeError(SchemaError):
    """A mode that is invalid in itself or for the given data. Raised before operators run."""


RELATION_TYPES = ("time_adjacency", "derived", "equal_time", "selected_index", "dynamic_linear", "interval")
EVENT_KINDS = ("samples", "crossings", "thresholds", "changes", "saturation")
LEVEL_KEYS = ("tuples", "relations", "relation_nodes", "dynamics", "variance", "coupling", "self_similarity")

DEFAULT = {
    "primary_index": {"kind": "clock"},
    "events": [{"kind": "samples"}],
    "windows": {"basis": "data", "samples_per_window": 200, "step_fraction": 0.25, "interval_window_isi": 5.0,
                "width": None, "step": None, "interval_window": None, "coupling_tol": None, "scaling_deltas": None},
    "weights": {"basis": "auto", "per_channel": {}},
    "levels": {"tuples": True, "relations": True, "relation_nodes": 2, "dynamics": True, "variance": True,
               "coupling": True, "self_similarity": True},
    "relation_types": list(RELATION_TYPES),
    "availability_enforcement": "gate",
    "out_of_bounds": "refuse",
    "caps": {"linegraph_edges": 200000},
    "tick": 1e-9,
    "check_properties": True,
}
INDEX_DEFAULTS = {"index": 0, "scope": "valid_spans", "min_span_samples": 3}
# change detector: "windowed" (the original locked path, default; adds no key so legacy hashes are unchanged)
# or "slice" (window-free slice detector, P2R). Penalty multipliers apply to "slice" only (counts, no units).
DETECTORS = ("windowed", "slice")
SLICE_PARTS = ("gaps", "scale", "relation")

PRESETS = {
    # every operator on the clock axis, every sample an event, data-derived windows, physical bounds where declared
    "clock_default": {},
    # structure only: tuples, relations, relation-node levels up to L^3, self-similarity; no time-varying levels
    "clock_structure": {"levels": {"relation_nodes": 3, "dynamics": False, "variance": False, "coupling": False}},
    # re-index everything by declared selected index 0 on its strictly monotone spans
    "index_default": {"primary_index": {"kind": "selected_index", "index": 0},
                      "relation_types": ["time_adjacency", "selected_index", "dynamic_linear", "interval"]},
    # events = up-crossings of each real channel component at its own median (a declared, data-derived level)
    "events_crossings": {"events": [{"kind": "crossings", "level": "median", "direction": "up"}]},
    # general multi-level structural involvement & scale-coupling mode (L^0..L^3 + observed weights + slice/windowed dynamics)
    "structural_involvement": {
        "weights": {"basis": "observed"},
        "levels": {
            "tuples": True,
            "relations": True,
            "relation_nodes": 3,
            "dynamics": True,
            "variance": True,
            "coupling": True,
            "self_similarity": True,
        },
    },
}


def _merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise ModeError(f"unknown mode key {path + k!r}; allowed: {sorted(base)}")
        if isinstance(base[k], dict) and isinstance(v, dict) and k not in ("per_channel",):
            if k == "primary_index":
                out[k] = copy.deepcopy(v)
            else:
                out[k] = _merge(base[k], v, path + k + ".")
        else:
            out[k] = copy.deepcopy(v)
    return out


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Mode:
    """Normalized, validated mode. Construct with Mode.from_dict / Mode.preset."""

    def __init__(self, d: dict, preset: str | None = None):
        self.d = d
        self.preset_name = preset
        self._self_check()

    # ------------------------------------------------------------- builders
    @staticmethod
    def preset(name: str, **override) -> "Mode":
        if name not in PRESETS:
            raise ModeError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        d = _merge(DEFAULT, PRESETS[name])
        over = dict(override)
        det = _pop_detector(over)
        if over:
            d = _merge(d, over)
        return Mode(_with_detector(_fill(d), det), name)

    @staticmethod
    def from_dict(d: dict | None) -> "Mode":
        d = dict(d or {})
        name = d.pop("preset", None)
        det = _pop_detector(d)
        if name is not None:
            if name not in PRESETS:
                raise ModeError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
            base = _merge(DEFAULT, PRESETS[name])
        else:
            base = DEFAULT
        return Mode(_with_detector(_fill(_merge(base, d)), det), name)

    # ------------------------------------------------------------- identity
    def to_dict(self) -> dict:
        return copy.deepcopy(self.d)

    def to_json(self) -> dict:
        return {"preset": self.preset_name, "mode": self.to_dict(), "mode_hash": self.hash}

    @property
    def hash(self) -> str:
        return hashlib.sha256(canonical(self.d).encode()).hexdigest()

    def __getitem__(self, k):
        return self.d[k]

    # ------------------------------------------------------------- self-consistency (data-independent)
    def _self_check(self):
        d = self.d
        pi = d["primary_index"]
        if pi.get("kind") not in ("clock", "selected_index"):
            raise ModeError("primary_index.kind must be 'clock' or 'selected_index'")
        if pi["kind"] == "selected_index":
            extra = set(pi) - {"kind"} - set(INDEX_DEFAULTS)
            if extra:
                raise ModeError(f"unknown mode key primary_index.{sorted(extra)[0]!r}")
            if pi["scope"] != "valid_spans":
                raise ModeError("primary_index.scope must be 'valid_spans': inversion t(s) exists only on strictly "
                                f"monotone spans; got {pi['scope']!r}")
            if "derived" in d["relation_types"] or "equal_time" in d["relation_types"]:
                raise ModeError("relation_types 'derived'/'equal_time' are defined on identical clock-time arrays and "
                                "cannot run on selected-index carriers; remove them or use primary_index.kind='clock'")
        elif set(pi) != {"kind"}:
            raise ModeError(f"unknown mode key primary_index.{sorted(set(pi) - {'kind'})[0]!r} for kind 'clock'")
        for i, e in enumerate(d["events"]):
            allowed = {"kind", "stream", "channel", "channels", "level", "levels", "direction", "component", "threshold", "id"}
            if set(e) - allowed:
                raise ModeError(f"unknown mode key events[{i}].{sorted(set(e) - allowed)[0]!r}")
            k = e.get("kind")
            if k not in EVENT_KINDS:
                raise ModeError(f"events[{i}].kind must be one of {EVENT_KINDS}, got {k!r}")
            if k == "crossings" and e.get("level") is None:
                raise ModeError(f"events[{i}] (crossings) needs 'level' (a number or 'median')")
            if k == "thresholds" and not e.get("levels"):
                raise ModeError(f"events[{i}] (thresholds) needs a non-empty 'levels' list")
            if k == "changes" and not (isinstance(e.get("threshold"), (int, float)) and e["threshold"] > 0):
                raise ModeError(f"events[{i}] (changes) needs 'threshold' > 0")
            if e.get("direction", "up") not in ("up", "down", "both"):
                raise ModeError(f"events[{i}].direction must be up/down/both")
        w = d["windows"]
        if w["basis"] not in ("data", "declared"):
            raise ModeError("windows.basis must be 'data' or 'declared'")
        if w["basis"] == "declared":
            if not (isinstance(w["width"], (int, float)) and isinstance(w["step"], (int, float)) and 0 < w["step"] <= w["width"]):
                raise ModeError("windows.basis 'declared' needs 0 < windows.step <= windows.width")
        else:
            if not (w["samples_per_window"] >= 8 and 0 < w["step_fraction"] <= 1 and w["interval_window_isi"] > 0):
                raise ModeError("windows (data basis): samples_per_window >= 8, 0 < step_fraction <= 1, interval_window_isi > 0")
        if d["weights"]["basis"] not in ("auto", "physical", "observed"):
            raise ModeError("weights.basis must be auto/physical/observed")
        for ch, b in d["weights"]["per_channel"].items():
            if b not in ("physical", "observed"):
                raise ModeError(f"weights.per_channel[{ch!r}] must be physical/observed")
        L = d["levels"]
        if not isinstance(L["relation_nodes"], int) or L["relation_nodes"] < 0:
            raise ModeError("levels.relation_nodes must be an int k >= 0 (number of L^k levels)")
        if L["coupling"] and not (L["dynamics"] and L["variance"]):
            raise ModeError("levels.coupling needs levels.dynamics and levels.variance")
        if (L["relation_nodes"] or L["dynamics"]) and not L["relations"]:
            raise ModeError("levels.relation_nodes / levels.dynamics need levels.relations")
        if not L["tuples"]:
            raise ModeError("levels.tuples is the base level and cannot be disabled")
        bad = set(d["relation_types"]) - set(RELATION_TYPES)
        if bad:
            raise ModeError(f"unknown relation_types {sorted(bad)}; allowed: {RELATION_TYPES}")
        if d["availability_enforcement"] not in ("gate", "check", "strict"):
            raise ModeError("availability_enforcement must be gate/check/strict")
        if d["out_of_bounds"] not in ("refuse", "absent"):
            raise ModeError("out_of_bounds must be 'refuse' or 'absent'")
        if not (isinstance(d["tick"], float) and d["tick"] > 0):
            raise ModeError("tick must be a positive float (seconds, or axis units in index mode)")
        if "detector" in d:
            if d["detector"] not in DETECTORS:
                raise ModeError(f"detector must be one of {DETECTORS}, got {d['detector']!r}")
            m = d.get("multipliers", {})
            if set(m) - set(SLICE_PARTS) or not all(isinstance(v, (int, float)) and v > 0 for v in m.values()):
                raise ModeError(f"multipliers: positive numbers for parts {SLICE_PARTS} only")
        elif "multipliers" in d:
            raise ModeError("multipliers need detector 'slice'")


def _fill(d: dict) -> dict:
    if d["primary_index"].get("kind") == "selected_index":
        d["primary_index"] = {**INDEX_DEFAULTS, **d["primary_index"]}
    d["relation_types"] = sorted(set(d["relation_types"]), key=RELATION_TYPES.index) if set(d["relation_types"]) <= set(RELATION_TYPES) else d["relation_types"]
    return d


def _pop_detector(d: dict[str, Any]) -> dict[str, Any]:
    """Remove the detector keys from a mode dict (they are not part of the windowed DEFAULT)."""
    out: dict[str, Any] = {}
    for k in ("detector", "multipliers"):
        if k in d:
            out[k] = d.pop(k)
    return out


def _with_detector(d: dict[str, Any], det: dict[str, Any]) -> dict[str, Any]:
    """Record a non-default detector; the windowed default adds nothing (legacy mode hashes unchanged)."""
    if det.get("detector", "windowed") != "windowed":
        d["detector"] = det["detector"]
        d["multipliers"] = {k: float(v) for k, v in dict(det.get("multipliers", {})).items()}
    elif det.get("multipliers"):
        d["multipliers"] = det["multipliers"]   # rejected by _self_check
    return d
