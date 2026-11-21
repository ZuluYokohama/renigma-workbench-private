"""JSON Schema export for the data types.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import os

FRAC = {"type": "string", "pattern": r"^-?\d+(/\d+)?$"}

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "urn:blake-jones:core:v0.1",
    "title": "Domain-agnostic time-indexed stream core",
    "type": "object",
    "properties": {
        "streams": {"type": "array", "items": {"$ref": "#/$defs/Stream"}},
        "maps": {"type": "array", "items": {"$ref": "#/$defs/DerivedMapDecl"}},
        "order": {"$ref": "#/$defs/CausalOrder"},
        "clock_relations": {"type": "array", "items": {"$ref": "#/$defs/ClockRelation"}},
        "selected_indices": {"type": "array", "items": {"$ref": "#/$defs/SelectedIndexDecl"}},
    },
    "required": ["streams"],
    "additionalProperties": False,
    "$defs": {
        "Unit": {
            "type": "object",
            "properties": {
                "dims": {"type": "object", "propertyNames": {"enum": ["m", "kg", "s", "A", "K", "mol", "cd"]},
                         "additionalProperties": FRAC},
                "extra": {"type": "object", "additionalProperties": FRAC},
                "scale": {"type": "number", "exclusiveMinimum": 0},
                "symbol": {"type": "string"},
            },
            "required": ["dims", "scale"], "additionalProperties": False,
            "x-invariants": ["value_SI = value * scale in coherent SI of dims", "affine units unsupported"],
        },
        "Manifold": {
            "type": "object",
            "properties": {"kind": {"enum": ["euclidean", "sphere", "unit_quaternion"]},
                           "ambient_dim": {"type": "integer", "minimum": 1},
                           "tol": {"type": "number", "exclusiveMinimum": 0}},
            "required": ["kind", "ambient_dim", "tol"], "additionalProperties": False,
            "x-invariants": ["sphere/unit_quaternion: | ||x|| - 1 | <= tol per sample"],
        },
        "ChannelSpec": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "unit": {"$ref": "#/$defs/Unit"},
                "dtype": {"enum": ["float64", "float32", "complex128", "int64", "bool"]},
                "shape": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                "lo": {"type": ["number", "null"]}, "hi": {"type": ["number", "null"]},
                "range_mode": {"enum": ["componentwise", "modulus"]},
                "range_tol": {"type": "number", "minimum": 0},
                "manifold": {"$ref": "#/$defs/Manifold"},
                "description": {"type": "string"},
            },
            "required": ["name", "unit", "dtype", "shape"], "additionalProperties": False,
            "x-invariants": ["lo < hi", "lo - tol <= value <= hi + tol", "finite", "manifold residual <= tol",
                             "complex => range_mode = modulus", "prod(shape) = manifold.ambient_dim if manifold"],
        },
        "Stream": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "clock": {"type": "string", "minLength": 1},
                "time_unit": {"$ref": "#/$defs/Unit"},
                "resolution_floor_s": {"type": "number", "exclusiveMinimum": 0},
                "n": {"type": "integer", "minimum": 0},
                "channels": {"type": "array", "items": {"$ref": "#/$defs/ChannelSpec"}},
                "t": {"type": "array", "items": {"type": "number"}},
                "data": {"type": "object", "additionalProperties": {"type": ["array", "object"]}},
                "meta": {"type": "object"},
            },
            "required": ["name", "clock", "time_unit", "channels"], "additionalProperties": False,
            "x-invariants": ["time_unit has dims s", "t strictly increasing, finite, steps >= resolution floor",
                             "len(t) = n = leading dim of every data array", "data keys = channel names"],
        },
        "ClockRelation": {
            "type": "object",
            "properties": {"src": {"type": "string"}, "dst": {"type": "string"}, "offset_s": {"type": "number"},
                           "rate": {"type": "number", "exclusiveMinimum": 0}, "uncertainty_s": {"type": "number", "minimum": 0}},
            "required": ["src", "dst"], "additionalProperties": False,
        },
        "DerivedMapDecl": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kind": {"enum": ["pointwise", "causal"]},
                "inputs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/Unit"}},
                "outputs": {"type": "array", "items": {"$ref": "#/$defs/ChannelSpec"}},
                "binding": {"type": "object", "additionalProperties": {"type": "string"}},
                "params": {"type": "object"}, "description": {"type": "string"},
            },
            "required": ["name", "kind", "inputs", "outputs"], "additionalProperties": False,
            "x-invariants": ["bound channel dims == slot dims (scale converted)", "outputs pass ChannelSpec invariants",
                             "causal: output on [0,k) unchanged by truncating input at k"],
        },
        "SelectedIndexDecl": {
            "type": "object",
            "properties": {"stream": {"type": "string"}, "channel": {"type": "string"},
                           "direction": {"enum": [1, -1]}, "flat_tol": {"type": "number", "minimum": 0}},
            "required": ["stream", "channel", "direction"], "additionalProperties": False,
            "x-invariants": ["channel is real scalar Euclidean", "invert only on strictly monotone spans",
                             "every reindexed point carries t"],
        },
        "CausalOrder": {
            "type": "object",
            "properties": {
                "lengths": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
                "relations": {"type": "array", "items": {
                    "type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer", "minimum": 0}],
                              "minItems": 2, "maxItems": 2}}},
            },
            "required": ["lengths", "relations"], "additionalProperties": False,
            "x-invariants": ["stream chains + relations acyclic", "indices in range", "irreflexive"],
        },
    },
}


# ---- v0.2 additions: events, intervals, relation nodes, snapshots, range basis
NUM_ARR = {"type": "array", "items": {"type": "number"}}
INT_ARR = {"type": "array", "items": {"type": "integer"}}
SCHEMA["$id"] = "urn:blake-jones:core:v0.2"
SCHEMA["properties"].update({
    "event_sets": {"type": "array", "items": {"$ref": "#/$defs/EventSet"}},
    "interval_matrices": {"type": "array", "items": {"$ref": "#/$defs/IntervalMatrix"}},
    "relation_nodes": {"$ref": "#/$defs/RelationNodes"},
    "snapshots": {"type": "array", "items": {"$ref": "#/$defs/Snapshot"}},
    "range_basis": {"type": "object", "additionalProperties": {"enum": ["physical", "observed"]}},
})
SCHEMA["$defs"].update({
    "EventSet": {"type": "object", "properties": {
        "source": {"type": "string"}, "clock": {"type": "string"}, "tick_s": {"type": "number", "exclusiveMinimum": 0},
        "ticks": INT_ARR, "marks": {"type": "object", "additionalProperties": {"type": "array"}}},
        "required": ["clock", "tick_s", "ticks"],
        "x-invariants": ["ticks non-decreasing int64", "all marks have len(ticks) entries", "only tick differences enter outputs"]},
    "IntervalMatrix": {"type": "object", "properties": {
        "rows": INT_ARR, "cols": INT_ARR, "D_ticks": INT_ARR, "shape": INT_ARR,
        "tick_s": {"type": "number", "exclusiveMinimum": 0}, "mode": {"type": "string"}},
        "required": ["rows", "cols", "D_ticks", "shape", "tick_s", "mode"],
        "x-invariants": ["D[i,j] = t_j - t_i in ticks", "causal: 0 < D <= W; symmetric: |D| <= W, i != j for same set",
                         "cross-clock only with a declared ClockRelation"]},
    "RelationNodes": {"type": "object", "properties": {
        "n_below": {"type": "integer", "minimum": 0}, "u": INT_ARR, "v": INT_ARR, "level": {"type": "integer", "minimum": 1},
        "data": {"type": "object", "additionalProperties": {"type": "array"}}},
        "required": ["n_below", "u", "v"],
        "x-invariants": ["one node per relation; adjacency iff shared endpoint", "dual (tuple graph) = stored endpoints"]},
    "Snapshot": {"type": "object", "properties": {
        "t0_rel_s": {"type": "number"}, "t1_rel_s": {"type": "number"},
        "values": {"type": "object", "additionalProperties": {"type": ["number", "null"]}}},
        "required": ["t0_rel_s", "t1_rel_s"], "x-invariants": ["t0 < t1, relative to first sample (shift-invariant)"]},
})


def map_decl(m, binding=None) -> dict:
    d = {"name": m.name, "kind": m.kind, "inputs": {k: u.to_json() for k, u in m.inputs.items()},
         "outputs": [s.to_json() for s in m.outputs], "description": m.description,
         "params": {k: v for k, v in m.params.items() if isinstance(v, (int, float, str, bool))}}
    if binding:
        d["binding"] = dict(binding)
    return d


def write(path: str) -> str:
    with open(path, "w") as f:
        json.dump(SCHEMA, f, indent=2)
    return path


if __name__ == "__main__":
    print(write(os.path.join(os.path.dirname(__file__), "core.schema.json")))
