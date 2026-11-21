"""Declared, unit-checked derived channels.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from .channel import ChannelSpec
from .errors import UnitError, ClockError, SchemaError
from .stream import Stream
from .units import Unit


@dataclass(frozen=True)
class DerivedMap:
    name: str
    inputs: dict            # slot -> Unit expected
    outputs: tuple          # ChannelSpec, ...
    fn: Callable            # fn(t_seconds: ndarray, x: dict slot->ndarray in expected units, **params) -> dict out_name->ndarray
    kind: str = "pointwise" # "pointwise" | "causal"
    params: dict = field(default_factory=dict)
    description: str = ""

    def bind(self, stream: Stream, binding: dict) -> dict:
        if set(binding) != set(self.inputs):
            raise SchemaError(f"map {self.name!r}: binding slots {sorted(binding)} != inputs {sorted(self.inputs)}")
        x = {}
        for slot, chan in binding.items():
            spec = stream.spec(chan)
            want = self.inputs[slot]
            if not spec.unit.same_dims(want):
                raise UnitError(f"map {self.name!r}: slot {slot!r} expects [{want.dim_str()}], "
                                f"channel {chan!r} has [{spec.unit.dim_str()}]")
            f = spec.unit.factor_to(want)
            x[slot] = stream.data[chan] * f if f != 1.0 else stream.data[chan]
        return x

    def apply(self, stream: Stream, binding: dict, prefix: str = "") -> Stream:
        x = self.bind(stream, binding)
        out = self.fn(stream.t * stream.time_unit.scale, x, **self.params)
        specs = tuple(ChannelSpec(prefix + s.name, s.unit, s.dtype, s.shape, s.lo, s.hi, s.range_mode, s.range_tol,
                                  s.manifold, s.description) for s in self.outputs)
        if set(out) != {s.name for s in self.outputs}:
            raise SchemaError(f"map {self.name!r}: fn returned {sorted(out)}, declared {[s.name for s in self.outputs]}")
        return stream.with_channels(specs, {prefix + k: np.asarray(v) for k, v in out.items()})

    def apply_as_stream(self, stream: Stream, binding: dict, name: str) -> Stream:
        """Outputs as a separate stream on the same clock and time axis, so the map
        can be represented as an edge between tuples (see relations.derived)."""
        x = self.bind(stream, binding)
        out = self.fn(stream.t * stream.time_unit.scale, x, **self.params)
        if set(out) != {s.name for s in self.outputs}:
            raise SchemaError(f"map {self.name!r}: fn returned {sorted(out)}, declared {[s.name for s in self.outputs]}")
        return Stream(name, stream.clock, stream.t, self.outputs, {k: np.asarray(v) for k, v in out.items()},
                      stream.time_unit, stream.resolution_floor_s, {"derived_by": self.name})

    def check_causality(self, stream: Stream, binding: dict, cut: int, atol: float = 1e-12) -> bool:
        """Output on [0, cut) computed from the truncated stream equals the full-run output there."""
        full = self.apply(stream, binding)
        part = self.apply(stream.slice(0, cut), binding)
        return all(np.allclose(full.data[s.name][:cut], part.data[s.name], atol=atol, rtol=0) for s in self.outputs)


def combine(streams, relations=()) -> Stream:
    """Merge streams that share one clock and identical time arrays into one stream."""
    s0 = streams[0]
    for s in streams[1:]:
        if s.clock != s0.clock:
            raise ClockError(f"combine: clocks {s0.clock!r} and {s.clock!r} differ; align with a declared relation first")
        if s.n != s0.n or not np.array_equal(s.t * s.time_unit.scale, s0.t * s0.time_unit.scale):
            raise SchemaError("combine: time arrays differ; use Stream.align first")
    specs, data = [], {}
    for s in streams:
        specs += list(s.channels)
        data.update(s.data)
    return Stream(s0.name, s0.clock, s0.t, tuple(specs), data, s0.time_unit, s0.resolution_floor_s)


# --- algebraic maps with automatic unit propagation ------------------------
def product_map(name: str, a: Unit, b: Unit, out_name: str, **spec_kw) -> DerivedMap:
    return DerivedMap(name, {"a": a, "b": b}, (ChannelSpec(out_name, a * b, **spec_kw),),
                      lambda t, x: {out_name: x["a"] * x["b"]})


def quotient_map(name: str, a: Unit, b: Unit, out_name: str, **spec_kw) -> DerivedMap:
    return DerivedMap(name, {"a": a, "b": b}, (ChannelSpec(out_name, a / b, **spec_kw),),
                      lambda t, x: {out_name: x["a"] / x["b"]})


def sum_map(name: str, units: dict, out_name: str, **spec_kw) -> DerivedMap:
    """Sum of channels: all slots must share one dimension vector (checked here, at declaration)."""
    us = list(units.values())
    for u in us[1:]:
        if not u.same_dims(us[0]):
            raise UnitError(f"sum_map {name!r}: cannot add [{us[0].dim_str()}] and [{u.dim_str()}]")
    return DerivedMap(name, dict(units), (ChannelSpec(out_name, us[0], **spec_kw),),
                      lambda t, x: {out_name: sum(x[k] for k in units)})


def norm_map(name: str, u: Unit, out_name: str, **spec_kw) -> DerivedMap:
    return DerivedMap(name, {"v": u}, (ChannelSpec(out_name, u, **spec_kw),),
                      lambda t, x: {out_name: np.linalg.norm(x["v"], axis=-1)})
