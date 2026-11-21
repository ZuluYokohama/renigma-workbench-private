"""Streams: time-ordered records from one clock.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .channel import ChannelSpec, DTYPES
from .errors import TimeAxisError, FiniteError, ClockError, SchemaError
from .units import Unit, SECOND

PLANCK_TIME_S = 5.391247e-44  # CODATA 2018 value; a resolution floor, not a grid


@dataclass(frozen=True)
class ClockRelation:
    """Declared affine map between clocks: t_dst = offset + rate * t_src (seconds).
    `uncertainty_s` is carried, not propagated; consumers must decide if it is acceptable."""
    src: str
    dst: str
    offset_s: float = 0.0
    rate: float = 1.0
    uncertainty_s: float = 0.0

    def apply(self, t_src_s: np.ndarray) -> np.ndarray:
        return self.offset_s + self.rate * np.asarray(t_src_s)


@dataclass
class Stream:
    name: str
    clock: str
    t: np.ndarray
    channels: tuple
    data: dict
    time_unit: Unit = SECOND
    resolution_floor_s: float = PLANCK_TIME_S
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t = np.array(self.t)                     # private copy
        self.data = {k: np.array(v) for k, v in dict(self.data).items()}
        self.channels = tuple(self.channels)
        self.validate()
        self.t.setflags(write=False)           # time axis is immutable once validated
        for k in self.data:
            self.data[k].setflags(write=False)

    # -- invariants -----------------------------------------------------------
    def validate(self) -> None:
        if not self.time_unit.same_dims(SECOND):
            raise TimeAxisError(f"{self.name}: time unit must have dimension s, got [{self.time_unit.dim_str()}]")
        t = self.t
        if t.ndim != 1 or t.dtype != np.float64:
            raise TimeAxisError(f"{self.name}: t must be 1-D float64")
        if not np.all(np.isfinite(t)):
            raise FiniteError(f"{self.name}: non-finite time value")
        if len(t) > 1:
            dt = np.diff(t)
            if np.any(dt <= 0):
                raise TimeAxisError(f"{self.name}: time not strictly increasing at index {int(np.argmax(dt <= 0)) + 1}")
            floor = self.resolution_floor_s / self.time_unit.scale
            if dt.min() < floor:
                raise TimeAxisError(f"{self.name}: step {dt.min():.3e} below resolution floor {floor:.3e} ({self.time_unit.symbol})")
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise SchemaError(f"{self.name}: duplicate channel names")
        if set(names) != set(self.data):
            raise SchemaError(f"{self.name}: channels {sorted(names)} != data keys {sorted(self.data)}")
        for c in self.channels:
            c.check(np.asarray(self.data[c.name]), len(t))

    @property
    def n(self) -> int:
        return len(self.t)

    def spec(self, name: str) -> ChannelSpec:
        for c in self.channels:
            if c.name == name:
                return c
        raise SchemaError(f"{self.name}: no channel {name!r}")

    def effective_time_resolution_s(self) -> float:
        """max(declared floor, float64 spacing at max |t|): the floor actually attainable."""
        ulp = float(np.spacing(np.max(np.abs(self.t)))) if self.n else 0.0
        return max(self.resolution_floor_s, ulp * self.time_unit.scale)

    def saturation(self) -> dict:
        return {c.name: c.saturation(self.data[c.name]) for c in self.channels if c.lo is not None or c.hi is not None}

    # -- construction helpers (always return new, validated streams) -----------
    def with_channels(self, specs, arrays: dict, name: Optional[str] = None) -> "Stream":
        data = dict(self.data)
        data.update(arrays)
        return Stream(name or self.name, self.clock, self.t, self.channels + tuple(specs), data,
                      self.time_unit, self.resolution_floor_s, dict(self.meta))

    def slice(self, i0: int, i1: int) -> "Stream":
        """Restriction to the sample interval [i0, i1) (the sheaf restriction map)."""
        return Stream(self.name, self.clock, self.t[i0:i1].copy(), self.channels,
                      {k: v[i0:i1].copy() for k, v in self.data.items()}, self.time_unit, self.resolution_floor_s, dict(self.meta))

    def time_in_clock(self, clock: str, relations=()) -> np.ndarray:
        """This stream's times (seconds) expressed on `clock`. Raises ClockError without a relation."""
        ts = self.t * self.time_unit.scale
        if clock == self.clock:
            return ts
        for r in relations:
            if r.src == self.clock and r.dst == clock:
                return r.apply(ts)
        raise ClockError(f"no declared relation from clock {self.clock!r} to {clock!r}")

    def align(self, target: "Stream", channel_names=None, relations=(), method: str = "linear") -> dict:
        """Resample channels of self onto target's time axis. Same clock id or declared
        relation required. Manifold channels use manifold-aware interpolation.
        Returns {name: array} plus key '__inside__' (bool mask of target samples within self's span)."""
        ts = self.time_in_clock(target.clock, relations)
        tt = target.t * target.time_unit.scale
        out = {}
        for c in self.channels:
            if channel_names is not None and c.name not in channel_names:
                continue
            x = self.data[c.name]
            if method == "previous":
                idx = np.clip(np.searchsorted(ts, tt, side="right") - 1, 0, self.n - 1)
                out[c.name] = x[idx]
            elif c.manifold.kind != "euclidean":
                out[c.name] = c.manifold.interpolate(ts, x, tt).reshape((len(tt),) + tuple(c.shape))
            else:
                flat = x.reshape(self.n, -1)
                cols = [np.interp(tt, ts, flat[:, j].real) + (1j * np.interp(tt, ts, flat[:, j].imag) if c.is_complex else 0)
                        for j in range(flat.shape[1])]
                out[c.name] = np.stack(cols, axis=1).reshape((len(tt),) + tuple(c.shape)).astype(DTYPES[c.dtype])
        out["__inside__"] = (tt >= ts[0]) & (tt <= ts[-1])
        return out

    # -- "tensor of tuples" view and serialization --------------------------------
    def to_structured(self) -> np.ndarray:
        fields = [("t", np.float64)] + [(c.name, DTYPES[c.dtype], tuple(c.shape)) for c in self.channels]
        arr = np.empty(self.n, dtype=fields)
        arr["t"] = self.t
        for c in self.channels:
            arr[c.name] = self.data[c.name]
        return arr

    def to_json(self, include_data: bool = True) -> dict:
        d = {"name": self.name, "clock": self.clock, "time_unit": self.time_unit.to_json(),
             "resolution_floor_s": self.resolution_floor_s, "n": self.n,
             "channels": [c.to_json() for c in self.channels], "meta": self.meta}
        if include_data:
            d["t"] = self.t.tolist()
            d["data"] = {}
            for c in self.channels:
                x = self.data[c.name]
                d["data"][c.name] = ({"re": x.real.tolist(), "im": x.imag.tolist()} if c.is_complex else x.tolist())
        return d

    @staticmethod
    def from_json(d: dict) -> "Stream":
        chans = tuple(ChannelSpec.from_json(c) for c in d["channels"])
        data = {}
        for c in chans:
            v = d["data"][c.name]
            data[c.name] = (np.array(v["re"]) + 1j * np.array(v["im"]) if c.is_complex else np.array(v)).astype(DTYPES[c.dtype])
        return Stream(d["name"], d["clock"], np.array(d["t"], float), chans, data, Unit.from_json(d["time_unit"]),
                      d.get("resolution_floor_s", PLANCK_TIME_S), d.get("meta", {}))
