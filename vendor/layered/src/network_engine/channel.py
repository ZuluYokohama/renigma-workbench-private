"""Channels: named, typed, unit-carrying measurement components.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .errors import RangeError, FiniteError, SchemaError
from .manifold import Manifold, EUCLIDEAN
from .units import Unit, ONE

DTYPES = {"float64": np.float64, "float32": np.float32, "complex128": np.complex128,
          "int64": np.int64, "bool": np.bool_}


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    unit: Unit = ONE
    dtype: str = "float64"
    shape: tuple = ()                    # per-sample shape
    lo: Optional[float] = None           # declared lower bound (saturation level), in `unit`
    hi: Optional[float] = None           # declared upper bound
    range_mode: str = "componentwise"    # "componentwise" | "modulus" (complex / vector norm)
    range_tol: float = 1e-9              # relative tolerance for "at bound" and "beyond bound"
    manifold: Manifold = EUCLIDEAN
    description: str = ""

    def __post_init__(self):
        if self.dtype not in DTYPES:
            raise SchemaError(f"{self.name}: unknown dtype {self.dtype}")
        if self.lo is not None and self.hi is not None and not self.lo < self.hi:
            raise SchemaError(f"{self.name}: need lo < hi")
        if self.manifold.kind != "euclidean":
            k = int(np.prod(self.shape)) if self.shape else 1
            if k != self.manifold.ambient_dim:
                raise SchemaError(f"{self.name}: shape {self.shape} != manifold ambient dim {self.manifold.ambient_dim}")
        if self.dtype == "complex128" and self.range_mode == "componentwise" and (self.lo is not None or self.hi is not None):
            raise SchemaError(f"{self.name}: complex channels must use range_mode='modulus'")

    @property
    def is_complex(self) -> bool:
        return self.dtype == "complex128"

    # -- invariants -----------------------------------------------------------
    def _bounded_values(self, x: np.ndarray) -> np.ndarray:
        if self.range_mode == "modulus":
            return np.abs(x) if x.ndim == 1 else np.linalg.norm(x.reshape(x.shape[0], -1), axis=1)
        return x

    def _tols(self):
        span = (self.hi - self.lo) if (self.lo is not None and self.hi is not None) else 1.0
        return self.range_tol * max(abs(span), 1.0)

    def check(self, x: np.ndarray, n: int) -> None:
        if x.shape != (n,) + tuple(self.shape):
            raise SchemaError(f"channel {self.name!r}: shape {x.shape} != {(n,) + tuple(self.shape)}")
        if x.dtype != DTYPES[self.dtype]:
            raise SchemaError(f"channel {self.name!r}: dtype {x.dtype} != {self.dtype}")
        if x.dtype.kind in "fc" and not np.all(np.isfinite(x)):
            i = np.argwhere(~np.isfinite(x))[0]
            raise FiniteError(f"channel {self.name!r}: non-finite value at {tuple(i)}")
        v = self._bounded_values(x)
        tol = self._tols()
        if self.lo is not None and np.any(v < self.lo - tol):
            raise RangeError(f"channel {self.name!r}: value {v.min():.6g} below declared lo {self.lo:g}")
        if self.hi is not None and np.any(v > self.hi + tol):
            raise RangeError(f"channel {self.name!r}: value {v.max():.6g} above declared hi {self.hi:g}")
        self.manifold.check(x, self.name)

    def saturation(self, x: np.ndarray) -> np.ndarray:
        """Boolean array, same shape as the bounded values: sample at a declared bound."""
        v = self._bounded_values(x)
        tol = self._tols()
        f = np.zeros(v.shape, bool)
        if self.lo is not None:
            f |= v <= self.lo + tol
        if self.hi is not None:
            f |= v >= self.hi - tol
        return f

    def to_json(self) -> dict:
        return {"name": self.name, "unit": self.unit.to_json(), "dtype": self.dtype, "shape": list(self.shape),
                "lo": self.lo, "hi": self.hi, "range_mode": self.range_mode, "range_tol": self.range_tol,
                "manifold": self.manifold.to_json(), "description": self.description}

    @staticmethod
    def from_json(d: dict) -> "ChannelSpec":
        m = d.get("manifold", {"kind": "euclidean", "ambient_dim": 1, "tol": 1e-6})
        return ChannelSpec(d["name"], Unit.from_json(d["unit"]), d.get("dtype", "float64"), tuple(d.get("shape", [])),
                           d.get("lo"), d.get("hi"), d.get("range_mode", "componentwise"), d.get("range_tol", 1e-9),
                           Manifold(m["kind"], m["ambient_dim"], m["tol"]), d.get("description", ""))
