"""Physical units and unit checking.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import re

from .errors import UnitError

BASE = ("m", "kg", "s", "A", "K", "mol", "cd")


def _frac_tuple(xs) -> tuple:
    return tuple(Fraction(x).limit_denominator(1000) for x in xs)


@dataclass(frozen=True)
class Unit:
    dims: tuple = (0, 0, 0, 0, 0, 0, 0)  # exponents over BASE (Fractions)
    scale: float = 1.0                    # multiply value by scale to get coherent SI
    extra: tuple = ()                     # sorted ((name, exponent), ...) extension dims
    symbol: str = ""

    def __post_init__(self):
        if len(self.dims) != 7:
            raise UnitError("dims must have 7 entries (SI base dimensions)")
        object.__setattr__(self, "dims", _frac_tuple(self.dims))
        ex = tuple(sorted((str(k), Fraction(v)) for k, v in dict(self.extra).items() if Fraction(v) != 0))
        object.__setattr__(self, "extra", ex)
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise UnitError(f"scale must be finite and > 0, got {self.scale}")

    # --- group operations -------------------------------------------------
    def __mul__(self, o: "Unit") -> "Unit":
        ex = dict(self.extra)
        for k, v in o.extra:
            ex[k] = ex.get(k, 0) + v
        return Unit(tuple(a + b for a, b in zip(self.dims, o.dims)), self.scale * o.scale, tuple(ex.items()),
                    f"({self.symbol})*({o.symbol})")

    def __truediv__(self, o: "Unit") -> "Unit":
        return self * o ** -1

    def __pow__(self, p) -> "Unit":
        p = Fraction(p)
        return Unit(tuple(a * p for a in self.dims), self.scale ** float(p),
                    tuple((k, v * p) for k, v in self.extra), f"({self.symbol})^{p}")

    # --- comparisons ------------------------------------------------------
    def same_dims(self, o: "Unit") -> bool:
        return self.dims == o.dims and self.extra == o.extra

    def factor_to(self, o: "Unit") -> float:
        """Multiplier converting a value in self to a value in o. Raises on dim mismatch."""
        if not self.same_dims(o):
            raise UnitError(f"incompatible dimensions: [{self.dim_str()}] vs [{o.dim_str()}]")
        return self.scale / o.scale

    @property
    def dimensionless(self) -> bool:
        return all(d == 0 for d in self.dims) and not self.extra

    def dim_str(self) -> str:
        parts = [f"{b}^{d}" if d != 1 else b for b, d in zip(BASE, self.dims) if d != 0]
        parts += [f"{k}^{v}" if v != 1 else k for k, v in self.extra]
        return " ".join(parts) or "1"

    # --- serialization ----------------------------------------------------
    def to_json(self) -> dict:
        return {"dims": {b: str(d) for b, d in zip(BASE, self.dims) if d != 0},
                "extra": {k: str(v) for k, v in self.extra}, "scale": self.scale, "symbol": self.symbol}

    @staticmethod
    def from_json(d: dict) -> "Unit":
        dims = tuple(Fraction(d.get("dims", {}).get(b, "0")) for b in BASE)
        return Unit(dims, float(d.get("scale", 1.0)), tuple((k, Fraction(v)) for k, v in d.get("extra", {}).items()),
                    d.get("symbol", ""))

    def __repr__(self):
        return f"Unit({self.symbol or self.dim_str()}; dims=[{self.dim_str()}], scale={self.scale:g})"


def _u(dims, scale=1.0, sym="", extra=()):
    return Unit(tuple(dims), scale, extra, sym)


ONE = _u((0,) * 7, 1.0, "1")
_REG = {
    "1": ONE,
    "m": _u((1, 0, 0, 0, 0, 0, 0), 1, "m"), "g": _u((0, 1, 0, 0, 0, 0, 0), 1e-3, "g"),
    "s": _u((0, 0, 1, 0, 0, 0, 0), 1, "s"), "A": _u((0, 0, 0, 1, 0, 0, 0), 1, "A"),
    "K": _u((0, 0, 0, 0, 1, 0, 0), 1, "K"), "mol": _u((0, 0, 0, 0, 0, 1, 0), 1, "mol"),
    "cd": _u((0, 0, 0, 0, 0, 0, 1), 1, "cd"),
    "rad": _u((0,) * 7, 1, "rad"), "deg": _u((0,) * 7, math.pi / 180, "deg"),
    "Hz": _u((0, 0, -1, 0, 0, 0, 0), 1, "Hz"), "N": _u((1, 1, -2, 0, 0, 0, 0), 1, "N"),
    "Pa": _u((-1, 1, -2, 0, 0, 0, 0), 1, "Pa"), "J": _u((2, 1, -2, 0, 0, 0, 0), 1, "J"),
    "W": _u((2, 1, -3, 0, 0, 0, 0), 1, "W"), "V": _u((2, 1, -3, -1, 0, 0, 0), 1, "V"),
    "T": _u((0, 1, -2, -1, 0, 0, 0), 1, "T"), "min": _u((0, 0, 1, 0, 0, 0, 0), 60, "min"),
    "h": _u((0, 0, 1, 0, 0, 0, 0), 3600, "h"),
}
# strict-angle variants: angle as an extension dimension
_REG["rad_a"] = _u((0,) * 7, 1, "rad_a", (("angle", 1),))
_REG["deg_a"] = _u((0,) * 7, math.pi / 180, "deg_a", (("angle", 1),))
_PREFIX = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3, "M": 1e6, "G": 1e9}
_TOK = re.compile(r"^([A-Za-z_]+)(?:\^(-?\d+(?:/\d+)?))?$")


def _symbol(tok: str) -> Unit:
    if tok in _REG:
        return _REG[tok]
    if len(tok) > 1 and tok[0] in _PREFIX and tok[1:] in _REG:
        b = _REG[tok[1:]]
        return Unit(b.dims, b.scale * _PREFIX[tok[0]], b.extra, tok)
    raise UnitError(f"unknown unit symbol {tok!r}")


def parse(expr: str) -> Unit:
    """Parse space-separated factors like 'm s^-2', 'kg m^2 s^-2', 'uT', 'deg s^-1'."""
    expr = expr.strip()
    if expr in ("", "1"):
        return ONE
    out = ONE
    for tok in expr.split():
        m = _TOK.match(tok)
        if not m:
            raise UnitError(f"bad unit token {tok!r}")
        out = out * (_symbol(m.group(1)) ** Fraction(m.group(2) or 1))
    return Unit(out.dims, out.scale, out.extra, expr)


SECOND = parse("s")
