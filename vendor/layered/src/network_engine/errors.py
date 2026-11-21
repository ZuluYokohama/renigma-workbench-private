"""Exceptions raised when data or declarations break a rule.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""


class InvariantError(ValueError):
    """Base class: a declared invariant does not hold."""


class UnitError(InvariantError):
    """Dimension vectors disagree where they must match."""


class RangeError(InvariantError):
    """A value lies outside its channel's declared bounds (beyond tolerance)."""


class FiniteError(InvariantError):
    """NaN or infinity where a finite value is required."""


class TimeAxisError(InvariantError):
    """Time axis not strictly increasing, wrong unit, or below resolution floor."""


class ManifoldError(InvariantError):
    """A manifold-valued sample violates its constraint (e.g. |q| != 1)."""


class CausalOrderError(InvariantError):
    """Declared event relations are not acyclic (not a partial order)."""


class ClockError(InvariantError):
    """Data from different clocks combined without a declared clock relation."""


class SchemaError(InvariantError):
    """Structural mismatch: shapes, dtypes, missing channels."""
