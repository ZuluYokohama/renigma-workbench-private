"""Typed port definitions and validation rules for EquationGraph."""
from __future__ import annotations

from typing import Final, Literal

PortName = Literal[
    "ensemble",
    "points",
    "target",
    "affinity",
    "laplacian",
    "transition",
    "embedding",
    "partition",
    "complex",
    "relation_map",
    "prediction",
]

ENSEMBLE: Final[PortName] = "ensemble"
POINTS: Final[PortName] = "points"
TARGET: Final[PortName] = "target"
AFFINITY: Final[PortName] = "affinity"
LAPLACIAN: Final[PortName] = "laplacian"
TRANSITION: Final[PortName] = "transition"
EMBEDDING: Final[PortName] = "embedding"
PARTITION: Final[PortName] = "partition"
COMPLEX: Final[PortName] = "complex"
RELATION_MAP: Final[PortName] = "relation_map"
PREDICTION: Final[PortName] = "prediction"

ALL_PORTS: tuple[PortName, ...] = (
    ENSEMBLE,
    POINTS,
    TARGET,
    AFFINITY,
    LAPLACIAN,
    TRANSITION,
    EMBEDDING,
    PARTITION,
    COMPLEX,
    RELATION_MAP,
    PREDICTION,
)
