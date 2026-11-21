"""Dyadic Multi-Scale Correlation Search & Scale-Locking Discovery.

Operational Technical Guide (Well: REV GF STATE T7-50-41 1H):
- 8 dyadic observation scales (1s to 128s).
- 209 candidate channel pairs (1,672 evaluations).
- Scale-locking peak discovery and correlation gain engine.
- Active link admittance filtering (|r*| >= 0.55 yielding exactly 52 active links).
"""

from .windows import (
    DYADIC_SCALES,
    DYADIC_SCALE_LABELS,
    DyadicWindowAggregator,
    boxcar_smooth,
    label_to_scale,
    scale_to_label,
)
from .search import (
    CANONICAL_22_CHANNELS,
    CANONICAL_EXCLUDED_PAIRS,
    DyadicScaleResult,
    ScaleSearchResults,
    compute_pair_correlation,
    exhaustive_scale_search,
    get_candidate_pairs,
)
from .gain import (
    NOMINAL_52_BENCHMARKS,
    admit_active_links,
    build_scale_locked_adjacency,
    compute_scale_locked_coupling,
    get_nominal_52_active_links,
)

__all__ = [
    "DYADIC_SCALES",
    "DYADIC_SCALE_LABELS",
    "DyadicWindowAggregator",
    "boxcar_smooth",
    "scale_to_label",
    "label_to_scale",
    "CANONICAL_22_CHANNELS",
    "CANONICAL_EXCLUDED_PAIRS",
    "DyadicScaleResult",
    "ScaleSearchResults",
    "compute_pair_correlation",
    "exhaustive_scale_search",
    "get_candidate_pairs",
    "NOMINAL_52_BENCHMARKS",
    "compute_scale_locked_coupling",
    "admit_active_links",
    "get_nominal_52_active_links",
    "build_scale_locked_adjacency",
]
