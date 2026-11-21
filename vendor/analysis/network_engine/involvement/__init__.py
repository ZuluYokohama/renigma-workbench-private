"""Subsystem Involvement, Rig Activity Barcodes & Condition Alerts (Milestone 3).

Features 14-18 in SPEC-NAE-001 / PROJECT.md:
- F14: Subsystem Involvement Trajectories W_G(t) across S1-S5
- F15: 12 Physical Bridge Ledgers (Weight W_a vs Relational Mismatch |Delta z_a|)
- F16: 1-Hz Rig Activity Barcode Decoder & False Alarm Suppression
- F17: Structural Condition Alert Classifier & Depth Diagnostics
- F18: Microsecond Execution Benchmark (<= 2.77 us/tick, <= 250 ms full log, <= 236 KB cache)
"""
from __future__ import annotations

from network_engine.involvement.trajectories import (
    InvolvementTrajectory,
    CANONICAL_SUBSETS,
    STANDARD_SUBSETS,
    SUBSET_NAMES,
    EMPIRICAL_BASELINE_WEIGHTS,
    DEFAULT_BASELINE_WEIGHTS,
    compute_subsystem_weights,
    compute_involvement_trajectories,
    compute_involvement_trajectories_vectorized,
)
from network_engine.involvement.bridges import (
    BridgeSpec,
    BRIDGES_12,
    BridgeLedger,
    BridgeLedgerSeries,
    BridgeLedgerTimeline,
    compute_bridge_mismatches,
    compute_bridge_ledgers,
    compute_bridge_ledgers_vectorized,
)
from network_engine.involvement.barcodes import (
    ActivityState,
    ActivityDecoderConfig,
    ActivityTimeline,
    STATE_ROTARY_DRILLING,
    STATE_CIRCULATING,
    STATE_REAMING,
    STATE_CONNECTION,
    STATE_TRIPPING,
    EMPIRICAL_ACTIVITY_PERCENTAGES,
    ACTIVITY_ALIASES,
    canonicalize_activity_state,
    decode_rig_activity_sample,
    decode_activity_timeline,
    decode_activity_barcode_vectorized,
    decode_activity_from_involvement,
)
from network_engine.involvement.conditions import (
    ConditionState,
    ConditionClassifierConfig,
    ConditionEvent,
    ConditionTimeline,
    STATE_NOMINAL,
    STATE_HYDRAULIC_ROTARY_BREAK,
    STATE_PACK_OFF,
    STATE_STICK_SLIP,
    EMPIRICAL_CONDITION_PERCENTAGES,
    CONDITION_ALIASES,
    canonicalize_condition_state,
    classify_condition_state,
    classify_condition_timeline,
    classify_conditions_vectorized,
)

__all__ = [
    # Trajectories
    "InvolvementTrajectory",
    "CANONICAL_SUBSETS",
    "STANDARD_SUBSETS",
    "SUBSET_NAMES",
    "EMPIRICAL_BASELINE_WEIGHTS",
    "DEFAULT_BASELINE_WEIGHTS",
    "compute_subsystem_weights",
    "compute_involvement_trajectories",
    "compute_involvement_trajectories_vectorized",
    # Bridges
    "BridgeSpec",
    "BRIDGES_12",
    "BridgeLedger",
    "BridgeLedgerSeries",
    "BridgeLedgerTimeline",
    "compute_bridge_mismatches",
    "compute_bridge_ledgers",
    "compute_bridge_ledgers_vectorized",
    # Barcodes
    "ActivityState",
    "ActivityDecoderConfig",
    "ActivityTimeline",
    "STATE_ROTARY_DRILLING",
    "STATE_CIRCULATING",
    "STATE_REAMING",
    "STATE_CONNECTION",
    "STATE_TRIPPING",
    "EMPIRICAL_ACTIVITY_PERCENTAGES",
    "ACTIVITY_ALIASES",
    "canonicalize_activity_state",
    "decode_rig_activity_sample",
    "decode_activity_timeline",
    "decode_activity_barcode_vectorized",
    "decode_activity_from_involvement",
    # Conditions
    "ConditionState",
    "ConditionClassifierConfig",
    "ConditionEvent",
    "ConditionTimeline",
    "STATE_NOMINAL",
    "STATE_HYDRAULIC_ROTARY_BREAK",
    "STATE_PACK_OFF",
    "STATE_STICK_SLIP",
    "EMPIRICAL_CONDITION_PERCENTAGES",
    "CONDITION_ALIASES",
    "canonicalize_condition_state",
    "classify_condition_state",
    "classify_condition_timeline",
    "classify_conditions_vectorized",
]
