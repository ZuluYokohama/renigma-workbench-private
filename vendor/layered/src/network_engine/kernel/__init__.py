"""Kernel: declared data in, network out, under a user-chosen mode.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from .mode import Mode, ModeError, PRESETS, RELATION_TYPES, EVENT_KINDS
from .pipeline import run, NetworkResult, register_map, MAPS, OPERATORS, PIPELINE, KERNEL_VERSION

__all__ = ["run", "Mode", "ModeError", "PRESETS", "NetworkResult", "register_map", "MAPS", "OPERATORS",
           "PIPELINE", "RELATION_TYPES", "EVENT_KINDS", "KERNEL_VERSION"]
