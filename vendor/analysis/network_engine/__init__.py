"""Network Analysis Engine package.

A modular, high-performance relational network analysis engine supporting
generalized operator graphs, multi-scale dyadic correlation discovery,
structural involvement hierarchies, and cellular sheaf process stalks.
"""

from . import affinity, core, hierarchy, inbound, multiscale, spectral

__version__ = "0.1.0"

__all__ = [
    "affinity",
    "core",
    "hierarchy",
    "inbound",
    "multiscale",
    "spectral",
]
