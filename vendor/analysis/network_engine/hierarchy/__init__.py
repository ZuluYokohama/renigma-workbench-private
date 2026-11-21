"""4-Level Structural Hierarchy Engine & Degree CV Tightening.

Operational Technical Guide (Well: REV GF STATE T7-50-41 1H):
- Level 0 (L0): 22 active channels, 52 scale-locked links (Average degree 4.73, Degree CV = 0.6190)
- Level 1 (L1): 52 pairwise link nodes, 288 shared-hub junctions (Average degree 11.08, Degree CV = 0.4041)
- Level 2 (L2): 288 link-junction nodes, 3,423 triplet loops (Average degree 23.77, Degree CV = 0.2823)
- Level 3 (L3): 3,423 triplet nodes, 84,430 meta-connections (Average degree 49.33, Degree CV = 0.2067)
  stored using scipy.sparse.csr_matrix.
- Monotonic CV tightening: 0.6190 -> 0.4041 -> 0.2823 -> 0.2067 (> 65% dispersion drop).
"""

from .metrics import (
    compute_degree_cv,
    compute_degree_distribution,
    compute_mean_degree,
    verify_monotonic_cv_tightening,
)
from .levels import (
    HierarchyGraph,
    HierarchyLevel,
    build_4level_hierarchy,
)

__all__ = [
    "compute_degree_cv",
    "compute_degree_distribution",
    "compute_mean_degree",
    "verify_monotonic_cv_tightening",
    "HierarchyGraph",
    "HierarchyLevel",
    "build_4level_hierarchy",
]
