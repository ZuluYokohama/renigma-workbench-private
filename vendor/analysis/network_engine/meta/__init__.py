"""Meta-Controller, Budgeting, Split-Stability, Consensus & HMAC Sealing (Features 23 & 24)."""

from .budget import ScanBudget
from .consensus import (
    ConsensusEdge,
    ConsensusNetwork,
    build_consensus_network,
)
from .seal import (
    EvidenceSeal,
    canonical_json_seal,
    canonical_serialize,
    compute_key_id,
    create_evidence_seal,
    verify_evidence_seal,
    verify_json_seal,
)
from .stability import (
    SplitStabilityResult,
    compute_correlation_matrix,
    compute_network_stability,
    matrix_upper_tri_vector,
    rank_corr,
    recursive_split_stability,
    split_half_stability,
)

__all__ = [
    "ScanBudget",
    "ConsensusEdge",
    "ConsensusNetwork",
    "build_consensus_network",
    "EvidenceSeal",
    "canonical_json_seal",
    "canonical_serialize",
    "compute_key_id",
    "create_evidence_seal",
    "verify_evidence_seal",
    "verify_json_seal",
    "SplitStabilityResult",
    "compute_correlation_matrix",
    "compute_network_stability",
    "matrix_upper_tri_vector",
    "rank_corr",
    "recursive_split_stability",
    "split_half_stability",
]
