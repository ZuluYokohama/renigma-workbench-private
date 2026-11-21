"""Layer 3: Ensemble shape coherence, prior adjacency validation, and InboundNetwork emission."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

from network_engine.core.checks import Check, assert_all_passed
from .ingest import AlignedFrame, RawSpec, ingest, MIN_ROWS
from .lift import ConfiguredNode, lift


@dataclass(frozen=True)
class InboundNetwork:
    """Configured subsystem ensemble bound to the relational graph's 'ensemble' port."""
    nodes: tuple[ConfiguredNode, ...]
    frame_index: np.ndarray
    calibration: np.ndarray    # bool mask (N_eff,)
    landmark_rows: np.ndarray  # int indices inside calibration rows
    alignment: str
    prior_adjacency: np.ndarray | None
    layer1_checks: tuple[Check, ...]
    layer2_checks: tuple[Check, ...]
    layer3_checks: tuple[Check, ...]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(n.id for n in self.nodes)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_rows(self) -> int:
        return int(len(self.calibration))

    @property
    def n_calibration(self) -> int:
        return int(self.calibration.sum())

    @property
    def all_checks(self) -> tuple[Check, ...]:
        return self.layer1_checks + self.layer2_checks + self.layer3_checks

    @property
    def holdout_mask(self) -> np.ndarray:
        """Alias for ~calibration (boolean mask of holdout evaluation rows)."""
        return ~self.calibration

    def slice_rows(self, row_indices: np.ndarray) -> "InboundNetwork":
        """Build an isolated sub-window network for recursive split-stability."""
        idx = np.asarray(row_indices, dtype=int)
        sub_specs = {
            n.id: RawSpec(values=n.state[idx], lift="raw", role=n.role)
            for n in self.nodes
        }
        return configure(
            sub_specs,
            calibration_frac=1.0,
            max_landmarks=min(len(idx), len(self.landmark_rows)),
            min_rows=16,
            _allow_full_calibration=True,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "subsystems": self.n_nodes,
            "subsystem_ids": list(self.ids),
            "rows": self.n_rows,
            "calibration_rows": self.n_calibration,
            "holdout_rows": int(self.n_rows - self.n_calibration),
            "landmark_vertices": int(len(self.landmark_rows)),
            "alignment": self.alignment,
            "has_prior_adjacency": self.prior_adjacency is not None,
            "nodes": [
                {
                    "id": n.id,
                    "role": n.role,
                    "lift": n.lift,
                    "native_dim": n.native_dim,
                    "lifted_dim": n.lifted_dim,
                }
                for n in self.nodes
            ],
            "checks": {
                "layer1_ingest": [c.as_dict() for c in self.layer1_checks],
                "layer2_lift": [c.as_dict() for c in self.layer2_checks],
                "layer3_project": [c.as_dict() for c in self.layer3_checks],
            },
        }


def project(
    frame: AlignedFrame,
    nodes: tuple[ConfiguredNode, ...],
    eff_index: np.ndarray,
    cal_mask: np.ndarray,
    lm_rows: np.ndarray,
    layer2_checks: tuple[Check, ...],
    *,
    prior_adjacency: np.ndarray | None = None,
) -> InboundNetwork:
    """Project lifted subsystems into verified InboundNetwork container."""
    k = len(nodes)
    ids = [n.id for n in nodes]
    prior = None
    prior_ok = True
    if prior_adjacency is not None:
        prior = np.asarray(prior_adjacency, dtype=float)
        if prior.shape != (k, k) or not np.isfinite(prior).all():
            raise ValueError(f"prior_adjacency must be a finite ({k}, {k}) matrix")
        prior_ok = bool(np.allclose(prior, prior.T) and not np.any(np.diag(prior) != 0) and np.all(prior >= 0))
        if not prior_ok:
            raise ValueError("prior_adjacency must be symmetric, non-negative, with zero diagonal")

    shapes_coherent = len({len(n.state) for n in nodes}) == 1 and len({len(n.landmarks) for n in nodes}) == 1
    unique_ids = len(set(ids)) == k
    layer3_checks = (
        Check("unique_node_identities", unique_ids, f"{k} distinct subsystem vertices"),
        Check("coherent_ensemble_shapes", shapes_coherent, f"all nodes share {len(eff_index)} rows and {len(lm_rows)} landmarks"),
        Check("prior_topology_valid", prior_ok, "no prior supplied" if prior is None else f"{k}x{k} symmetric prior"),
    )
    assert_all_passed(layer3_checks, context="Layer-3 Project")

    return InboundNetwork(
        nodes=nodes,
        frame_index=eff_index,
        calibration=cal_mask,
        landmark_rows=lm_rows,
        alignment=frame.alignment,
        prior_adjacency=prior,
        layer1_checks=frame.checks,
        layer2_checks=layer2_checks,
        layer3_checks=layer3_checks,
    )


def configure(
    sources: Mapping[str, Any],
    *,
    alignment: str = "hold",
    calibration_frac: float = 0.70,
    max_landmarks: int = 72,
    min_rows: int = MIN_ROWS,
    prior_adjacency: np.ndarray | None = None,
    _allow_full_calibration: bool = False,
) -> InboundNetwork:
    """Run all three inbound configuration layers (ingest -> lift -> project)."""
    frame = ingest(sources, alignment=alignment, min_rows=min_rows)
    nodes, eff_index, cal_mask, lm_rows, l2_checks = lift(
        frame,
        calibration_frac=calibration_frac,
        max_landmarks=max_landmarks,
        min_rows=min_rows,
        _allow_full_calibration=_allow_full_calibration,
    )
    return project(
        frame,
        nodes,
        eff_index,
        cal_mask,
        lm_rows,
        l2_checks,
        prior_adjacency=prior_adjacency,
    )
