"""ScanBudget and coarse-to-fine evaluation gating (Feature 23)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence, Tuple, Set


@dataclass
class ScanBudget:
    """Explicit resource bounds and evaluation ledger for meta-scan runs (F23).

    Supports both lightweight evaluation tracking (evals_consumed, saved_evals)
    and coarse-to-fine bounds for homology replanning.
    """
    total_evals_allocated: int = 1000
    evals_consumed: int = 0
    saved_evals: int = 0
    max_configurations: int = 128
    max_landmarks: int = 72
    max_homology_pairs: int = 15
    min_stability: float = 0.15
    split_depth: int = 1

    def __post_init__(self) -> None:
        if self.total_evals_allocated < 0:
            raise ValueError(f"total_evals_allocated must be >= 0, got {self.total_evals_allocated}")
        if self.evals_consumed < 0:
            raise ValueError(f"evals_consumed must be >= 0, got {self.evals_consumed}")
        if self.saved_evals < 0:
            raise ValueError(f"saved_evals must be >= 0, got {self.saved_evals}")
        if not (1 <= self.max_configurations <= 2048):
            raise ValueError(f"max_configurations must be in [1, 2048], got {self.max_configurations}")
        if not (12 <= self.max_landmarks <= 160):
            raise ValueError(f"max_landmarks must be in [12, 160], got {self.max_landmarks}")
        if not (0 <= self.max_homology_pairs <= 10000):
            raise ValueError(f"max_homology_pairs must be in [0, 10000], got {self.max_homology_pairs}")
        if not (-1.0 <= float(self.min_stability) < 1.0):
            raise ValueError(f"min_stability must lie in [-1.0, 1.0), got {self.min_stability}")
        if not (1 <= self.split_depth <= 3):
            raise ValueError(f"split_depth must be in [1, 3], got {self.split_depth}")

    def can_evaluate(self, count: int = 1) -> bool:
        """Checks if consuming `count` evaluations fits within remaining budget."""
        if count < 0:
            raise ValueError(f"Evaluation count cannot be negative: {count}")
        return (self.evals_consumed + count) <= self.total_evals_allocated

    def record_eval(self, count: int = 1) -> None:
        """Records `count` consumed evaluations on the ledger."""
        if count < 0:
            raise ValueError(f"Evaluation count cannot be negative: {count}")
        self.evals_consumed += count

    def record_saved(self, count: int = 1) -> None:
        """Records `count` bypassed or replanned evaluations on the ledger."""
        if count < 0:
            raise ValueError(f"Saved count cannot be negative: {count}")
        self.saved_evals += count

    @property
    def remaining_evals(self) -> int:
        """Evaluations remaining before budget exhaustion."""
        return max(0, self.total_evals_allocated - self.evals_consumed)

    def summary(self) -> dict[str, Any]:
        """Summary dictionary reporting consumption, savings, and limits."""
        return {
            "total_evals_allocated": self.total_evals_allocated,
            "evals_consumed": self.evals_consumed,
            "saved_evals": self.saved_evals,
            "remaining_evals": self.remaining_evals,
            "utilization_ratio": (
                self.evals_consumed / self.total_evals_allocated
                if self.total_evals_allocated > 0 else 0.0
            ),
            "max_configurations": self.max_configurations,
            "max_landmarks": self.max_landmarks,
            "max_homology_pairs": self.max_homology_pairs,
            "min_stability": self.min_stability,
            "split_depth": self.split_depth,
        }

    def as_dict(self) -> dict[str, Any]:
        return self.summary()

    def replan_homology_pairs(
        self,
        candidate_pairs: Sequence[Tuple[Any, Any]],
        priority_scores: Sequence[float] | None = None,
    ) -> Tuple[Set[Tuple[Any, Any]], int, bool]:
        """Restricts candidate pairs to max_homology_pairs and logs unlaunched pair savings.

        Returns:
            (admitted_pairs, saved_evals, replan_triggered)
        """
        total_pairs = len(candidate_pairs)
        if total_pairs <= self.max_homology_pairs or self.max_homology_pairs == 0:
            if self.max_homology_pairs == 0:
                self.record_saved(total_pairs)
                return set(), total_pairs, True
            return set(candidate_pairs), 0, False

        # Rank pairs by score if provided, else preserve order
        if priority_scores is not None and len(priority_scores) == total_pairs:
            scored = sorted(
                zip(priority_scores, candidate_pairs),
                key=lambda x: -float(x[0]),
            )
            chosen = {pair for _, pair in scored[: self.max_homology_pairs]}
        else:
            chosen = set(candidate_pairs[: self.max_homology_pairs])

        saved = total_pairs - len(chosen)
        self.record_saved(saved)
        return chosen, saved, True
