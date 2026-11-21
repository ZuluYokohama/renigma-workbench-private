"""Invariant Check model and assertion framework."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
import numpy as np


@dataclass(frozen=True)
class Check:
    """One named runtime check of a mathematical property or invariant."""
    name: str
    passed: bool
    detail: str = ""
    severity: str = "error"       # "error", "warning", "info"
    category: str = "invariant"   # "causal", "matrix", "spectral", "homology", "info"

    def as_dict(self) -> dict[str, Any]:
        return {
            "check": self.name,
            "passed": bool(self.passed),
            "detail": self.detail,
            "severity": self.severity,
            "category": self.category,
        }


class InvariantViolationError(ValueError):
    """Raised when one or more strict invariant checks fail."""
    def __init__(self, message: str, failed_checks: list[Check]):
        super().__init__(message)
        self.failed_checks = failed_checks


def assert_all_passed(checks: Iterable[Check], context: str = "") -> None:
    """Assert all error-severity checks passed, raising InvariantViolationError on failure."""
    failed = [c for c in checks if not c.passed and c.severity == "error"]
    if failed:
        details = "; ".join(f"{c.name} ({c.detail})" for c in failed)
        prefix = f"[{context}] " if context else ""
        raise InvariantViolationError(f"{prefix}Invariant checks failed: {details}", failed)


# --- Reusable Check Invariant Suites ---

def check_strictly_increasing(index: np.ndarray, name: str = "index") -> Check:
    idx = np.asarray(index)
    ok = bool(np.isfinite(idx).all() and len(idx) > 0 and (len(idx) == 1 or np.all(np.diff(idx) > 0)))
    min_step = float(np.min(np.diff(idx))) if len(idx) > 1 else 0.0
    return Check(f"{name}.strictly_increasing", ok, f"rows={len(idx)}, min_diff={min_step:.4e}", category="causal")


def check_causal_frame(raw_idx: np.ndarray, grid: np.ndarray, pos: np.ndarray) -> Check:
    no_underflow = not np.any(pos < 0)
    no_lookahead = not np.any(raw_idx[pos] > grid)
    ok = bool(no_underflow and no_lookahead)
    return Check("causal_frame_alignment", ok, f"rows={len(grid)}, no_future_lookahead={ok}", category="causal")


def check_symmetric_matrix(w: np.ndarray, upper_bound: float | None = 1.0, tol: float = 1e-12) -> list[Check]:
    w = np.asarray(w, dtype=float)
    sym = bool(np.allclose(w, w.T, atol=tol) and not np.any(np.abs(np.diag(w)) > tol))
    nonneg = bool(np.isfinite(w).all() and np.all(w >= -tol))
    gap = float(np.max(np.abs(w - w.T))) if len(w) else 0.0
    checks = [
        Check("symmetric_zero_diagonal", sym, f"shape={w.shape}, max|W-W^T|={gap:.2e}", category="matrix"),
        Check("nonnegative_finite_weights", nonneg, f"min={float(w.min()):.2e}, max={float(w.max()):.4f}" if len(w) else "empty", category="matrix"),
    ]
    if upper_bound is not None and len(w):
        checks.append(
            Check(
                "weights_bounded",
                bool(np.all(w <= upper_bound + 1e-9)),
                f"max weight {float(w.max()):.4f} <= {upper_bound}",
                category="matrix",
            )
        )
    return checks


def check_laplacian(lap: np.ndarray, w: np.ndarray, seed: int = 0) -> list[Check]:
    rng = np.random.default_rng(seed)
    n = len(lap)
    if n == 0:
        return [
            Check("quadratic_form_eq_86", True, "empty", category="spectral"),
            Check("constant_in_kernel", True, "empty", category="spectral"),
            Check("positive_semidefinite", True, "empty", category="spectral"),
        ]
    x = rng.normal(size=n)
    iu, ju = np.triu_indices(n, 1)
    quad = float(x @ lap @ x)
    pair_sum = float(np.sum(w[iu, ju] * (x[iu] - x[ju]) ** 2))
    evals = np.linalg.eigvalsh(lap)
    null_max = float(np.abs(lap @ np.ones(n)).max())
    rel_gap = abs(quad - pair_sum) / max(abs(quad), abs(pair_sum), 1.0)
    return [
        Check("quadratic_form_eq_86", rel_gap < 1e-9, f"x^TLx={quad:.6f}, sum w(xi-xj)^2={pair_sum:.6f}", category="spectral"),
        Check("constant_in_kernel", null_max < 1e-9, f"||L 1||_inf={null_max:.2e}", category="spectral"),
        Check("positive_semidefinite", float(evals[0]) > -1e-9, f"min eigenvalue {evals[0]:.2e}", category="spectral"),
    ]


def check_entropy_identity(mi: float, hx: float, hy: float, hxy: float, tol: float = 1e-9) -> Check:
    gap = abs(mi - (hx + hy - hxy))
    return Check("entropy_identity_2_57", gap < tol, f"|I-(H(X)+H(Y)-H(X,Y))|={gap:.2e}", category="info")
