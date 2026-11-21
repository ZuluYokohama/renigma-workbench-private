"""Random-walk transition matrix and truncated diffusion coordinates."""
from __future__ import annotations

from typing import Any
import numpy as np

from network_engine.core.checks import Check
from .laplacian import degrees
from .cuts import count_components


def subsystem_transition(affinity: np.ndarray, *, ctx: dict[str, Any] | None = None) -> tuple[np.ndarray, list[Check]]:
    """Compute row-stochastic random-walk transition matrix M = D^-1 W."""
    ctx = ctx or {}
    w = np.asarray(affinity, dtype=float)
    deg = degrees(w)
    n_comp = count_components(w)
    pre = [
        Check("strictly_positive_degrees", bool(np.all(deg > 1e-12)), f"min degree {float(deg.min()):.3e}" if len(deg) else "empty"),
        Check("connected", n_comp == 1, f"{n_comp} connected component(s)"),
    ]
    if not all(c.passed for c in pre):
        return np.zeros_like(w), pre

    m = w / deg[:, None]
    checks = pre + [
        Check("row_stochastic", float(np.abs(m.sum(axis=1) - 1.0).max()) < 1e-12, "M 1 = 1"),
        Check("nonnegative", bool(np.all(m >= -1e-12)), "M >= 0"),
    ]
    return m, checks


def subsystem_diffusion_map(
    affinity: np.ndarray,
    trans: np.ndarray,
    *,
    ctx: dict[str, Any] | None = None,
    t: int = 1,
    p: int = 2,
) -> tuple[np.ndarray, list[Check]]:
    """Truncated diffusion coordinates phi_t^(p) satisfying diffusion distance identity."""
    ctx = ctx or {}
    w = np.asarray(affinity, dtype=float)
    deg = degrees(w)
    n_comp = count_components(w)
    pre = [
        Check("strictly_positive_degrees", bool(np.all(deg > 1e-12)), f"min degree {float(deg.min()):.3e}" if len(deg) else "empty"),
        Check("connected", n_comp == 1, f"{n_comp} connected component(s)"),
    ]
    if not all(c.passed for c in pre):
        return np.zeros((len(w), p)), pre

    inv_sqrt = 1.0 / np.sqrt(deg)
    s = w * inv_sqrt[:, None] * inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(s)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    phi = inv_sqrt[:, None] * evecs
    full = (evals[1:] ** t)[None, :] * phi[:, 1:]
    mt = np.linalg.matrix_power(trans, t)

    rng = np.random.default_rng(ctx.get("seed", 0))
    worst = 0.0
    for i, j in rng.integers(0, len(deg), size=(8, 2)):
        lhs = float(np.sum((full[i] - full[j]) ** 2))
        rhs = float(np.sum((mt[i] - mt[j]) ** 2 / deg))
        worst = max(worst, abs(lhs - rhs) / max(rhs, 1e-12))

    phi1_spread = float(np.ptp(phi[:, 0]) / max(np.abs(phi[:, 0]).mean(), 1e-12))
    checks = pre + [
        Check("eigenvalues_bounded_prop_20_1", float(np.abs(evals).max()) <= 1.0 + 1e-9, f"max |lambda|={float(np.abs(evals).max()):.9f}"),
        Check("first_eigenvector_constant", phi1_spread < 1e-6, f"relative spread of phi_1 = {phi1_spread:.2e}"),
        Check("diffusion_distance_identity_prop_20_2", worst < 1e-6, f"worst relative gap {worst:.2e}"),
    ]
    p_eff = min(p, len(w) - 1)
    return full[:, :p_eff], checks
