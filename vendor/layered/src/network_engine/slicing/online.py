"""Optional online mode: Bayesian online changepoint detection on one slice sequence.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.

Adams and MacKay (2007), arXiv:0710.3742: run-length posterior with a constant hazard
1 / hazard_items (items, not time) and a Normal-Gamma model of the sequence values
(log own-unit gaps, or standardized values). Run lengths beyond max_run are merged into
the last one, so memory and work per item are bounded.
"""
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


# Normal-Gamma prior of a new run: mean 0 (kappa 1), variance about 1 with the weight of
# 2 * PRIOR_ALPHA items, matching the standardized inputs (log own-unit gaps or z values).
PRIOR_ALPHA = 10.0


class OnlineDetector:
    """Feed items one at a time; update() returns True when the posterior probability that the current
    run is between confirm_items and 2 * confirm_items long crosses 1/2 from below; the change is the
    start item of the most probable such run. A new run must therefore survive confirm_items items
    with most of the run-length mass: brief excursions that the posterior abandons are not changes,
    and the decision is delayed by confirm_items items (disclosed rule)."""

    def __init__(self, hazard_items: float = 100000.0, max_run: int = 2048, confirm_items: int = 20) -> None:
        if not hazard_items >= 1.0 or max_run < 2 or not 1 <= 2 * confirm_items <= max_run:
            raise ValueError("hazard_items >= 1, max_run >= 2 and 1 <= 2 * confirm_items <= max_run are required")
        self.confirm = int(confirm_items)
        self.h = 1.0 / float(hazard_items)
        self.max_run = int(max_run)
        self.pshort = 0.0
        a = [PRIOR_ALPHA + 0.5 * r for r in range(self.max_run + 1)]
        self.lg_ratio = np.array([math.lgamma(v + 0.5) - math.lgamma(v) for v in a], np.float64)
        self.logp = np.zeros(1, np.float64)
        self.mu = np.zeros(1, np.float64)
        self.kappa = np.ones(1, np.float64)
        self.alpha = np.full(1, PRIOR_ALPHA)
        self.beta = np.full(1, PRIOR_ALPHA)
        self.items = 0
        self.changes: list[int] = []

    def _predictive(self, v: float) -> F64:
        """Student-t log predictive of v under each run length's posterior (alpha_r = PRIOR_ALPHA + r/2)."""
        nu = 2.0 * self.alpha
        sc2 = self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa)
        r = (v - self.mu) ** 2 / (nu * sc2)
        out = self.lg_ratio[: nu.size] - 0.5 * np.log(nu * math.pi * sc2) - 0.5 * (nu + 1.0) * np.log1p(r)
        return np.asarray(out, np.float64)

    def update(self, v: float) -> bool:
        """Absorb one item; a drop of the MAP run length marks a change at the new run's first item."""
        lp = self.logp + self._predictive(float(v))
        grow = lp + math.log1p(-self.h)
        cp = float(np.logaddexp.reduce(lp)) + math.log(self.h)
        new = np.concatenate([[cp], grow])
        new -= float(np.logaddexp.reduce(new))
        mu0, k0, a0, b0 = self.mu, self.kappa, self.alpha, self.beta
        mu1 = (k0 * mu0 + v) / (k0 + 1.0)
        b1 = b0 + k0 * (v - mu0) ** 2 / (2.0 * (k0 + 1.0))
        self.mu = np.concatenate([[0.0], mu1])
        self.kappa = np.concatenate([[1.0], k0 + 1.0])
        self.alpha = np.concatenate([[PRIOR_ALPHA], a0 + 0.5])
        self.beta = np.concatenate([[PRIOR_ALPHA], b1])
        self.logp = new
        self._truncate()
        self.items += 1
        c = self.confirm
        band = self.logp[c: 2 * c]
        short = float(np.exp(np.logaddexp.reduce(band))) if band.size else 0.0
        start = self.items - c - int(np.argmax(band)) if band.size else 0
        hit = short > 0.5 >= self.pshort and start > 0 and all(abs(start - c0) > c for c0 in self.changes[-4:])
        if hit:
            self.changes.append(start)
        self.pshort = short
        return hit

    def _truncate(self) -> None:
        if self.logp.size <= self.max_run:
            return
        m = self.max_run
        tail = float(np.logaddexp.reduce(self.logp[m - 1:]))
        self.logp = np.concatenate([self.logp[: m - 1], [tail]])
        self.mu, self.kappa = self.mu[:m], self.kappa[:m]
        self.alpha, self.beta = self.alpha[:m], self.beta[:m]


def run_online(seq: F64, hazard_items: float = 100000.0, max_run: int = 2048, confirm_items: int = 20) -> list[int]:
    """Online changes (sequence positions) of a whole sequence, for offline comparison."""
    det = OnlineDetector(hazard_items, max_run, confirm_items)
    for v in np.asarray(seq, np.float64).tolist():
        det.update(float(v))
    return list(det.changes)
