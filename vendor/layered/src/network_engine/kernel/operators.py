"""Composable processing stages with declared inputs, outputs and checks.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


@dataclass
class Operator:
    symbol: str
    name: str
    domain: str
    codomain: str
    units: str
    properties: list            # [(name, 'proven'|'asserted')]
    fn: Callable                # fn(state, mode) -> None (writes into state)
    level: str = ""             # which mode.levels key enables it ('' = always)

    def __call__(self, state, mode):
        state.log_op(self)
        self.fn(state, mode)
        return state

    def describe(self) -> dict:
        return {"symbol": self.symbol, "name": self.name, "domain": self.domain, "codomain": self.codomain,
                "units": self.units, "properties": [{"name": n, "status": s} for n, s in self.properties],
                "level": self.level or "always"}


def compose(*ops: Operator) -> Callable:
    """Right-to-left reading O_n ∘ ... ∘ O_1 is applied left-to-right here: compose(O1, O2)(s) = O2(O1(s))."""
    def run(state, mode):
        for op in ops:
            if op.level and not mode["levels"][op.level]:
                state.skipped.append(op.symbol)
                continue
            op(state, mode)
        return state
    run.ops = ops
    return run


# ------------------------------------------------------------- numeric property checks
def check_symmetric(L) -> dict:
    A = L.tocsr()
    d = abs(A - A.T)
    m = float(d.max()) if d.nnz else 0.0
    return {"holds": m == 0.0, "max_asym": m}


def check_psd_random(L, rng, n=20) -> dict:
    N = L.shape[0]
    if N == 0:
        return {"holds": True, "min_ratio": 0.0}
    l1 = float(abs(L).sum(axis=0).max())
    worst = np.inf
    for _ in range(n):
        x = rng.normal(size=N)
        worst = min(worst, float(x @ (L @ x)) / max(l1 * float(x @ x), 1e-300))
    return {"holds": worst >= -1e-9, "min_ratio": worst}


def check_linear(D, rng) -> dict:
    N = D.shape[1]
    if N == 0 or D.shape[0] == 0:
        return {"holds": True, "rel_err": 0.0}
    x, y = rng.normal(size=N), rng.normal(size=N)
    a, b = 1.7, -0.3
    lhs, rhs = D @ (a * x + b * y), a * (D @ x) + b * (D @ y)
    e = float(np.max(np.abs(lhs - rhs)) / max(np.max(np.abs(rhs)), 1e-300))
    return {"holds": e <= 1e-9, "rel_err": e}


def check_energy_identity(rg) -> dict:
    L = rg.laplacian()
    x = rg.global_vector()
    lin = sum(float(np.sum(rg.residuals(b) ** 2)) for b in rg.blocks if b.linear)
    q = float(x @ (L @ x))
    e = abs(q - lin) / max(abs(lin), 1e-300) if lin else abs(q)
    return {"holds": e <= 1e-9, "rel_err": e, "xLx": q, "sum_linear_residual_sq": lin}
