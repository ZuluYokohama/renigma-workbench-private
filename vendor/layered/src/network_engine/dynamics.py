"""How relations change over time.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import SchemaError
from .intervals import EventSet


def windows(t_rel: np.ndarray, width: float, step: float):
    """Sliding windows [t0, t0 + width) on relative time. Returns list of (t0, t1)."""
    if width <= 0 or step <= 0:
        raise SchemaError("width and step must be > 0")
    T = float(t_rel[-1]) if len(t_rel) else 0.0
    n = int(np.floor((T - width) / step + 1e-9)) + 1
    return [(k * step, k * step + width) for k in range(max(n, 0))]


def regime_changes(x, t_mid, g: int, m: int = 5, delta_min: float = 0.0, z: float = 6.0) -> dict:
    """Pre-registered change detector (see PREREGISTERED_CRITERIA_ADDENDUM_dynamics.json)."""
    x = np.asarray(x, float)
    n = len(x)
    with np.errstate(invalid="ignore", over="ignore"):
        d2 = np.diff(x, 2)
    d2 = d2[np.isfinite(d2)]
    s = 1.4826 * np.median(np.abs(d2)) / np.sqrt(6) if len(d2) else 0.0
    thr = max(delta_min, z * s)
    c = np.full(n, np.nan)
    for k in range(m, n - g - m + 1):
        before = x[k - m:k]
        after = x[k + g:k + g + m]
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            continue
        if np.all(before == before[0]) and np.all(after == after[0]):
            c[k] = after[0] - before[0]
            continue
        idx = np.arange(k - m, k)
        p = np.polyfit(idx, before, 1)
        after_center = k + g + (m - 1) / 2
        c[k] = after.mean() - np.polyval(p, after_center)
    magnitude = np.abs(c)
    hit = np.flatnonzero(np.isfinite(magnitude) & (magnitude > 0) & (magnitude >= thr))
    changes, cluster = [], []
    for k in hit:
        if cluster and k - cluster[-1] > g + m:
            changes.append(cluster); cluster = []
        cluster.append(k)
    if cluster:
        changes.append(cluster)
    out = []
    for cl in changes:
        k = cl[int(np.argmax(np.abs(c[cl])))]
        out.append({"index": int(k), "t_rel": float((t_mid[k - 1] + t_mid[k + g]) / 2), "size": float(c[k])})
    return {"noise": float(s), "threshold": float(thr), "statistic": c.tolist(), "changes": out}


def _switches(flag, t_mid):
    f = np.asarray(flag, bool)
    sw = np.nonzero(f[1:] != f[:-1])[0]
    return ([{"t_rel": float((t_mid[k] + t_mid[k + 1]) / 2)} for k in sw if f[k + 1]],
            [{"t_rel": float((t_mid[k] + t_mid[k + 1]) / 2)} for k in sw if not f[k + 1]])


@dataclass
class DynamicLinearRelation:
    """F_e(t) for dst ~ F src + b on sliding windows of one stream (same clock by construction)."""
    src: str
    dst: str
    sigma: float                     # residual scale in dst units (makes energy dimensionless)
    width: float
    step: float
    corr_present: float = 0.5
    delta_min: float = 0.5

    def run(self, stream) -> dict:
        sx, sy = stream.spec(self.src), stream.spec(self.dst)
        F_unit = sy.unit / sx.unit
        t = stream.t * stream.time_unit.scale
        tr = t - t[0]
        x = np.asarray(stream.data[self.src], float)
        y = np.asarray(stream.data[self.dst], float)
        if x.ndim != 1 or y.ndim != 1:
            raise SchemaError("DynamicLinearRelation needs real scalar channels")
        W = windows(tr, self.width, self.step)
        F, b, rho, E, n, mid = [], [], [], [], [], []
        Fr = br = None
        for (t0, t1) in W:
            k = (tr >= t0) & (tr < t1)
            xx, yy = x[k], y[k]
            A = np.stack([xx, np.ones_like(xx)], 1)
            (f, c), *_ = np.linalg.lstsq(A, yy, rcond=None)
            if Fr is None:
                Fr, br = f, c
            F.append(f); b.append(c); n.append(int(k.sum())); mid.append((t0 + t1) / 2)
            rho.append(float(np.corrcoef(xx, yy)[0, 1]) if xx.std() > 0 and yy.std() > 0 else 0.0)
            E.append(float(np.mean(((yy - Fr * xx - br) / self.sigma) ** 2)))
        F, mid = np.array(F), np.array(mid)
        dF = np.gradient(F, mid) if len(F) > 1 else np.zeros_like(F)
        present = np.abs(np.array(rho)) >= self.corr_present
        app, dis = _switches(present, mid)
        g = int(np.ceil(self.width / self.step))
        return {"relation": f"{self.dst}~F*{self.src}", "F_unit": F_unit.symbol if hasattr(F_unit, "symbol") else str(F_unit),
                "validity_windows_rel_s": W, "t_mid_rel_s": mid.tolist(), "F": F.tolist(), "offset": b,
                "dF_dt": dF.tolist(), "corr": rho, "present": present.tolist(), "appear": app, "disappear": dis,
                "energy_vs_first_snapshot": E, "n_per_window": n,
                "regime": regime_changes(F, mid, g, delta_min=self.delta_min)}


def count_scaling(E: EventSet, width: float, step: float, deltas=(0.05, 0.1, 0.2, 0.4, 0.8),
                  delta_min: float = 0.5) -> dict:
    """Per-window scaling exponent beta: slope of log Var(N(Delta)) vs log Delta."""
    tr = (E.ticks - E.ticks[0]) * E.tick_s if E.n else np.zeros(0)
    W = windows(tr, width, step)
    beta, mid = [], []
    for (t0, t1) in W:
        ev = tr[(tr >= t0) & (tr < t1)] - t0
        lv = []
        for d in deltas:
            nb = int(np.floor(width / d))
            cnt = np.bincount(np.minimum((ev / d).astype(int), nb - 1), minlength=nb)[:nb]
            lv.append(np.log(max(cnt.var(), 1e-300)))
        beta.append(float(np.polyfit(np.log(deltas), lv, 1)[0])); mid.append((t0 + t1) / 2)
    beta, mid = np.array(beta), np.array(mid)
    g = int(np.ceil(width / step))
    return {"validity_windows_rel_s": W, "t_mid_rel_s": mid.tolist(), "beta": beta.tolist(),
            "beta_mean": float(beta.mean()) if len(beta) else float("nan"),
            "beta_std": float(beta.std()) if len(beta) else float("nan"),
            "regime": regime_changes(beta, mid, g, delta_min=delta_min)}


def snapshot_series(build, t_rel_end: float, width: float, step: float, scalars) -> dict:
    """Generic dynamic wrapper: build(t0, t1) -> object with .report(); records chosen scalar
    outputs per validity window and their rates of change. scalars: dict name -> fn(report)."""
    W = windows(np.array([0.0, t_rel_end]), width, step)
    mid = np.array([(a + b) / 2 for a, b in W])
    series = {k: [] for k in scalars}
    for (t0, t1) in W:
        rep = build(t0, t1).report()
        for k, f in scalars.items():
            series[k].append(float(f(rep)))
    rates = {k: (np.gradient(np.array(v), mid).tolist() if len(v) > 1 else [0.0]) for k, v in series.items()}
    return {"validity_windows_rel_s": W, "t_mid_rel_s": mid.tolist(), "series": series, "rate_per_s": rates}
