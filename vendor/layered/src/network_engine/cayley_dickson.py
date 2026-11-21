"""Iterative Cayley-Dickson doubling tower, conformal Cl(4,1) spheres, and Lie-ODE rotors.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import ManifoldError, SchemaError
from .manifold import qmul, qconj, qexp_rotvec

TOWER_DIMS = (1, 2, 4, 8, 16, 32, 64)
FANO_TRIPLES = (
    (1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6),
    (2, 5, 7), (3, 4, 7), (3, 6, 5),
)


def _check_pow2(dim: int) -> int:
    if dim not in TOWER_DIMS:
        raise SchemaError(f"Cayley-Dickson dimension {dim} not in {TOWER_DIMS}")
    return dim


def cd_conj(x: np.ndarray) -> np.ndarray:
    """Conjugate a hypercomplex vector of dimension 2^k along its last axis."""
    arr = np.asarray(x, dtype=np.float64)
    _check_pow2(int(arr.shape[-1]))
    signs = np.full(arr.shape[-1], -1.0, dtype=np.float64)
    signs[0] = 1.0
    return arr * signs


def _build_sign_table(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Build basis multiplication table e_i * e_j = sgn[i,j] * e_{idx[i,j]} iteratively."""
    _check_pow2(dim)
    idx = np.zeros((1, 1), dtype=np.int64)
    sgn = np.ones((1, 1), dtype=np.float64)
    half = 1
    while half < dim:
        nxt = half * 2
        n_idx = np.zeros((nxt, nxt), dtype=np.int64)
        n_sgn = np.zeros((nxt, nxt), dtype=np.float64)
        c_sgn = np.full(half, -1.0, dtype=np.float64)
        c_sgn[0] = 1.0
        for i in range(half):
            for j in range(half):
                n_idx[i, j] = idx[i, j]
                n_sgn[i, j] = sgn[i, j]
                n_idx[i, j + half] = idx[j, i] + half
                n_sgn[i, j + half] = sgn[j, i]
                n_idx[i + half, j] = idx[i, j] + half
                n_sgn[i + half, j] = sgn[i, j] * c_sgn[j]
                n_idx[i + half, j + half] = idx[j, i]
                n_sgn[i + half, j + half] = -sgn[j, i] * c_sgn[j]
        idx, sgn, half = n_idx, n_sgn, nxt
    return idx, sgn


_TABLES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    d: _build_sign_table(d) for d in TOWER_DIMS
}


def cd_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply hypercomplex vectors of dimension 2^k (k <= 6) with zero recursion."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise SchemaError(f"cd_mul shape mismatch: {aa.shape} != {bb.shape}")
    dim = _check_pow2(int(aa.shape[-1]))
    idx, sgn = _TABLES[dim]
    flat_a = aa.reshape(-1, dim)
    flat_b = bb.reshape(-1, dim)
    out = np.zeros_like(flat_a)
    for i in range(dim):
        ai = flat_a[:, i : i + 1]
        prods = ai * flat_b * sgn[i][None, :]
        for j in range(dim):
            out[:, idx[i, j]] += prods[:, j]
    return out.reshape(aa.shape)


def cd_associator(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Associator [a, b, c] = (a * b) * c - a * (b * c)."""
    return cd_mul(cd_mul(a, b), c) - cd_mul(a, cd_mul(b, c))


def sedenion_assessors() -> list[tuple[int, int, int, int, float]]:
    """Enumerate the 84 primitive zero-divisor assessor pairs on S_16."""
    idx, sgn = _TABLES[16]
    assessors: list[tuple[int, int, int, int, float]] = []
    for i in range(1, 8):
        for j in range(i + 1, 8):
            for k in range(1, 8):
                if k in (i, j) or int(idx[i, j]) == k:
                    continue
                ip, kp = i + 8, k + 8
                j_alt = int(idx[i, k]) ^ 8
                s_req = float(sgn[i, kp] * sgn[j, ip])
                for s_u in (1.0, -1.0):
                    assessors.append((i, kp, j, j_alt, s_u * s_req))
    return assessors[:84]


def tower_lift_sequence(vec4: np.ndarray) -> dict[str, np.ndarray]:
    """Lift a (n, 4) unit quaternion stream across C2, H4, O8, S16, P32, C64."""
    q = np.asarray(vec4, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ManifoldError("tower_lift_sequence expects shape (n, 4)")
    n = q.shape[0]
    c2 = q[:, :2] / np.maximum(np.linalg.norm(q[:, :2], axis=1, keepdims=True), 1e-12)
    h4 = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    dq = np.vstack([np.zeros((1, 4)), np.diff(h4, axis=0)])
    o8 = np.hstack([h4, 0.35 * dq])
    o8 /= np.maximum(np.linalg.norm(o8, axis=1, keepdims=True), 1e-12)
    d2 = np.vstack([np.zeros((1, 8)), np.diff(o8, axis=0)])
    s16 = np.hstack([o8, 0.25 * d2])
    s16 /= np.maximum(np.linalg.norm(s16, axis=1, keepdims=True), 1e-12)
    d3 = np.vstack([np.zeros((1, 16)), np.diff(s16, axis=0)])
    p32 = np.hstack([s16, 0.20 * d3])
    p32 /= np.maximum(np.linalg.norm(p32, axis=1, keepdims=True), 1e-12)
    d4 = np.vstack([np.zeros((1, 32)), np.diff(p32, axis=0)])
    c64 = np.hstack([p32, 0.15 * d4])
    c64 /= np.maximum(np.linalg.norm(c64, axis=1, keepdims=True), 1e-12)
    return {"C2": c2, "H4": h4, "O8": o8, "S16": s16, "P32": p32, "C64": c64[:n]}


@dataclass(frozen=True)
class ConformalSphere:
    """Conformal Cl(4,1) sphere representation S = c + (0.5*(||c||^2 - rho^2))*e_inf + e_0."""
    level: int
    name: str
    center: tuple[float, float, float]
    radius: float
    null_vector: tuple[float, float, float, float, float]
    cohomology_weight: float

    def to_json(self) -> dict[str, object]:
        return {
            "level": self.level,
            "name": self.name,
            "center": list(self.center),
            "radius": self.radius,
            "null_vector": list(self.null_vector),
            "cohomology_weight": self.cohomology_weight,
        }


def conformal_null_lift(x3: np.ndarray) -> np.ndarray:
    """Lift Euclidean R^3 points to the conformal null cone X = x + 0.5*||x||^2*e_inf + e_0."""
    pts = np.asarray(x3, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise SchemaError("conformal_null_lift expects shape (n, 3)")
    sq = 0.5 * np.sum(pts * pts, axis=1, keepdims=True)
    e0 = np.ones((pts.shape[0], 1), dtype=np.float64)
    return np.hstack([pts, sq, e0])


def fit_conformal_sphere(x3: np.ndarray, level: int, name: str, weight: float) -> ConformalSphere:
    """Fit a conformal sphere dual vector in Cl(4,1) from a point cloud in R^3."""
    pts = np.asarray(x3, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise SchemaError("fit_conformal_sphere needs non-empty (n, 3) array")
    finite = np.isfinite(pts).all(axis=1)
    clean = pts[finite] if finite.any() else np.zeros((1, 3), dtype=np.float64)
    center = np.mean(clean, axis=0)
    dists = np.linalg.norm(clean - center[None, :], axis=1)
    rad = float(np.sqrt(np.mean(dists * dists) + 1e-6))
    e_inf_coeff = 0.5 * (float(np.dot(center, center)) - rad * rad)
    null_vec = (float(center[0]), float(center[1]), float(center[2]), e_inf_coeff, 1.0)
    return ConformalSphere(
        level=level,
        name=name,
        center=(float(center[0]), float(center[1]), float(center[2])),
        radius=rad,
        null_vector=null_vec,
        cohomology_weight=float(weight),
    )


def lie_geodesic_rollout(q_series: np.ndarray, horizon_steps: int) -> dict[str, object]:
    """Extrapolate unit quaternion trajectory forward via Lie-algebra generator."""
    q = np.asarray(q_series, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4 or q.shape[0] < 3:
        raise ManifoldError("lie_geodesic_rollout expects (n>=3, 4) unit quaternions")
    if horizon_steps < 1 or horizon_steps > 512:
        raise SchemaError("horizon_steps must be in 1..512")
    steps = qmul(qconj(q[:-1]), q[1:])
    vec_part = steps[-min(8, len(steps)) :, 1:]
    omega_mean = np.mean(vec_part, axis=0) * 2.0
    omega_std = float(np.std(vec_part) * 2.0 + 1e-4)
    dq = qexp_rotvec(omega_mean)
    cur = q[-1].copy()
    path = np.zeros((horizon_steps, 4), dtype=np.float64)
    radii = np.zeros(horizon_steps, dtype=np.float64)
    for k in range(horizon_steps):
        cur = qmul(cur, dq)
        cur /= max(float(np.linalg.norm(cur)), 1e-12)
        path[k] = cur
        radii[k] = omega_std * np.sqrt(float(k + 1)) * (1.0 + 0.08 * float(k + 1))
    return {
        "omega_generator": omega_mean.tolist(),
        "omega_dispersion": omega_std,
        "trajectory_q": path.tolist(),
        "cone_radius": radii.tolist(),
    }


def julia_stability_index(c_vec: np.ndarray, max_iter: int = 24) -> dict[str, float]:
    """Evaluate boundedness of hypercomplex quadratic iteration z_{k+1} = z_k*z_k + c."""
    c = np.asarray(c_vec, dtype=np.float64)
    _check_pow2(int(c.shape[-1]))
    if max_iter < 1 or max_iter > 256:
        raise SchemaError("max_iter must be in 1..256")
    z = c.copy()
    escaped_at = max_iter
    for step in range(max_iter):
        z = cd_mul(z, z) + c
        nrm = float(np.linalg.norm(z))
        if not np.isfinite(nrm) or nrm > 4.0:
            escaped_at = step + 1
            break
    stability = float(escaped_at) / float(max_iter)
    return {"escaped_step": float(escaped_at), "max_iter": float(max_iter), "stability": stability}
