"""Constraints for channels whose values must stay on a declared shape.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import ManifoldError


@dataclass(frozen=True)
class Manifold:
    kind: str = "euclidean"      # "euclidean" | "sphere" | "unit_quaternion"
    ambient_dim: int = 1
    tol: float = 1e-6

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Per-sample constraint residual (>= 0). Euclidean: always 0."""
        x = np.asarray(x)
        if self.kind == "euclidean":
            return np.zeros(x.shape[0])
        if self.kind in ("sphere", "unit_quaternion"):
            return np.abs(np.linalg.norm(x.reshape(x.shape[0], -1), axis=1) - 1.0)
        raise ManifoldError(f"unknown manifold kind {self.kind}")

    def check(self, x: np.ndarray, name: str = "") -> None:
        if x.shape[0] == 0:
            return
        r = self.residual(x)
        if r.max() > self.tol:
            i = int(r.argmax())
            raise ManifoldError(f"channel {name!r}: {self.kind} residual {r[i]:.3e} > tol {self.tol:g} at sample {i}")

    def project(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "euclidean":
            return x
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def interpolate(self, t_src: np.ndarray, x: np.ndarray, t_new: np.ndarray) -> np.ndarray:
        """Componentwise linear for Euclidean; normalized-lerp for spheres.
        For unit quaternions the sign of each successive sample is first made
        continuous (q and -q are the same rotation) so nlerp takes the short arc."""
        x = np.asarray(x, dtype=float).reshape(len(t_src), -1)
        if self.kind == "unit_quaternion":
            x = x.copy()
            for i in range(1, len(x)):
                if np.dot(x[i], x[i - 1]) < 0:
                    x[i] = -x[i]
        out = np.stack([np.interp(t_new, t_src, x[:, j]) for j in range(x.shape[1])], axis=1)
        if self.kind != "euclidean":
            out = self.project(out)
        return out

    def to_json(self) -> dict:
        return {"kind": self.kind, "ambient_dim": self.ambient_dim, "tol": self.tol}


EUCLIDEAN = Manifold("euclidean", 1)
UNIT_QUATERNION = Manifold("unit_quaternion", 4, 1e-6)


# --- quaternion algebra (Hamilton, scalar-first [w, x, y, z]) -------------
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a, float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, float) * np.array([1.0, -1.0, -1.0, -1.0])


def qexp_rotvec(v: np.ndarray) -> np.ndarray:
    """Unit quaternion for rotation vector v (axis * angle, rad)."""
    v = np.asarray(v, float)
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    half = 0.5 * th
    k = np.where(th > 1e-12, np.sin(half) / np.where(th > 0, th, 1.0), 0.5 - th ** 2 / 48.0)
    return np.concatenate([np.cos(half), k * v], axis=-1)


def qrotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v (frame A) by q (A->B): returns q v q*."""
    v4 = np.concatenate([np.zeros(np.shape(v)[:-1] + (1,)), v], axis=-1)
    return qmul(qmul(q, v4), qconj(q))[..., 1:]


def qangle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) between orientations a and b, sign-invariant."""
    r = qmul(qconj(np.asarray(a, float)), np.asarray(b, float))
    # atan2 form: accurate near zero angle (arccos of a dot product loses ~sqrt(eps))
    return 2.0 * np.arctan2(np.linalg.norm(r[..., 1:], axis=-1), np.abs(r[..., 0]))


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Shepperd's method; R is (...,3,3) proper rotation. Returns w>=0 representative."""
    R = np.asarray(R, float)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for i, M in enumerate(flat):
        tr = np.trace(M)
        if tr > 0:
            S = np.sqrt(tr + 1.0) * 2
            q = [0.25 * S, (M[2, 1] - M[1, 2]) / S, (M[0, 2] - M[2, 0]) / S, (M[1, 0] - M[0, 1]) / S]
        elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            S = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
            q = [(M[2, 1] - M[1, 2]) / S, 0.25 * S, (M[0, 1] + M[1, 0]) / S, (M[0, 2] + M[2, 0]) / S]
        elif M[1, 1] > M[2, 2]:
            S = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
            q = [(M[0, 2] - M[2, 0]) / S, (M[0, 1] + M[1, 0]) / S, 0.25 * S, (M[1, 2] + M[2, 1]) / S]
        else:
            S = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
            q = [(M[1, 0] - M[0, 1]) / S, (M[0, 2] + M[2, 0]) / S, (M[1, 2] + M[2, 1]) / S, 0.25 * S]
        q = np.array(q)
        q /= np.linalg.norm(q)
        out[i] = q if q[0] >= 0 else -q
    return out.reshape(R.shape[:-2] + (4,))
