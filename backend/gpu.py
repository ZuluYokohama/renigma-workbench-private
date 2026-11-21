"""FP64 CUDA kernels for the workbench's dense analysis operations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_dll_directories = []


def configure_runtime():
    """Prefer the redistributable toolkit components shipped with the workbench."""
    if os.name != "nt" or _dll_directories:
        return
    root = Path(os.environ.get("RENIGMA_WORKBENCH_ROOT", Path(__file__).resolve().parents[1]))
    cuda = root / "native" / "cuda"
    directories = [path for path in (cuda / "bin" / "x64", cuda / "bin") if path.is_dir()]
    if not any(any(path.glob("nvrtc64_*.dll")) for path in directories):
        return
    os.environ["CUDA_PATH"] = str(cuda)
    os.environ["PATH"] = os.pathsep.join([*(str(path) for path in directories), os.environ.get("PATH", "")])
    _dll_directories.extend(os.add_dll_directory(str(path)) for path in directories)


class BackendUnavailable(RuntimeError):
    """CUDA was requested but the runtime or selected device is unavailable."""


@dataclass(frozen=True)
class CudaDevice:
    cupy: Any
    index: int
    name: str
    capability: str

    def describe(self, operation: str) -> dict:
        return {
            "used": "gpu",
            "device": self.index,
            "name": self.name,
            "compute_capability": self.capability,
            "library": "CuPy",
            "precision": "float64",
            "accelerated_operations": [operation],
        }


def _runtime():
    try:
        configure_runtime()
        import cupy as cp

        return cp, int(cp.cuda.runtime.getDeviceCount())
    except (ImportError, OSError, RuntimeError) as exc:
        raise BackendUnavailable(f"CUDA runtime unavailable: {exc}") from exc


def _device(cp, index: int) -> CudaDevice:
    props = cp.cuda.runtime.getDeviceProperties(index)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return CudaDevice(cp, index, name, f"{props['major']}.{props['minor']}")


def available_devices() -> list[dict]:
    """Read CUDA device properties without starting an analysis."""
    try:
        cp, count = _runtime()
        devices = [_device(cp, index) for index in range(count)]
    except (BackendUnavailable, OSError, RuntimeError):
        return []
    return [
        {"index": device.index, "name": device.name, "compute_capability": device.capability}
        for device in devices
    ]


def capabilities() -> dict:
    devices = available_devices()
    return {"available": bool(devices), "devices": devices, "analysis_operations": ["precision", "diffusion"]}


def get_device(index: int) -> CudaDevice:
    cp, count = _runtime()
    if not 0 <= index < count:
        raise BackendUnavailable(f"CUDA device {index} is unavailable ({count} visible)")
    try:
        device = _device(cp, index)
        with cp.cuda.Device(index):
            # One small kernel verifies that runtime, driver and device code agree.
            if float(cp.ones(8, dtype=cp.float64).sum().item()) != 8.0:
                raise RuntimeError("FP64 preflight returned an unexpected value")
        return device
    except Exception as exc:
        raise BackendUnavailable(f"CUDA device {index} failed preflight: {exc}") from exc


def precision(modes: np.ndarray, ridge: float, device: CudaDevice) -> tuple[np.ndarray, float, float]:
    """Return regularized partial affinity, inverse residual and minimum precision eigenvalue."""
    modes = np.asarray(modes, dtype=np.float64)
    if modes.ndim != 2 or min(modes.shape) < 2 or not np.isfinite(modes).all():
        raise ValueError("precision analysis needs at least two finite rows and columns")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")

    cp = device.cupy
    import cupyx

    with cp.cuda.Device(device.index), cupyx.errstate(linalg="raise"):
        values = cp.asarray(modes, dtype=cp.float64)
        centered = values - values.mean(axis=0, keepdims=True)
        identity = cp.eye(values.shape[1], dtype=cp.float64)
        covariance = (centered.T @ centered) / (len(values) - 1) + ridge * identity
        factor = cp.linalg.cholesky(covariance)
        inverse_factor = cp.linalg.solve(factor, identity)
        theta = inverse_factor.T @ inverse_factor
        residual = cp.linalg.norm(covariance @ theta - identity) / cp.sqrt(values.shape[1])
        minimum_eigenvalue = cp.linalg.eigvalsh(theta)[0]
        diagonal = cp.sqrt(cp.maximum(cp.diag(theta), 1e-12))
        affinity = cp.clip(cp.abs(theta) / cp.outer(diagonal, diagonal), 0.0, 1.0)
        cp.fill_diagonal(affinity, 0.0)
        return cp.asnumpy(affinity), float(residual.item()), float(minimum_eigenvalue.item())


def diffusion(
    affinity: np.ndarray, dimensions: int, diffusion_time: int, device: CudaDevice
) -> tuple[np.ndarray, dict]:
    """Return diffusion coordinates and checks from a symmetric FP64 eigensolve."""
    affinity = np.asarray(affinity, dtype=np.float64)
    if affinity.ndim != 2 or affinity.shape[0] != affinity.shape[1] or len(affinity) < 2:
        raise ValueError("diffusion requires a square affinity with at least two nodes")
    if not np.isfinite(affinity).all() or (affinity < 0).any() or not np.allclose(
        affinity, affinity.T, rtol=0, atol=1e-12
    ):
        raise ValueError("affinity must be finite, symmetric and nonnegative")
    if not 1 <= dimensions < len(affinity) or diffusion_time < 1:
        raise ValueError("invalid diffusion dimensions or time")
    if not (affinity.sum(axis=1) > 1e-12).all():
        raise ValueError("diffusion requires strictly positive node degrees")

    cp = device.cupy
    import cupyx

    with cp.cuda.Device(device.index), cupyx.errstate(linalg="raise"):
        w = cp.asarray(affinity, dtype=cp.float64)
        degrees = w.sum(axis=1)
        inv_sqrt = 1.0 / cp.sqrt(degrees)
        normalized = w * inv_sqrt[:, None] * inv_sqrt[None, :]
        eigenvalues, eigenvectors = cp.linalg.eigh(normalized)
        eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
        residual = cp.linalg.norm(normalized @ eigenvectors - eigenvectors * eigenvalues)
        residual /= cp.maximum(1.0, cp.linalg.norm(normalized))
        phi = inv_sqrt[:, None] * eigenvectors
        full = (eigenvalues[1:] ** diffusion_time) * phi[:, 1:]
        stationary_spread = cp.ptp(phi[:, 0]) / cp.maximum(cp.abs(phi[:, 0]).mean(), 1e-12)
        transitions = cp.linalg.matrix_power(w / degrees[:, None], diffusion_time)
        metrics = {
            "eigenvalues": cp.asnumpy(eigenvalues),
            "eigen_residual": float(residual.item()),
            "stationary_spread": float(stationary_spread.item()),
            "transition": cp.asnumpy(transitions),
            "full_coordinates": cp.asnumpy(full),
        }
        return cp.asnumpy(full[:, :dimensions]), metrics
