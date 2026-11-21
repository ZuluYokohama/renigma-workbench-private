"""CUDA checks that execute on real devices and compare independent CPU results."""

import os
from pathlib import Path

import numpy as np
import pytest

from backend import gpu
from test_engines import NATIVE, run_worker


@pytest.fixture(scope="module")
def cuda_devices():
    devices = gpu.available_devices()
    if not devices:
        if os.environ.get("WORKBENCH_REQUIRE_GPU") == "1":
            pytest.fail("CUDA verification requires a visible device")
        pytest.skip("CUDA device not available")
    return devices


def _distances(points):
    return ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)


def test_fp64_cuda_matches_vendor_cpu_checkpoints(tmp_path, cuda_devices):
    for operation in ("precision", "diffusion"):
        params = {"dimensions": 5} if operation == "diffusion" else {"rows": 512}
        reference = run_worker(tmp_path / f"{operation}-cpu", "analysis", operation, parameters=params)
        for properties in cuda_devices:
            index = properties["index"]
            result = run_worker(tmp_path / f"{operation}-gpu{index}", "analysis", operation,
                                backend="gpu", device=index, parameters=params)
            backend = result["backend"]
            assert backend["used"] == "gpu" and backend["device"] == index and backend["precision"] == "float64"
            np.testing.assert_allclose(result["summary"]["affinity"], reference["summary"]["affinity"],
                                       rtol=2e-11, atol=2e-13)
            assert all(check["passed"] for check in result["summary"]["checks"]["affinity"])
            if operation == "diffusion":
                computed = _distances(np.asarray(result["summary"]["coordinates"]))
                expected = _distances(np.asarray(reference["summary"]["coordinates"]))
                np.testing.assert_allclose(computed, expected, rtol=2e-11, atol=2e-13)
                assert result["summary"]["diffusion_metrics"]["eigen_residual"] < 1e-12


def test_gpu_diffusion_repeated_eigenvalues(cuda_devices):
    cuda = gpu.get_device(cuda_devices[0]["index"])
    affinity = np.ones((8, 8)) - np.eye(8)
    coords, details = gpu.diffusion(affinity, 7, 1, cuda)
    expected = (np.ones((8, 8)) - np.eye(8)) * 2 / 7**3
    np.testing.assert_allclose(_distances(coords), expected, rtol=2e-11, atol=2e-13)
    assert details["eigen_residual"] < 1e-12


@pytest.mark.skipif(not (NATIVE / "solver.exe").is_file(), reason="build the native CUDA engine first")
def test_planar_native_cuda_for_all_visible_cards(tmp_path, cuda_devices):
    params = {"points": [[0.5, np.sqrt(3.0) / 2], [0.25, 0.9]], "horizon": 0.15,
              "rtol": 1e-10, "atol": 1e-12}
    reference = run_worker(tmp_path / "cpu", "planar", "run", parameters=params)
    for properties in cuda_devices:
        index = properties["index"]
        result = run_worker(tmp_path / f"gpu{index}", "planar", "run", backend="gpu", device=index, parameters=params)
        assert result["backend"]["used"] == "gpu" and result["backend"]["device"] == index
        for observed, expected in zip(result["summary"]["trajectories"], reference["summary"]["trajectories"], strict=True):
            assert observed["label"] == expected["label"] == 0
            assert max(abs(observed["time"] - expected["time"]), abs(observed["time"] - 0.15)) < 1e-14
            np.testing.assert_allclose(observed["q"], expected["q"], rtol=0, atol=2e-9)
            np.testing.assert_allclose(observed["v"], expected["v"], rtol=0, atol=2e-9)
            assert observed["force_evaluations"] > 0
        fixture = run_worker(tmp_path / f"verify{index}", "planar", "verify", backend="gpu", device=index)
        assert fixture["backend"]["used"] == "gpu" and Path(fixture["artifacts"]["verification"]).is_file()
