"""Measure paired end-to-end CPU/CUDA timings for precision affinity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import gpu


SHAPES = ((4096, 64), (16384, 256))
REPEATS = 9


def run_precision(cache, source, backend, device):
    with tempfile.TemporaryDirectory(prefix="precision-job-", dir=cache) as directory:
        job = Path(directory).resolve()
        if not job.is_relative_to(cache):
            raise RuntimeError("benchmark job is outside the intended cache directory")
        request, answer = job / "request.json", job / "result.json"
        request.write_text(json.dumps({
            "engine": "analysis", "operation": "precision", "backend": backend, "device": device,
            "inputs": {"data": str(source)}, "parameters": {"ridge": 0.1}, "output_dir": str(job),
        }), encoding="utf-8")
        env = dict(os.environ, RENIGMA_WORKBENCH_ROOT=str(ROOT), PYTHONNOUSERSITE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        start = time.perf_counter()
        finished = subprocess.run(
            [sys.executable, "-B", str(ROOT / "backend" / "worker.py"), "analysis", str(request), str(answer)],
            cwd=job, env=env, text=True, encoding="utf-8", errors="replace", capture_output=True,
            check=False, timeout=300,
        )
        seconds = time.perf_counter() - start
        if finished.returncode:
            raise RuntimeError(f"{backend} precision run failed: {finished.stderr}")
        result = json.loads(answer.read_text(encoding="utf-8"))
        if result["status"] != "ok" or result["backend"]["used"] != backend:
            raise RuntimeError(f"requested backend did not run: {result['backend']}")
        summary = result["summary"]
        if not all(check["passed"] for check in summary["checks"]["affinity"]):
            raise RuntimeError("precision invariant check failed")
        return seconds, np.asarray(summary["affinity"], dtype=np.float64)


def pairs_for_shape(cache, source, rows, columns, device):
    index = device["index"]
    print(f"Benchmarking {rows} × {columns} on {device['name']}", flush=True)
    for backend in ("cpu", "gpu"):
        run_precision(cache, source, backend, index)

    pairs, maximum_error = [], 0.0
    for repeat in range(REPEATS):
        order = ("cpu", "gpu") if repeat % 2 == 0 else ("gpu", "cpu")
        observed = {backend: run_precision(cache, source, backend, index) for backend in order}
        cpu, gpu_values = observed["cpu"][1], observed["gpu"][1]
        np.testing.assert_allclose(gpu_values, cpu, rtol=2e-11, atol=2e-13)
        maximum_error = max(maximum_error, float(np.max(np.abs(gpu_values - cpu))))
        cpu_s, gpu_s = observed["cpu"][0], observed["gpu"][0]
        pairs.append({"repeat": repeat + 1, "order": order, "cpu_seconds": cpu_s,
                      "gpu_seconds": gpu_s, "gpu_to_cpu": gpu_s / cpu_s})

    ratios = sorted(pair["gpu_to_cpu"] for pair in pairs)
    interval = [ratios[1], ratios[-2]]
    result = {
        "input_rows": rows, "input_columns": columns, "device": device, "pairs": pairs,
        "median_cpu_seconds": median(pair["cpu_seconds"] for pair in pairs),
        "median_gpu_seconds": median(pair["gpu_seconds"] for pair in pairs),
        "paired_median_gpu_to_cpu": median(ratios),
        "paired_median_interval_96_09_gpu_to_cpu": interval,
        "paired_median_gpu_savings_fraction": 1 - median(ratios),
        "max_cpu_gpu_affinity_difference": maximum_error,
        "auto_eligible": interval[1] < 0.90,
    }
    print(f"  median CUDA/CPU {median(ratios):.3f}; parity {maximum_error:.2e}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "gpu-benchmark.json")
    parser.add_argument("--device", action="append", type=int, help="CUDA ordinal; default is all visible GPUs")
    args = parser.parse_args()
    devices = gpu.available_devices()
    if args.device is not None:
        devices = [device for device in devices if device["index"] in args.device]
    if not devices:
        parser.error("no requested CUDA devices are available")

    cache = (ROOT / ".cache").resolve()
    cache.mkdir(exist_ok=True)
    cases = []
    initial_cache = os.environ.get("CUPY_CACHE_DIR")
    os.environ.setdefault("CUPY_CACHE_DIR", str(cache / "cupy-benchmark"))
    with tempfile.TemporaryDirectory(prefix="precision-input-", dir=cache) as directory:
        fixtures = Path(directory).resolve()
        if not fixtures.is_relative_to(cache):
            raise RuntimeError("benchmark input directory is outside the intended cache directory")
        for rows, columns in SHAPES:
            seed = 20261120 + rows + columns
            rng = np.random.default_rng(seed)
            samples = rng.standard_normal((rows, columns))
            samples += 0.25 * rng.standard_normal((rows, 6)) @ rng.standard_normal((6, columns))
            source = fixtures / f"precision-{rows}x{columns}.npz"
            np.savez(source, time=np.arange(rows, dtype=np.float64),
                     **{f"v{i:03d}": samples[:, i] for i in range(columns)})
            with source.open("rb") as stream:
                identity = hashlib.file_digest(stream, "sha256").hexdigest()
            for device in devices:
                case = pairs_for_shape(cache, source, rows, columns, device)
                case.update(input_seed=seed, input_sha256=identity)
                cases.append(case)
    result = {
        "schema_version": 1, "operation": "analysis/precision", "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                 "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor())},
        "protocol": {"repeats_per_case": REPEATS, "discarded_warmups_per_backend": 1,
                     "order": "alternate CPU/GPU and GPU/CPU", "blas_threads": 1, "ridge": 0.1,
                     "work": "same worker operation and input; binary64 precision on both backends",
                     "wall_time_includes": ["new worker process", "input load and CPU alignment", "GPU transfer and compute",
                                             "output serialization and artifact writes"],
                     "cache": "warm kernel cache, fresh worker context for every measurement",
                     "preexisting_kernel_cache_configuration": bool(initial_cache),
                     "qualification": "upper paired 96.09% median GPU/CPU ratio below 0.90 and numerical parity passed",
                     "paired_median_interval_method": "second and eighth order statistics of nine paired ratios",
                     "input_generator": "NumPy PCG64 standard-normal matrix plus 0.25 times six-factor matrix product"},
        "cases": cases,
        "auto_eligible": any(case["auto_eligible"] for case in cases),
        "auto_policy": "explicit CUDA remains selectable; automatic selection remains CPU unless a validated crossover is enabled",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
