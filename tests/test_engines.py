"""Exercise worker isolation, artifact contracts, and native CPU entry points."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native" / "build"


def run_worker(tmp_path, engine, operation, *, backend="cpu", device=0, inputs=None, parameters=None, succeeds=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    request = tmp_path / "request.json"
    answer = tmp_path / "result.json"
    request.write_text(json.dumps({
        "engine": engine, "operation": operation, "backend": backend, "device": device,
        "inputs": inputs or {}, "parameters": parameters or {}, "output_dir": str(tmp_path),
    }), encoding="utf-8")
    env = dict(os.environ, RENIGMA_WORKBENCH_ROOT=str(ROOT), PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    finished = subprocess.run(
        [sys.executable, "-B", str(ROOT / "backend" / "worker.py"), engine, str(request), str(answer)],
        cwd=tmp_path, env=env, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=150,
        check=False,
    )
    assert answer.is_file(), finished.stderr
    result = json.loads(answer.read_text(encoding="utf-8"))
    assert (finished.returncode == 0) is succeeds, finished.stderr
    assert (result["status"] == "ok") is succeeds
    assert (result["schema_version"], result["engine"], result["operation"]) == (1, engine, operation)
    for artifact in result["artifacts"].values():
        assert Path(artifact).is_file() and Path(artifact).is_relative_to(tmp_path)
    return result


def test_layered_gaps_replay(tmp_path):
    first = run_worker(tmp_path / "first", "layered", "run")
    assert first["summary"]["synthetic"]
    assert "SYNTHETIC" in Path(first["artifacts"]["viewer"]).read_text(encoding="utf-8")
    with np.load(first["artifacts"]["data"], allow_pickle=False) as data:
        assert np.isnan(data["g/y"]).any() and np.isfinite(data["g/y"]).any()
    second = run_worker(tmp_path / "second", "layered", "run", inputs={
        "spec": first["artifacts"]["spec"], "data": first["artifacts"]["data"],
    })
    assert second["summary"]["mode_hash"] == first["summary"]["mode_hash"]
    assert second["summary"]["levels"] == first["summary"]["levels"]


def test_analysis_reads_finite_masked_columns_and_real_scale_search(tmp_path):
    values = np.arange(100, dtype=float)
    present = np.ones(100, dtype=bool)
    present[[2, 11, 20, 46]] = False
    path = tmp_path / "observations.npz"
    np.savez(path, time=values, a=np.sin(values / 10), b=np.cos(values / 10),
             c=np.sin(values / 10) + np.cos(values / 10), a__present=present)
    precision = run_worker(tmp_path / "precision", "analysis", "precision", inputs={"data": str(path)})
    assert not precision["summary"]["synthetic"]
    assert precision["summary"]["missing_by_channel"] == {"a": 4, "b": 0, "c": 0}
    assert precision["summary"]["rows"] == 96
    matrix = np.asarray(precision["summary"]["affinity"])
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-14)
    assert not matrix.diagonal().any()
    assert all(check["passed"] for check in precision["summary"]["checks"]["affinity"])
    result = run_worker(tmp_path / "multiscale", "analysis", "multiscale", inputs={"data": str(path)},
                        parameters={"scales": [1, 2, 4]})
    scale = result["summary"]["multiscale"]
    assert scale["evaluations"] == 9
    assert ["a", "b"] in [peak["pair"] for peak in scale["peaks"]]


def test_analysis_synthetic_hierarchy_and_sheaf(tmp_path):
    result = run_worker(tmp_path / "hierarchy", "analysis", "analyze")
    assert len(result["summary"]["hierarchy"]) == 4
    assert result["summary"]["hierarchy"][0]["nodes"] == len(result["summary"]["channels"])
    closure = run_worker(tmp_path / "paths", "analysis", "sheaf")["summary"]
    assert closure["closure"]["is_consistent"] and not closure["negative_control"]["is_consistent"]


def test_missing_gpu_auto_cpu_and_strict_gpu_error(tmp_path):
    auto = run_worker(tmp_path / "a", "analysis", "precision", backend="auto", device=65_000)
    assert auto["backend"]["used"] == "cpu" and auto["backend"]["reason"]
    forced = run_worker(tmp_path / "b", "analysis", "precision", backend="gpu", device=65_000, succeeds=False)
    assert forced["backend"]["used"] is None and forced["error"]["code"] == "BackendUnavailable"
    spatial = run_worker(tmp_path / "c", "spatial", "run", backend="gpu", succeeds=False)
    assert "CPU only" in spatial["error"]["message"]


def test_direct_planar_equilateral_free_fall(tmp_path):
    result = run_worker(tmp_path, "planar", "run", parameters={
        "points": [[0.5, np.sqrt(3.0) / 2], [0.0, 0.0]], "horizon": 0.04,
    })
    assert result["summary"]["coordinates"] == "body"
    first, close = result["summary"]["trajectories"]
    assert first["label"] == 0 and first["time"] == 0.04
    assert np.linalg.norm(np.asarray(first["q"]).mean(axis=0)) < 1e-14
    radius = np.linalg.norm(np.subtract(*first["q"][:2]))
    assert abs(radius - (1 - 1.5 * 0.04**2)) < 4e-6
    assert (close["label"], close["time"]) == (4, 0.0)


@pytest.mark.skipif(not (NATIVE / "spatial-runner.exe").is_file(), reason="build the native CPU engine first")
def test_spatial_clocks_and_nonzero_com(tmp_path):
    result = run_worker(tmp_path, "spatial", "run", parameters={"steps": 32, "end_time": 0.05})
    summary = result["summary"]
    assert summary["ok"] and abs(summary["final"]["achieved"] - 0.05) < 1e-14
    initial = summary["initial"]
    mass = np.array(initial["mass"])
    initial_com = mass @ np.asarray(initial["q"]) / mass.sum()
    expected = initial_com + 0.05 * np.sum(initial["p"], axis=0) / mass.sum()
    actual = mass @ np.asarray(summary["final"]["q"]) / mass.sum()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


@pytest.mark.skipif(not (NATIVE / "renigma.dll").is_file(), reason="build the native Renigma library first")
def test_renigma_native_fixtures(tmp_path):
    walk = run_worker(tmp_path / "walk", "renigma", "walkforward")["summary"]
    assert walk["receipt_hex"].startswith("0x") and walk["receipt_hex"] != "0x0000000000000000"
    assert len(walk["equity_curve"]) == walk["rows"] + 1
    orbit = run_worker(tmp_path / "orbit", "renigma", "orbitlock")["summary"]
    assert orbit["status"] == 0 and orbit["orbitlock_ctx_bytes"] == 480
    seam = run_worker(tmp_path / "seam", "renigma", "veriseam")["summary"]
    assert seam["held_for_human"]
