import importlib
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest


@pytest.fixture
def service(tmp_path, monkeypatch):
    from backend import server
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "DATASETS", tmp_path / "datasets")
    monkeypatch.setattr(server, "STATE", tmp_path)
    server.RUNS.mkdir()
    server.DATASETS.mkdir()
    monkeypatch.setattr(server, "initialize", lambda: None)
    server.scheduled.clear()
    server.cancelled.clear()
    server.processes.clear()
    yield server, TestClient(server.app)


def test_dataset_validation_and_origin(service):
    server, client = service
    assert client.post("/api/datasets", files={"file": ("input.py", b"print('no')")}).status_code == 400
    assert client.post("/api/datasets", files={"file": ("bad.json", b"{broken")}).status_code == 400
    assert client.get("/api/jobs", headers={"Host": "attacker.example"}).status_code == 403
    assert client.post("/api/jobs", headers={"Origin": "https://attacker.example"}, json={"engine": "spatial"}).status_code == 403
    assert not list(server.DATASETS.iterdir())


def test_input_paths_are_scoped_to_uploaded_datasets(service):
    server, client = service
    response = client.post("/api/jobs", json={"engine": "spatial", "inputs": {"data": str(Path(__file__))}})
    assert response.status_code == 400
    response = client.post("/api/datasets", files={"file": ("points.csv", b"time,x,y\n0,1,2\n1,2,3\n")})
    assert response.status_code == 200
    uploaded = response.json()
    assert uploaded["preview"]["lines"][0] == "time,x,y"
    assert len(uploaded["sha256"]) == 64
    response = client.post("/api/jobs", json={"engine": "spatial", "inputs": {"../escape": uploaded["path"]}})
    assert response.status_code == 400


def test_queued_jobs_do_not_become_interrupted_and_can_cancel(service, monkeypatch):
    server, client = service
    queued = []
    monkeypatch.setattr(server.pool, "submit", lambda callback, job_id: queued.append(job_id))
    response = client.post("/api/jobs", json={"engine": "spatial", "backend": "cpu"})
    assert response.status_code == 202
    job = response.json()
    assert client.get("/api/jobs").json()[0]["status"] == "queued"
    assert queued == [job["id"]]
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    server.execute(job["id"])
    assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "cancelled"


def test_artifact_path_confinement_and_incomplete_export(service, monkeypatch):
    server, client = service
    monkeypatch.setattr(server.pool, "submit", lambda *_: None)
    job = client.post("/api/jobs", json={"engine": "spatial"}).json()
    assert client.get(f"/api/jobs/{job['id']}/artifacts/..%2f..%2ftest_service.py").status_code == 404
    assert client.post(f"/api/export/{job['id']}").status_code == 409


def test_completed_bundle_has_frozen_inputs_and_hashes(service, monkeypatch):
    server, client = service
    monkeypatch.setattr(server.pool, "submit", lambda *_: None)
    uploaded = client.post("/api/datasets", files={"file": ("state.json", b'{"q":[[1,2,3]]}')}).json()
    job = client.post("/api/jobs", json={"engine": "spatial", "inputs": {"data": uploaded["path"]}}).json()
    directory = server.job_dir(job["id"])
    request = json.loads((directory / "request.json").read_text())
    frozen = Path(request["inputs"]["data"])
    assert frozen.parent == directory / "inputs"
    assert server.digest(frozen) == job["input_hashes"]["data"]
    Path(uploaded["path"]).write_text("modified after submission")
    assert server.digest(frozen) == job["input_hashes"]["data"]
    server.update(directory, status="completed", result={"summary": {"ok": True}})
    result = client.post(f"/api/export/{job['id']}").json()
    response = client.get(result["path"])
    assert response.status_code == 200 and response.content.startswith(b"PK")


def test_polling_during_state_commits_keeps_worker_state_consistent(service, monkeypatch):
    server, client = service
    monkeypatch.setattr(server.pool, "submit", lambda *_: None)
    job = client.post("/api/jobs", json={"engine": "spatial"}).json()
    directory = server.job_dir(job["id"])
    errors = []

    def commit_states():
        try:
            for number in range(200):
                server.update(directory, message=f"checkpoint {number}")
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=commit_states)
    worker.start()
    for _ in range(100):
        assert client.get("/api/jobs").json()[0]["status"] == "queued"
    worker.join(timeout=10)
    assert not worker.is_alive() and not errors
    assert server.read_job(directory)["message"] == "checkpoint 199"
    assert not (directory / "job.pending").exists()
