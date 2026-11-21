"""Local job service shared by the desktop shell and browser client."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4
import zipfile

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.paths import ROOT, STATE, RUNS, DATASETS, initialize

@asynccontextmanager
async def lifespan(_app):
    yield
    shutdown_workers()


app = FastAPI(title="Renigma Workbench", docs_url=None, redoc_url=None, lifespan=lifespan)
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench")
lock = threading.RLock()
processes = {}
cancelled = set()
scheduled = set()
ALLOWED = {
    "layered": ("run",),
    "analysis": ("analyze", "precision", "diffusion", "multiscale", "hierarchy", "sheaf", "involvement"),
    "renigma": ("walkforward", "orbitlock", "veriseam"),
    "spatial": ("run",),
    "planar": ("run", "verify"),
}


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    return value


def atomic_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(25):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(0.02)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def engine_identity(engine):
    identity = {}
    names = {"renigma": ("renigma.dll",), "spatial": ("spatial-runner.exe",),
             "planar": ("solver.exe", "filter.exe")}.get(engine, ())
    for name in names:
        path = ROOT / "native" / "build" / name
        if path.is_file():
            identity[f"native/build/{name}"] = digest(path)
    vendor = ROOT / "vendor" / engine
    if vendor.is_dir():
        tree = hashlib.sha256()
        for path in sorted(vendor.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            tree.update(path.relative_to(vendor).as_posix().encode())
            tree.update(bytes.fromhex(digest(path)))
        identity[f"vendor/{engine}/python-tree"] = tree.hexdigest()
    return identity


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def job_dir(job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(404, "Unknown run")
    directory = RUNS / job_id
    if not (directory / "job.json").is_file():
        raise HTTPException(404, "Unknown run")
    return directory


def read_job(directory):
    with lock:
        return json.loads((directory / "job.json").read_text(encoding="utf-8"))


def update(directory, **values):
    with lock:
        record = read_job(directory)
        record.update(values, updated_at=timestamp())
        atomic_json(directory / "job.json", record)
        return record


@app.middleware("http")
async def local_only(request: Request, call_next):
    host = request.headers.get("host", "").split(":", 1)[0]
    origin = request.headers.get("origin")
    if host not in ("127.0.0.1", "localhost", "testserver"):
        return JSONResponse({"detail": "Use the local workbench address"}, status_code=403)
    if origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Origin does not match the workbench"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class JobRequest(BaseModel):
    engine: str
    operation: str = "run"
    inputs: dict = Field(default_factory=dict)
    parameters: dict = Field(default_factory=dict)
    backend: str = "auto"
    device: int = Field(default=0, ge=0)


def input_file(value):
    path = Path(value).resolve()
    if not path.is_relative_to(DATASETS.resolve()) or not path.is_file():
        raise HTTPException(400, "Select an uploaded local dataset")
    return path


@app.get("/api/capabilities")
def capabilities():
    from backend.gpu import capabilities as gpu_capabilities
    devices = gpu_capabilities()
    return {"version": "0.1.0", "private": True, "engines": ALLOWED,
            "gpu": devices, "data_dir": str(STATE), "synthetic_default": True}


@app.get("/api/jobs")
def jobs():
    initialize()
    records = []
    for path in RUNS.glob("*/job.json"):
        try:
            with lock:
                record = read_job(path.parent)
                if record["status"] in ("running", "queued") and record["id"] not in scheduled:
                    record = update(path.parent, status="interrupted", message="Application stopped before completion")
            records.append(record)
        except (OSError, ValueError, KeyError):
            continue
    return sorted(records, key=lambda item: item["created_at"], reverse=True)


@app.get("/api/validation")
def validation():
    path = ROOT / "evidence" / "release-validation.json"
    if not path.is_file():
        return {"status": "in_progress", "message": "Release verification is still running"}
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


def _execute(job_id):
    directory = job_dir(job_id)
    with lock:
        if job_id in cancelled:
            return
        update(directory, status="running", message="Computing with the selected engine", progress=None)
    request = json.loads((directory / "request.json").read_text())
    if getattr(sys, "frozen", False):
        argv = [sys.executable, "--worker", request["engine"], str(directory / "request.json"), str(directory / "result.json")]
    else:
        argv = [sys.executable, "-B", str(ROOT / "backend" / "worker.py"), request["engine"],
                str(directory / "request.json"), str(directory / "result.json")]
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               RENIGMA_WORKBENCH_ROOT=str(ROOT), OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    started = time.perf_counter()
    try:
        with (directory / "worker.log").open("wb") as log:
            with lock:
                if job_id in cancelled:
                    return
                process = subprocess.Popen(argv, cwd=directory, env=env, stdout=log, stderr=log,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                processes[job_id] = process
            code = process.wait(timeout=3600)
        if job_id in cancelled:
            return
        result_path = directory / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
        if code or result.get("status") != "ok":
            raise RuntimeError(str(result.get("error", "The engine failed. Open its run log for details.")))
        artifacts = {}
        for name, source in result.get("artifacts", {}).items():
            path = Path(source).resolve()
            if path.is_file() and path.is_relative_to(directory.resolve()):
                relative = path.relative_to(directory).as_posix()
                artifacts[name] = {"path": relative, "sha256": digest(path), "bytes": path.stat().st_size}
        result["artifacts"] = artifacts
        update(directory, status="completed", progress=1, message="Run completed", result=result,
               artifacts=artifacts, elapsed_seconds=time.perf_counter() - started)
    except Exception as error:
        if job_id not in cancelled:
            process = processes.get(job_id)
            if process and process.poll() is None:
                stop_process(process)
            update(directory, status="failed", progress=None, message="Run failed", error=str(error),
                   elapsed_seconds=time.perf_counter() - started)
    finally:
        with lock:
            processes.pop(job_id, None)
            scheduled.discard(job_id)


def execute(job_id):
    try:
        _execute(job_id)
    except Exception as error:
        directory = job_dir(job_id)
        update(directory, status="failed", progress=None, message="Worker could not start", error=str(error))
    finally:
        with lock:
            scheduled.discard(job_id)


@app.post("/api/jobs", status_code=202)
def create_job(body: JobRequest):
    initialize()
    if body.engine not in ALLOWED or body.operation not in ALLOWED[body.engine]:
        raise HTTPException(400, "Unsupported engine operation")
    if body.backend not in ("cpu", "auto", "gpu"):
        raise HTTPException(400, "Choose CPU, Auto, or Require GPU")
    payload = body.model_dump()
    sources = {}
    for key, value in payload["inputs"].items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,40}", key) or not isinstance(value, str):
            raise HTTPException(400, "Input names must be simple labels with uploaded file paths")
        sources[key] = input_file(value)
    directory = RUNS / uuid4().hex
    directory.mkdir()
    hashes = {}
    for key, source in sources.items():
        target = directory / "inputs" / f"{key}{source.suffix}"
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        payload["inputs"][key] = str(target)
        hashes[key] = digest(target)
    payload["output_dir"] = str(directory)
    atomic_json(directory / "request.json", payload)
    record = {"id": directory.name, "engine": body.engine, "operation": body.operation, "status": "queued",
              "progress": 0, "message": "Waiting for the worker", "created_at": timestamp(),
              "updated_at": timestamp(), "request": body.model_dump(), "input_hashes": hashes,
              "request_sha256": digest(directory / "request.json"), "result": None, "error": None, "artifacts": {}}
    record["software_hashes"] = {
        str(path.relative_to(ROOT)).replace("\\", "/"): digest(path)
        for path in (ROOT / "evidence" / "source-manifest.json", ROOT / "backend" / "worker.py",
                     ROOT / "backend" / "engine_ops.py", ROOT / "backend" / "gpu.py") if path.is_file()
    }
    record["software_hashes"].update(engine_identity(body.engine))
    with lock:
        atomic_json(directory / "job.json", record)
        scheduled.add(directory.name)
    pool.submit(execute, directory.name)
    return record


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return read_job(job_dir(job_id))


def stop_process(process):
    import psutil
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        parent.kill()
        process.wait(timeout=5)
    except (psutil.NoSuchProcess, subprocess.TimeoutExpired):
        pass


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    directory = job_dir(job_id)
    with lock:
        record = read_job(directory)
        if record["status"] not in ("running", "queued"):
            return record
        cancelled.add(job_id)
        process = processes.get(job_id)
        if process:
            stop_process(process)
        return update(directory, status="cancelled", progress=None, message="Run cancelled")


@app.post("/api/datasets")
async def upload(file: UploadFile = File(...)):
    initialize()
    extension = Path(file.filename or "").suffix.lower()
    if extension not in (".csv", ".las", ".wits", ".rec", ".npz", ".json", ".txt", ".dat", ".sql"):
        raise HTTPException(400, "Choose CSV, LAS, WITS, JSON, NPZ, text, or SQL data")
    target = DATASETS / (uuid4().hex + extension)
    total = 0
    try:
        with target.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > 1024 ** 3:
                    raise HTTPException(413, "Dataset exceeds the 1 GiB import limit")
                output.write(chunk)
        preview = {"format": extension, "bytes": total}
        if extension == ".npz":
            with zipfile.ZipFile(target) as archive:
                if sum(info.file_size for info in archive.infolist()) > 2 * 1024 ** 3:
                    raise HTTPException(400, "Expanded NPZ exceeds the 2 GiB preview limit")
                preview["arrays"] = []
                for info in archive.infolist()[:64]:
                    if not info.filename.endswith(".npy"):
                        raise ValueError("NPZ entries must be NumPy arrays")
                    with archive.open(info) as stream:
                        version = np.lib.format.read_magic(stream)
                        shape, _, dtype = np.lib.format._read_array_header(stream, version)
                    if dtype.hasobject:
                        raise ValueError("Object arrays are unsupported")
                    preview["arrays"].append({"name": info.filename[:-4], "shape": list(shape), "dtype": str(dtype)})
        elif extension == ".json":
            value = json.loads(target.read_text(encoding="utf-8-sig"))
            preview["keys"] = list(value)[:32] if isinstance(value, dict) else []
        else:
            with target.open(encoding="utf-8-sig", errors="replace") as stream:
                preview["lines"] = [line.rstrip()[:500] for _, line in zip(range(6), stream)]
        return {"id": target.stem, "path": str(target), "name": Path(file.filename).name,
                "sha256": digest(target), "preview": preview}
    except (json.JSONDecodeError, ValueError, zipfile.BadZipFile) as error:
        target.unlink(missing_ok=True)
        raise HTTPException(400, f"Invalid dataset: {error}") from error
    except Exception:
        target.unlink(missing_ok=True)
        raise


@app.get("/api/jobs/{job_id}/artifacts/{filename:path}")
def artifact(job_id: str, filename: str):
    directory = job_dir(job_id)
    file = (directory / filename).resolve()
    if not file.is_relative_to(directory.resolve()) or not file.is_file():
        raise HTTPException(404, "Artifact unavailable")
    return FileResponse(file, filename=file.name)


@app.post("/api/export/{job_id}")
def export(job_id: str):
    directory = job_dir(job_id)
    record = read_job(directory)
    if record["status"] != "completed":
        raise HTTPException(409, "Export is available after a run completes")
    output = directory / "run-bundle.zip"
    with zipfile.ZipFile(output.with_suffix(".pending"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name not in ("run-bundle.zip", "run-bundle.pending"):
                archive.write(path, path.relative_to(directory))
    output.with_suffix(".pending").replace(output)
    return {"path": f"/api/jobs/{job_id}/artifacts/run-bundle.zip", "sha256": digest(output)}


frontend = ROOT / "frontend" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="workbench")


def shutdown_workers():
    with lock:
        for job_id in list(scheduled):
            cancelled.add(job_id)
            if job_id in processes:
                stop_process(processes[job_id])
            directory = RUNS / job_id
            if (directory / "job.json").is_file():
                update(directory, status="interrupted", message="Application closed during the run", progress=None)
        pool.shutdown(wait=False, cancel_futures=True)
