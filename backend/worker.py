"""Run one engine in a fresh process and emit a versioned result document."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.dont_write_bytecode = True

from backend import engine_ops as ops, gpu


OPERATIONS = {
    "layered": {"run"},
    "analysis": {"analyze", "precision", "diffusion", "multiscale", "hierarchy", "sheaf", "involvement"},
    "renigma": {"walkforward", "orbitlock", "veriseam"},
    "spatial": {"run"},
    "planar": {"run", "verify"},
}


def _backend(engine, operation, requested, index):
    backend = {"requested": requested, "used": "cpu", "precision": "float64"}
    supported = engine == "planar" or (engine == "analysis" and operation in {"precision", "diffusion"})
    if requested == "cpu":
        return backend, None
    if not supported:
        if requested == "gpu":
            raise gpu.BackendUnavailable(f"operation {engine}/{operation} supports CPU only")
        backend["reason"] = f"operation {engine}/{operation} uses the CPU engine"
        return backend, None
    if requested == "auto" and engine == "analysis":
        backend["reason"] = "CPU selected because an end-to-end CUDA crossover has not been validated"
        return backend, None
    try:
        if engine == "planar" and not (ops.NATIVE / "solver.exe").is_file():
            raise gpu.BackendUnavailable("optional CUDA solver.exe has not been built")
        cuda = gpu.get_device(index)
    except gpu.BackendUnavailable as exc:
        if requested == "gpu":
            raise
        backend["reason"] = str(exc)
        return backend, None
    backend.update(cuda.describe(operation))
    if engine == "planar":
        backend["library"] = "CUDA native solver"
    return backend, cuda


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"request {label} must be a JSON object")
    return value


def _output_dir(request, response):
    folder = Path(request.get("output_dir", response.parent)).resolve()
    if not response.resolve().is_relative_to(folder):
        raise ValueError("result path must lie inside the job's output directory")
    artifacts = folder / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    return artifacts


def _complete(engine, operation, request, response, result):
    if engine not in OPERATIONS or operation not in OPERATIONS[engine]:
        raise ValueError(f"unknown operation {engine}/{operation}")
    if request.get("engine", engine) != engine:
        raise ValueError("request engine disagrees with the worker engine")
    inputs = _mapping(request.get("inputs", {}), "inputs")
    parameters = _mapping(request.get("parameters", {}), "parameters")
    requested = request.get("backend", "auto")
    if requested not in {"auto", "cpu", "gpu"}:
        raise ValueError("backend must be auto, cpu, or gpu")
    index = ops._integer(request.get("device", request.get("device_index", 0)), "device", 0, 65_535)
    result["backend"]["requested"] = requested
    backend, cuda = _backend(engine, operation, requested, index)
    result["backend"] = backend
    if engine in ops.VENDOR:
        sys.path.insert(0, str(ops.VENDOR[engine]))
    out = _output_dir(request, response)
    function = getattr(ops, engine)
    if engine in {"analysis", "planar"}:
        summary, artifacts = function(operation, inputs, parameters, out, cuda)
    else:
        summary, artifacts = function(operation, inputs, parameters, out)
    if engine == "analysis" and operation == "diffusion" and cuda and summary["affinity_family"] == "precision":
        result["backend"]["accelerated_operations"] = ["precision", "diffusion"]
    if engine == "planar" and not cuda:
        result["backend"]["library"] = "SciPy DOP853"
    result.update(status="ok", summary=summary, artifacts=artifacts)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print("Usage: worker.py ENGINE REQUEST_JSON OUTPUT_JSON", file=sys.stderr)
        return 2
    engine, request_path, response_path = args
    response = Path(response_path).resolve()
    result = {"schema_version": 1, "engine": engine, "operation": None, "status": "error",
              "backend": {"requested": None, "used": None}, "summary": {}, "artifacts": {}}
    code = 0
    try:
        request = _mapping(json.loads(Path(request_path).read_text(encoding="utf-8-sig")), "body")
        operation = request.get("operation")
        result["operation"] = operation
        _complete(engine, operation, request, response, result)
    except Exception as exc:
        code = 1
        result["error"] = {"code": type(exc).__name__, "message": str(exc)}
        if result["backend"]["used"] is not None:
            result["backend"]["attempted"] = result["backend"]["used"]
            result["backend"]["used"] = None
        traceback.print_exc()
    response.parent.mkdir(parents=True, exist_ok=True)
    temporary = response.with_name(f".{response.name}.tmp")
    ops.write_json(temporary, result)
    temporary.replace(response)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
