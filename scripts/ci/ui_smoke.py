"""Launch a task-owned source/frozen service, exercise the browser, and retain evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parents[2]


def get(url):
    with urllib.request.urlopen(url, timeout=3) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/ci/browser")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(args.exe.resolve())] if args.exe else [sys.executable, "-B", str(ROOT / "workbench.py")]
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUPY_CACHE_DIR=str(output / "cupy-cache"),
               CUDA_CACHE_PATH=str(output / "cuda-cache"))
    env.pop("PYTHONPATH", None)
    if not args.require_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    with (output / "service.log").open("w", encoding="utf-8") as log:
        service = subprocess.Popen([*command, "--serve", "--port", str(port), "--data-dir", str(output / "service-data")],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(180):
                if service.poll() is not None:
                    raise RuntimeError("Workbench service exited before becoming ready")
                try:
                    capabilities = get(base + "/api/capabilities")
                    break
                except (OSError, ValueError):
                    time.sleep(0.25)
            else:
                raise RuntimeError("Workbench service did not become ready")
            if args.require_gpu and not capabilities["gpu"]["available"]:
                raise RuntimeError("GPU browser qualification requires a visible numerical CUDA backend")
            previous = {row["id"] for row in get(base + "/api/jobs")}
            with (output / "browser.log").open("w", encoding="utf-8") as browser_log:
                result = subprocess.run([sys.executable, "-B", str(ROOT / "tests/ui_workbench.py"),
                                         "--base", base, "--screenshots", str(output)],
                                        env=env, cwd=ROOT, stdout=browser_log, stderr=subprocess.STDOUT, timeout=240)
            if result.returncode:
                raise RuntimeError(f"Browser qualification failed; see {output / 'browser.log'}")
            jobs = [row for row in get(base + "/api/jobs") if row["id"] not in previous]
            if not jobs or any(row["status"] != "completed" for row in jobs):
                raise RuntimeError("New browser runs were missing or did not complete")
            if args.require_gpu:
                exercised = {(row["engine"], row["operation"], row["result"]["backend"]["used"]) for row in jobs}
                required = {("analysis", "precision", "gpu"), ("planar", "run", "gpu"), ("planar", "verify", "gpu")}
                if not required <= exercised:
                    raise RuntimeError("Browser test did not execute the required GPU operations")
            proof = {"passed": True, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                     "require_gpu": args.require_gpu, "cases": [
                         {"id": row["id"], "engine": row["engine"], "operation": row["operation"],
                          "status": row["status"], "backend": row["result"]["backend"]} for row in jobs],
                     "test_sha256": hashlib.sha256((ROOT / "tests/ui_workbench.py").read_bytes()).hexdigest()}
            if args.exe:
                proof["executable_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
            (output / "ui.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
            print(json.dumps({"passed": True, "cases": len(jobs), "output": str(output)}))
        finally:
            if service.poll() is None:
                try:
                    children = psutil.Process(service.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in children:
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                service.terminate()
                try:
                    service.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait(timeout=5)


if __name__ == "__main__":
    main()
