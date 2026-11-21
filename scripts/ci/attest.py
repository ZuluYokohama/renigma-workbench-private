"""Stage current build evidence; keep prior research results explicitly historical."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def assemble(directory, executable):
    executable_hash = sha(executable)
    checks = load(directory / "checks/checks.json")
    browser = load(directory / "browser/ui.json")
    desktop = load(directory / "desktop/desktop-smoke.json")
    graph = load(directory / "hypergraph.json")
    if not checks["passed"] or not checks["require_gpu"]:
        raise ValueError("Current GPU software regression checks are required")
    if any(checks[suite]["failures"] or checks[suite]["errors"] or checks[suite]["skipped"]
           for suite in ("workbench", "analysis")):
        raise ValueError("Release suites must pass without skipped tests")
    if not browser["passed"] or not browser["require_gpu"] or browser["executable_sha256"] != executable_hash:
        raise ValueError("Fresh browser evidence does not match the executable")
    if not desktop["passed"]:
        raise ValueError("Current desktop renderer check is required")
    if graph.get("harness_qualified") is not True:
        raise ValueError("Actual Jovin native/AST qualification is required")
    package_reports = {}
    for name, cpu_only in (("package", False), ("package-cpu", True)):
        report = load(directory / name / "summary.json")
        if not report["passed"] or report["sha256"] != executable_hash or report["cpu_only"] is not cpu_only:
            raise ValueError(f"Fresh {name} evidence does not match the executable")
        if not report["cases"] or any(row.get("passed") is not True for row in report["cases"]):
            raise ValueError("A package summary cannot conceal failed or absent workflow checks")
        if not report["developer_paths_hidden"] or not report["system_toolkit_hidden"]:
            raise ValueError("Packaged checks must hide developer tools and system toolkit")
        if not cpu_only:
            exercised = {(row["engine"], row["operation"], row["backend"].get("device"))
                         for row in report["cases"] if row["backend"]["used"] == "gpu"}
            required = {(engine, operation, device) for device in (0, 1)
                        for engine, operation in (("analysis", "precision"), ("analysis", "diffusion"),
                                                  ("planar", "run"), ("planar", "verify"))}
            if not required <= exercised:
                raise ValueError("The release qualification requires both validated CUDA devices")
        package_reports[name] = report
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if os.environ.get("GITHUB_SHA") and os.environ["GITHUB_SHA"] != commit:
        raise ValueError("Checked-out source does not match the dispatched GitHub commit")
    if os.environ.get("GITHUB_ACTIONS") == "true" and checks.get("github_sha") != commit:
        raise ValueError("Software regression evidence came from another GitHub commit")
    references = []
    for filename in ("release-validation.json", "gpu-benchmark.json", "windows-spatial-reference-convergence.json",
                     "windows-spatial-fine-reference.json", "planar-fatbin-replay/replay.json"):
        path = ROOT / "evidence" / filename
        if path.is_file():
            references.append({"path": "evidence/" + filename, "sha256": sha(path),
                               "scope": "historical numerical/research baseline, not rerun or newly certified by this CI job"})
    return {"version": "0.1.0", "status": "private_release_candidate", "signed": False,
            "created_utc": datetime.now(timezone.utc).isoformat(), "source_commit": commit,
            "github_run_id": os.environ.get("GITHUB_RUN_ID"), "executable_sha256": executable_hash,
            "software_checks": checks, "packaged_tests": package_reports,
            "packaged_browser": browser, "desktop_renderer": desktop,
            "hypergraph": {"path": "hypergraph.json", "sha256": sha(directory / "hypergraph.json"),
                           "harness_qualified": True, "qualification_scope": graph.get("qualification_scope")},
            "all_research_criteria_passed": checks["all_research_criteria_passed"],
            "historical_research_baselines": references,
            "installer_validation": "Recorded separately after compilation in the release manifest and source evidence/installer-smoke.json.",
            "clean_machine_test": {"performed": False, "reason": "Qualification on a development workstation is not a separate clean Windows machine."},
            "requirements": "Windows x64 AVX2/FMA3; WebView2 for desktop; compatible NVIDIA driver for CUDA"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    directory, executable = args.evidence.resolve(), args.exe.resolve()
    report = assemble(directory, executable)
    staged = executable.parent / "_internal/evidence"
    staged.mkdir(parents=True, exist_ok=True)
    destination = staged / "release-validation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (directory / "release-validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.copyfile(directory / "hypergraph.json", staged / "hypergraph.json")
    print(json.dumps({"passed": True, "source_commit": report["source_commit"], "staged": str(destination)}))


if __name__ == "__main__":
    main()
