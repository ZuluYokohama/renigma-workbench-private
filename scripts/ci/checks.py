"""Run isolated suites and preserve known failing research criteria as failures."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def junit(path):
    totals = dict.fromkeys(("tests", "failures", "errors", "skipped"), 0)
    for suite in ET.parse(path).getroot().iter("testsuite"):
        for field in totals:
            totals[field] += int(suite.attrib.get(field, 0))
    if not totals["tests"] or totals["failures"] or totals["errors"]:
        raise ValueError(f"Test suite did not pass: {totals}")
    return totals


def evaluate_layered(actual, baseline, suite):
    """Allow only declared historical failures; never rewrite their pass field."""
    expected_rows, rows = baseline["results"], actual["results"]
    if set(rows) != set(expected_rows):
        raise ValueError(f"{suite}: criterion identities changed; review the baseline explicitly")
    if suite == "kernel":
        locks = actual["lock_verified"]
        locked = bool(locks) and all(value is True for value in locks.values())
    else:
        locked = actual["summary"]["lock_hashes_match"] is True
    if not locked:
        raise ValueError(f"{suite}: criterion lock mismatch")
    for name, row in rows.items():
        detail = row.get("detail")
        if row.get("traceback") or (isinstance(detail, dict) and "exception" in detail):
            raise ValueError(f"{suite}: unexpected exception in {name}")
        if isinstance(detail, str) and detail.startswith("EXCEPTION "):
            raise ValueError(f"{suite}: unexpected exception in {name}")
        if row["pass"] is not None and not isinstance(row["pass"], bool):
            raise ValueError(f"{suite}: invalid criterion result {name}")
        if row["pass"] is None and expected_rows[name]["pass"] is not None:
            raise ValueError(f"{suite}: scored criterion became unscored: {name}")
    failed = sorted(name for name, row in rows.items() if row["pass"] is False)
    known = {name for name, row in expected_rows.items() if row["pass"] is False}
    unexpected = sorted(set(failed) - known)
    if unexpected:
        raise ValueError(f"{suite}: new failing criteria: {unexpected}")
    return {"locks_verified": True, "all_criteria_passed": not failed,
            "passed": sum(row["pass"] is True for row in rows.values()),
            "failed": len(failed), "failed_criteria": failed,
            "unscored": sorted(name for name, row in rows.items() if row["pass"] is None),
            "policy": "known failures remain failed; new failures, missing criteria, exceptions and lock drift block CI"}


def run(command, *, cwd, log, env):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=1200, check=False)
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
        raise RuntimeError(f"Command exited {result.returncode}; see {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/ci/checks")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WORKBENCH_REQUIRE_GPU="1" if args.require_gpu else "0",
               PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    if not args.require_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    python = sys.executable
    run([python, "-B", "-m", "pytest", "tests", "-q", "--junitxml", str(output / "workbench.xml")],
        cwd=ROOT, log=output / "workbench.log", env=env)
    workbench = junit(output / "workbench.xml")
    if args.require_gpu and workbench["skipped"]:
        raise RuntimeError("GPU qualification must not silently skip workbench tests")
    run([python, "-B", "-m", "pytest", "tests", "-q", "--junitxml", str(output / "analysis.xml")],
        cwd=ROOT / "vendor/analysis", log=output / "analysis.log", env=env)
    analysis = junit(output / "analysis.xml")
    if analysis["skipped"]:
        raise RuntimeError("Analysis qualification must not silently skip tests")
    layered = {}
    for suite, runner, filename in (
        ("kernel", "tests/kernel/run_kernel_criteria.py", "kernel_results.json"),
        ("core", "tests/core/run_preregistered.py", "preregistered_results.json"),
    ):
        directory = output / ("layered-" + suite)
        directory.mkdir(exist_ok=True)
        criterion_env = dict(env, NETWORK_ENGINE_TEST_OUT=str(directory))
        run([python, "-B", runner], cwd=ROOT / "vendor/layered", log=directory / "run.log", env=criterion_env)
        baseline = ROOT / "evidence/layered-criteria" / filename
        layered[suite] = evaluate_layered(load(directory / filename), load(baseline), suite)
        layered[suite]["baseline_sha256"] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    report = {"passed": True, "scope": "software regression checks; historical Layered failures remain open",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "github_sha": os.environ.get("GITHUB_SHA"), "require_gpu": args.require_gpu,
              "workbench": workbench, "analysis": analysis, "layered": layered,
              "all_research_criteria_passed": all(row["all_criteria_passed"] for row in layered.values())}
    (output / "checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = ("## Workbench verification\n\n"
               f"Workbench: {workbench['tests']} tests, {workbench['skipped']} skipped. "
               f"Analysis: {analysis['tests']} tests.\n\n"
               "| Locked Layered suite | Passed | Failed (still open) |\n|---|---:|---:|\n" +
               "".join(f"| {name} | {row['passed']} | {row['failed']} |\n" for name, row in layered.items()) +
               "\nCI accepts the declared historical failures for regression tracking; this does not clear those research criteria.\n")
    (output / "summary.md").write_text(summary, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
            stream.write(summary)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
