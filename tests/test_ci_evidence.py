"""CI policy must preserve failed criteria and fail closed on evidence loss."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/checks.py"
SPEC = importlib.util.spec_from_file_location("ci_checks", SCRIPT)
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)


@pytest.fixture
def kernel():
    return {"lock_verified": {"criteria.json": True}, "results": {
        "valid": {"pass": True, "detail": {}},
        "historical_limit": {"pass": False, "detail": {"measured": 0.1}},
    }}


def test_known_research_failure_remains_failed_and_visible(kernel):
    original = copy.deepcopy(kernel)
    report = checks.evaluate_layered(kernel, original, "kernel")
    assert kernel == original
    assert report["failed"] == 1 and report["all_criteria_passed"] is False
    assert report["failed_criteria"] == ["historical_limit"]


@pytest.mark.parametrize("change", ["new_failure", "missing_test", "lock_drift", "unscored", "exception"])
def test_ci_blocks_new_failures_or_evidence_loss(kernel, change):
    actual = copy.deepcopy(kernel)
    if change == "new_failure":
        actual["results"]["valid"]["pass"] = False
    elif change == "missing_test":
        del actual["results"]["valid"]
    elif change == "lock_drift":
        actual["lock_verified"]["criteria.json"] = False
    elif change == "unscored":
        actual["results"]["valid"]["pass"] = None
    else:
        actual["results"]["historical_limit"]["detail"] = {"exception": "new unexpected runtime failure"}
    with pytest.raises(ValueError):
        checks.evaluate_layered(actual, kernel, "kernel")


@pytest.mark.parametrize("body", [
    '<testsuites><testsuite tests="0" failures="0" errors="0"/></testsuites>',
    '<testsuites><testsuite tests="1" failures="1" errors="0"/></testsuites>',
    '<testsuites><testsuite tests="1" failures="0" errors="1"/></testsuites>',
])
def test_empty_or_failing_junit_cannot_qualify(tmp_path, body):
    path = tmp_path / "suite.xml"
    path.write_text(body)
    with pytest.raises(ValueError):
        checks.junit(path)


@pytest.fixture
def build_evidence(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("ci_attest", SCRIPT.with_name("attest.py"))
    attest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attest)
    monkeypatch.setattr(attest, "ROOT", tmp_path)
    monkeypatch.setattr(attest.subprocess, "check_output", lambda *a, **k: "a" * 40)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    executable = tmp_path / "application.exe"
    executable.write_bytes(b"test binary identity")
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    documents = {
        "checks/checks.json": {"passed": True, "require_gpu": True,
            "workbench": {"tests": 1, "failures": 0, "errors": 0, "skipped": 0},
            "analysis": {"tests": 1, "failures": 0, "errors": 0, "skipped": 0},
            "all_research_criteria_passed": False},
        "browser/ui.json": {"passed": True, "require_gpu": True, "executable_sha256": digest},
        "desktop/desktop-smoke.json": {"passed": True},
        "hypergraph.json": {"harness_qualified": True, "qualification_scope": "test metadata fixture"},
    }
    cases = [{"engine": engine, "operation": operation, "passed": True,
              "backend": {"used": "gpu", "device": device}}
             for device in (0, 1) for engine, operation in (("analysis", "precision"), ("analysis", "diffusion"),
                                                            ("planar", "run"), ("planar", "verify"))]
    for name, cpu in (("package", False), ("package-cpu", True)):
        documents[f"{name}/summary.json"] = {"passed": True, "sha256": digest, "cpu_only": cpu,
            "developer_paths_hidden": True, "system_toolkit_hidden": True,
            "cases": [{"passed": True, "backend": {"used": "cpu"}}] if cpu else copy.deepcopy(cases)}

    def write():
        for name, document in documents.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document))

    return attest, executable, documents, write


def test_runtime_report_preserves_open_research_scope(build_evidence):
    attest, executable, _, write = build_evidence
    write()
    report = attest.assemble(executable.parent, executable)
    assert report["all_research_criteria_passed"] is False
    assert report["clean_machine_test"]["performed"] is False


@pytest.mark.parametrize("change", ["unqualified_harness", "stale_binary", "failed_case", "missing_device", "skipped_tests"])
def test_runtime_metadata_rejects_stale_incomplete_or_failed_evidence(build_evidence, change):
    attest, executable, documents, write = build_evidence
    if change == "unqualified_harness":
        documents["hypergraph.json"]["harness_qualified"] = False
    elif change == "stale_binary":
        documents["browser/ui.json"]["executable_sha256"] = "b" * 64
    elif change == "failed_case":
        documents["package/summary.json"]["cases"][0]["passed"] = False
    elif change == "missing_device":
        documents["package/summary.json"]["cases"].pop()
    else:
        documents["checks/checks.json"]["workbench"]["skipped"] = 1
    write()
    with pytest.raises(ValueError):
        attest.assemble(executable.parent, executable)
