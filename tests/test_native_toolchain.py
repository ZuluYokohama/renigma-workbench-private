"""Alternate CPU compilers must be explicit, identified, and fail closed."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh")
pytestmark = pytest.mark.skipif(sys.platform != "win32" or PWSH is None,
                                reason="Windows PowerShell executable fixtures are required")


def quoted(value):
    return "'" + str(value).replace("'", "''") + "'"


def run_ps(script, cwd=ROOT):
    return subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-Command", script],
                          cwd=cwd, capture_output=True, text=True)


def select(tmp_path, *, versions=None, failed=None, missing=None, installed=True, shim=False):
    versions = versions or {"clang": "20.1.8", "lld": "20.1.8", "ninja": "1.13.2"}
    applications = {}
    for name, prefix in (("clang", "clang version "), ("lld", "LLD "), ("ninja", "")):
        path = tmp_path / f"{name}.cmd"
        path.write_text(f"@echo off\necho {prefix}{versions[name]}\nexit /b {7 if failed == name else 0}\n")
        applications[name] = path
    source = tmp_path / "native_toolchain.ps1"
    shutil.copyfile(ROOT / "scripts/native_toolchain.ps1", source)
    marker = tmp_path / "pinned-called"
    (tmp_path / "setup_tools.ps1").write_text(
        f"Set-Content -LiteralPath {quoted(marker)} -Value called\n"
        "[pscustomobject]@{"
        + ";".join(f"{key}={quoted(applications[name])}" for key, name in
                   (("Clang", "clang"), ("Lld", "lld"), ("Ninja", "ninja"))) + "}\n")
    discovery = dict(applications)
    chocolatey = tmp_path / "choco"
    if shim:
        shim_path = chocolatey / "bin/ninja.cmd"
        shim_path.parent.mkdir(parents=True)
        shim_path.write_text(f"@echo off\necho Target: '{applications['ninja']}'\nexit /b -1\n")
        discovery["ninja"] = shim_path
    names = {"clang": "clang-cl.exe", "lld": "lld-link.exe", "ninja": "ninja.exe"}
    mapping = ";".join(f"{quoted(names[name])}={quoted(path)}" for name, path in discovery.items() if name != missing)
    report = tmp_path / "toolchain.json"
    result = tmp_path / "result.json"
    summary = tmp_path / "summary.md"
    process = run_ps(f"""
$ErrorActionPreference = 'Stop'
$env:ChocolateyInstall = {quoted(chocolatey) if shim else "''"}
$env:GITHUB_STEP_SUMMARY = {quoted(summary)}
. {quoted(source)}
$resolved = @{{{mapping}}}
function Get-Command {{
    param([string]$Name, $CommandType, $ErrorAction)
    if (!$resolved.ContainsKey($Name)) {{ throw "Missing PATH application: $Name" }}
    [pscustomobject]@{{Source = $resolved[$Name]}}
}}
$tools = @(Get-NativeToolchain {'-UseInstalledTools' if installed else ''} -ReportPath {quoted(report)})
if ($tools.Count -ne 1) {{ throw 'Toolchain selection polluted the success stream.' }}
$tools[0] | ConvertTo-Json | Set-Content -LiteralPath {quoted(result)}
""")
    return process, json.loads(report.read_text(encoding="utf-8")), applications, marker, result, summary


def test_installed_profile_records_the_executables_used_without_downloading(tmp_path):
    process, report, applications, marker, result, summary = select(tmp_path)
    assert process.returncode == 0, process.stderr
    assert report["status"] == "validated" and report["profile"] == "hosted-cpu-installed"
    assert not marker.exists()
    selected = json.loads(result.read_text(encoding="utf-8-sig"))
    for name, field in (("clang", "Clang"), ("lld", "Lld"), ("ninja", "Ninja")):
        actual = report["tools"][name]
        assert Path(actual["path"]) == applications[name] == Path(selected[field])
        assert actual["sha256"] == hashlib.sha256(applications[name].read_bytes()).hexdigest()
        assert actual["version_matches"] and actual["version_exit_code"] == 0
        assert actual["sha256"] in summary.read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("tool,version", [
    ("clang", "23.1.6"), ("clang", "20.1.8-git"),
    ("lld", "19.1.0"), ("lld", "20.1.8-git"),
    ("ninja", "1.12.0"), ("ninja", "1.13.2.extra"),
])
def test_each_wrong_or_nonrelease_version_fails_with_actual_evidence(tmp_path, tool, version):
    versions = {"clang": "20.1.8", "lld": "20.1.8", "ninja": "1.13.2"}
    versions[tool] = version
    process, report, applications, marker, result, _ = select(tmp_path, versions=versions)
    assert process.returncode != 0 and report["status"] == "failed"
    assert report["tools"][tool]["version"] == version
    assert report["tools"][tool]["sha256"] == hashlib.sha256(applications[tool].read_bytes()).hexdigest()
    assert not marker.exists() and not result.exists()


@pytest.mark.parametrize("tool", ["clang", "lld", "ninja"])
def test_version_command_failure_is_not_accepted_even_with_matching_text(tmp_path, tool):
    process, report, _, marker, result, _ = select(tmp_path, failed=tool)
    assert process.returncode != 0 and report["status"] == "failed"
    assert report["tools"][tool]["version_exit_code"] == 7
    assert not report["tools"][tool]["version_matches"]
    assert not marker.exists() and not result.exists()


def test_missing_path_tool_cannot_fall_back_to_pinned_download(tmp_path):
    process, report, _, marker, result, _ = select(tmp_path, missing="lld")
    assert process.returncode != 0 and report["status"] == "failed"
    assert "Missing PATH application: lld-link.exe" in report["error"]
    assert not marker.exists() and not result.exists()


def test_default_profile_still_selects_pinned_llvm23_helper(tmp_path):
    process, report, _, marker, _, _ = select(tmp_path, installed=False,
        versions={"clang": "23.1.6", "lld": "23.1.6", "ninja": "1.13.2"})
    assert process.returncode == 0, process.stderr
    assert marker.exists() and report["profile"] == "pinned-source"
    assert report["tools"]["clang"]["version"] == "23.1.6"


def test_chocolatey_shim_is_resolved_and_payload_hash_is_retained(tmp_path):
    process, report, applications, _, result, _ = select(tmp_path, shim=True)
    assert process.returncode == 0, process.stderr
    ninja = report["tools"]["ninja"]
    assert Path(ninja["path"]) == applications["ninja"]
    assert Path(ninja["discovered_path"]) == tmp_path / "choco/bin/ninja.cmd"
    assert ninja["sha256"] != ninja["discovered_sha256"]
    assert Path(json.loads(result.read_text(encoding="utf-8-sig"))["Ninja"]) == applications["ninja"]


@pytest.mark.parametrize("release_option", ["Cuda", "Package"])
def test_installed_profile_cannot_enter_gpu_or_package_build(release_option):
    process = run_ps(f"& {quoted(ROOT / 'scripts/build.ps1')} -UseInstalledTools -{release_option}")
    assert process.returncode != 0
    assert "GPU and package builds require pinned tools" in process.stderr


def test_only_hosted_workflow_opts_in_and_archive_pins_remain():
    assert "-UseInstalledTools" in (ROOT / ".github/workflows/ci.yml").read_text()
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        if path.name != "ci.yml":
            assert "UseInstalledTools" not in path.read_text()
    assert "UseInstalledTools" not in (ROOT / "scripts/ci/release.ps1").read_text()
    setup = (ROOT / "scripts/setup_tools.ps1").read_text()
    for pin in ("$clangVersion = '23.1.6'", "$ninjaVersion = '1.13.2'",
                "16af05919cf36958dfb4ddaa4fc4d9d4ff577f5daeb76bc112ea49cd8ced82b2",
                "07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65"):
        assert pin in setup


def test_setup_progress_does_not_pollute_returned_tool_object(tmp_path):
    for relative in ("clang+llvm-23.1.6-x86_64-pc-windows-msvc/bin/clang-cl.exe",
                     "clang+llvm-23.1.6-x86_64-pc-windows-msvc/bin/lld-link.exe", "ninja-1.13.2/ninja.exe"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    process = run_ps(f"""
$ErrorActionPreference = 'Stop'
$tools = @(& {quoted(ROOT / 'scripts/setup_tools.ps1')} -ToolRoot {quoted(tmp_path)})
if ($tools.Count -ne 1 -or $tools[0].ClangVersion -ne '23.1.6') {{ throw 'Unexpected helper output' }}
""")
    assert process.returncode == 0, process.stderr
