"""P0 baseline freeze helpers (CPU only). No recursion, bounded loops.

  p0_baseline.py suites   REPO OUTDIR          run the four test suites, write OUTDIR/p0_summary.json
  p0_baseline.py rules    REPO DEVPY OUT.json  ruff (plan/tools/ruff.toml) + mypy --strict --warn-unreachable + p10_scan
  p0_baseline.py manifest REPO OUT              sha256 of the committed bytes of every tracked file at HEAD (outputs/ excluded)
  p0_baseline.py checkman DIR MANIFEST          hash the files in DIR against MANIFEST; prints mismatches
  p0_baseline.py compare  OUTDIR_A OUTDIR_B     compare two suite runs: summaries and raw bytes
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

SUITES = (("kernel", "tests/kernel/run_kernel_criteria.py"),
          ("core", "tests/core/run_preregistered.py"),
          ("ingest", "tests/ingest/run_ingest_tests.py"),
          ("viewer_smoke", "tests/viewer/run_viewer_smoke.py"))
RESULT_FILES = ("kernel_results.json", "preregistered_results.json")
LINE = re.compile(r"^(PASS|FAIL) (.+?)(?:  .*)?$")
MAX_FILES = 20_000
TIMEOUT_S = 3600
GIT = os.environ.get("GIT", "git")


def clean_env(outdir: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", PYTHONHASHSEED="0",
               NETWORK_ENGINE_TEST_OUT=outdir)
    return env


def run_suites(repo: str, outdir: str) -> dict[str, object]:
    os.makedirs(outdir, exist_ok=True)
    summ: dict[str, object] = {}
    for name, script in SUITES:
        p = subprocess.run([sys.executable, os.path.join(repo, script)], cwd=repo, env=clean_env(outdir),
                           capture_output=True, timeout=TIMEOUT_S, check=False)
        pathlib.Path(outdir, f"{name}.stdout.log").write_bytes(p.stdout)
        pathlib.Path(outdir, f"{name}.stderr.log").write_bytes(p.stderr)
        lines = p.stdout.decode("utf-8", "replace").splitlines()
        checks = [(m.group(1), m.group(2)) for m in (LINE.match(x) for x in lines) if m]
        summ[name] = {"returncode": p.returncode, "n_pass": sum(1 for s, _ in checks if s == "PASS"),
                      "n_fail": sum(1 for s, _ in checks if s == "FAIL"), "checks": checks}
    k = json.loads(pathlib.Path(outdir, "kernel_results.json").read_text(encoding="utf-8"))
    c = json.loads(pathlib.Path(outdir, "preregistered_results.json").read_text(encoding="utf-8"))
    summ["kernel"] = {"returncode": summ["kernel"]["returncode"], "lock_verified": k["lock_verified"],  # type: ignore[index]
                      "n_pass": k["n_pass"], "n_fail": k["n_fail"],
                      "pass_by_id": {i: r["pass"] for i, r in sorted(k["results"].items())}}
    summ["core"] = {"returncode": summ["core"]["returncode"], **c["summary"],  # type: ignore[index]
                    "pass_by_id": {i: r.get("pass") for i, r in sorted(c["results"].items())}}
    pathlib.Path(outdir, "p0_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True), encoding="utf-8")
    return summ


def _count(cmd: list[str], repo: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=repo, env=clean_env(os.path.join(repo, "outputs")), capture_output=True,
                          text=True, timeout=TIMEOUT_S, check=False)


def run_rules(repo: str, devpy: str, out: str) -> dict[str, object]:
    pkg = os.path.join("src", "network_engine")
    rf = _count([devpy, "-m", "ruff", "check", "--config", os.path.join("plan", "tools", "ruff.toml"), "--no-cache",
                 "--exit-zero", "--output-format", "json", pkg], repo)
    ruff = collections.Counter(str(x["code"]) for x in json.loads(rf.stdout or "[]"))
    mp = _count([devpy, "-m", "mypy", "--strict", "--warn-unreachable", "--no-error-summary", "--hide-error-context",
                 "--cache-dir", os.path.join("outputs", ".mypy_cache"), pkg], repo)
    errs = [x for x in mp.stdout.splitlines() if ": error:" in x]
    codes = collections.Counter((re.search(r"\[([a-z0-9-]+)\]\s*$", x) or [None, "none"])[1] for x in errs)
    pscan = _count([sys.executable, os.path.join("plan", "tools", "p10_scan.py"), pkg], repo)
    p10 = json.loads(pscan.stdout)
    ver = _count([devpy, "-m", "ruff", "--version"], repo).stdout.strip() + "; " + \
        _count([devpy, "-m", "mypy", "--version"], repo).stdout.strip()
    res: dict[str, object] = {
        "target": pkg.replace(os.sep, "/"), "tools": ver, "ruff_config": "plan/tools/ruff.toml",
        "ruff_total": sum(ruff.values()), "ruff_by_code": dict(sorted(ruff.items())),
        "mypy_flags": "--strict --warn-unreachable", "mypy_errors": len(errs),
        "mypy_files_with_errors": len({x.split(":", 1)[0] for x in errs}),
        "mypy_by_code": dict(sorted(codes.items())), "p10_scan": p10,
    }
    pathlib.Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return res


def manifest(repo: str, out: str) -> int:
    ls = subprocess.run([GIT, "-C", repo, "ls-tree", "-r", "-z", "HEAD"], capture_output=True, check=True).stdout
    rows = [r.decode("utf-8") for r in ls.split(b"\0") if r][:MAX_FILES]
    lines = ["# MANIFEST.sha256: sha256 of the committed bytes of every tracked file (outputs/ excluded).",
             "# commit " + subprocess.run([GIT, "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                          check=True).stdout.strip()]
    for r in rows:
        meta, path = r.split("\t", 1)
        if path.startswith("outputs/"):
            continue
        blob = subprocess.run([GIT, "-C", repo, "cat-file", "blob", meta.split()[2]], capture_output=True,
                              check=True).stdout
        lines.append(f"{hashlib.sha256(blob).hexdigest()}  {path}")
    pathlib.Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(lines) - 2


def checkman(d: str, man: str) -> list[str]:
    bad = []
    for ln in pathlib.Path(man).read_text(encoding="utf-8").splitlines()[:MAX_FILES]:
        if ln.startswith("#") or not ln.strip():
            continue
        h, path = ln.split("  ", 1)
        f = pathlib.Path(d, path)
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            bad.append(path)
    return bad


def compare(a: str, b: str) -> dict[str, object]:
    sa = json.loads(pathlib.Path(a, "p0_summary.json").read_text(encoding="utf-8"))
    sb = json.loads(pathlib.Path(b, "p0_summary.json").read_text(encoding="utf-8"))
    raw = {}
    for f in RESULT_FILES + tuple(f"{n}.stdout.log" for n, _ in SUITES):
        raw[f] = pathlib.Path(a, f).read_bytes() == pathlib.Path(b, f).read_bytes()
    return {"summaries_identical": sa == sb, "per_suite": {k: sa[k] == sb[k] for k in sa}, "raw_bytes_identical": raw}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "suites" and len(sys.argv) == 4:
        print(json.dumps(run_suites(sys.argv[2], sys.argv[3]), sort_keys=True)[:4000])
    elif cmd == "rules" and len(sys.argv) == 5:
        print(json.dumps(run_rules(sys.argv[2], sys.argv[3], sys.argv[4]), indent=1, sort_keys=True))
    elif cmd == "manifest" and len(sys.argv) == 4:
        print(f"{manifest(sys.argv[2], sys.argv[3])} files")
    elif cmd == "checkman" and len(sys.argv) == 4:
        m = checkman(sys.argv[2], sys.argv[3])
        print(f"{len(m)} mismatches", m[:50])
    elif cmd == "compare" and len(sys.argv) == 4:
        print(json.dumps(compare(sys.argv[2], sys.argv[3]), indent=1))
    else:
        print(__doc__)
        sys.exit(2)
