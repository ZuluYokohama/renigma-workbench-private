"""P1 exit-gate machine checks (P1.1, P1.2, P1.3, P1.4, P1.R). P1.B (Blake's approval) is not machine-checked.

  p1_gate.py REPO PREREG_RESULTS RULES_JSON DEVPY OUT.json

REPO: repo root. PREREG_RESULTS: preregistered_results.json from a suite re-run at the gate.
RULES_JSON: output of p0_baseline.py rules at the gate. DEVPY: dev-tools venv python.
Git is taken from env NE_GIT (default 'git'). Exit 0 if all machine checks pass, else 1.
No recursion; all loops are over finite lists.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

FAILS = ("C23_isi_controls", "C24_crossings", "C30_abrupt", "C31_scaling_stable", "C36_disagree_relation_only")
ROOT_CAUSES = ("criterion set wrong", "method weakness", "test data")
DECISIONS = ("amend", "keep the criterion; fix the method in P2", "retire")
SECTIONS = ("## What the criterion said", "## What happened", "## Root cause", "## Decision", "## Rationale", "## Evidence")
PREREG_SHA = "df31bd8438b0a0c55bef0ce96a0f75ddf8edd900c98cfeda4b7f874edf0e1c40"
BASE_TAG = "p0-baseline-r1"
LOCKS = ("../private/criteria/core/CRITERIA_LOCK.txt", "../private/criteria/kernel/KERNEL_CRITERIA_LOCK.txt",
         "criteria/P0/P0_CRITERIA_LOCK.txt")
EVID = re.compile(r"^- (\S+)  ([0-9a-f]{64})$", re.M)


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd: list[str], cwd: pathlib.Path) -> tuple[int, str]:
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)  # noqa: S603 - fixed tool commands built here, no user input
    return r.returncode, (r.stdout + r.stderr).strip()


def strings_of(path: pathlib.Path) -> str:
    """All string values of a JSON file, joined (iterative walk, no recursion)."""
    stack: list[Any] = [json.loads(path.read_text(encoding="utf-8"))]
    out: list[str] = []
    for _ in range(100000):
        if not stack:
            break
        o = stack.pop()
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
        elif isinstance(o, str):
            out.append(o)
    return "\n".join(out)


def check_evidence(repo: pathlib.Path, text: str) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errs: list[str] = []
    for rel, want in EVID.findall(text):
        p = repo / rel
        got = sha(p) if p.is_file() else "missing"
        rows.append({"path": rel, "sha256": want, "ok": got == want})
        if got != want:
            errs.append(f"{rel}: cited {want[:12]} but file is {got[:12]}")
    if not rows:
        errs.append("no evidence entries")
    return rows, errs


def check_quote(repo: pathlib.Path, text: str, rows: list[dict[str, Any]]) -> list[str]:
    """Every quoted criterion phrase must appear verbatim in a cited, locked private/criteria file."""
    sec = text.split("## What the criterion said", 1)[1].split("## What happened", 1)[0]
    quotes = [q.strip().lstrip(".").strip() for q in re.findall(r'^> "(.+)"$', sec, re.M)]
    quotes += [q.strip().lstrip(".").strip() for q in re.findall(r': "(.+?)"', sec)]
    crit = [r for r in rows if r["path"].startswith("private/criteria/") and r["ok"]]
    if not quotes or not crit:
        return ["no quote or no cited locked criteria file"]
    hay = "\n".join(strings_of(repo / r["path"]) for r in crit)
    shas = {r["sha256"] for r in crit}
    errs = [f"quote not verbatim: {q[:50]}" for q in quotes if q not in hay]
    if not any(s in sec for s in shas):
        errs.append("criterion section does not state the locked file sha256")
    return errs


def check_record(repo: pathlib.Path, fid: str) -> dict[str, Any]:
    p = repo / "plan" / "evidence" / "P1" / f"DR_{fid}.md"
    if not p.is_file():
        return {"id": fid, "ok": False, "errors": ["record missing"]}
    text = p.read_text(encoding="utf-8")
    errs = [f"missing section {s}" for s in SECTIONS if s not in text]
    causes = re.findall(r"^\(?[a-z]?\)? ?Root cause: (.+)$", text, re.M)
    decs = re.findall(r"^Decision: (.+)$", text, re.M)
    if not causes or not all(any(c.startswith(v) for v in ROOT_CAUSES) for c in causes):
        errs.append("root cause not from the vocabulary")
    if not decs or not all(any(d.startswith(v) for v in DECISIONS) for d in decs):
        errs.append("decision not from the vocabulary")
    rat = text.split("## Rationale", 1)[-1].split("## Evidence", 1)[0].strip()
    if len(rat) < 40:
        errs.append("rationale empty")
    rows, e2 = check_evidence(repo, text)
    errs += e2 + check_quote(repo, text, rows) if "## What happened" in text else e2
    return {"id": fid, "ok": not errs, "root_causes": causes, "decisions": decs, "evidence": rows, "errors": errs}


def p1_1(repo: pathlib.Path) -> dict[str, Any]:
    recs = [check_record(repo, f) for f in FAILS]
    reg = repo / "plan" / "evidence" / "P1" / "FAILURE_REGISTER.md"
    errs: list[str] = []
    if reg.is_file():
        rt = reg.read_text(encoding="utf-8")
        errs += [f"register lacks {f}" for f in FAILS if f"| {f} |" not in rt]
        errs += check_evidence(repo, rt)[1]
    else:
        errs.append("FAILURE_REGISTER.md missing")
    return {"pass": all(r["ok"] for r in recs) and not errs, "records": recs, "register_errors": errs}


def p1_2(repo: pathlib.Path) -> dict[str, Any]:
    py = sys.executable
    res: list[dict[str, Any]] = []
    for lk in LOCKS:
        code, out = run([py, "tools/lock_criteria.py", "verify", lk], repo / "plan")
        res.append({"lock": lk, "exit": code, "last": out.splitlines()[-1] if out else ""})
    return {"pass": all(r["exit"] == 0 and "0 mismatches" in r["last"] for r in res), "verifies": res}


def p1_3(repo: pathlib.Path, prereg: pathlib.Path, git: str) -> dict[str, Any]:
    code, diff = run([git, "diff", "--stat", BASE_TAG, "--", "src", "tests"], repo)
    got = sha(prereg) if prereg.is_file() else "missing"
    diag = (repo / "plan" / "tools" / "p1_diag.py").read_text(encoding="utf-8")
    test = (repo / "tests" / "core" / "run_preregistered.py").read_text(encoding="utf-8")
    seeds = sorted(set(re.findall(r"seed\s*=\s*(\d+)", diag)))
    new = [s for s in seeds if f"seed={s}" not in test.replace(" ", "")]
    rng = [w for w in ("default_rng", "np.random", "random.seed", "RandomState") if w in diag]
    ok = code == 0 and diff == "" and got == PREREG_SHA and not new and not rng
    return {"pass": ok, "git_diff_exit": code, "git_diff_stat": diff, "prereg_sha256": got,
            "prereg_expected": PREREG_SHA, "diag_seeds": seeds, "new_seeds": new, "rng_calls_in_diag": rng}


def p1_4(repo: pathlib.Path, p12_pass: bool) -> dict[str, Any]:
    amd = sorted((repo / "plan" / "criteria" / "P1" / "amendments").glob("*.json"))
    rows = []
    for p in amd:
        d = json.loads(p.read_text(encoding="utf-8"))
        ok = (p.name.endswith("_v2.json") and d.get("status") == "draft, inactive" and d.get("post_hoc") is True
              and d.get("active") is False)
        rows.append({"file": p.name, "ok": ok, "sha256": sha(p)})
    refs = []
    for top in ("src", "tests"):
        for f in sorted((repo / top).rglob("*")):
            if f.is_file() and f.suffix in (".py", ".json", ".txt", ".md", ".toml", ".cfg") and \
                    "amendments" in f.read_text(encoding="utf-8", errors="ignore"):
                refs.append(str(f.relative_to(repo)))
    ok = bool(rows) and all(r["ok"] for r in rows) and p12_pass and not refs
    return {"pass": ok, "amendments": rows, "private_criteria_unchanged": p12_pass, "src_tests_refs": refs}


def p1_r(repo: pathlib.Path, rules: pathlib.Path, devpy: str) -> dict[str, Any]:
    files = ["plan/tools/p1_diag.py", "plan/tools/p1_gate.py"]
    rc, rout = run([devpy, "-m", "ruff", "check", "--config", "plan/tools/ruff.toml", *files], repo)
    mc, mout = run([devpy, "-m", "mypy", "--strict", "--warn-unreachable", *files], repo)
    base = json.loads((repo / "plan" / "evidence" / "P0" / "RULES_BASELINE.json").read_text(encoding="utf-8"))
    now = json.loads(rules.read_text(encoding="utf-8"))
    keys = ("over60", "params_gt6", "while_true")
    b, n = base["p10_scan"], now["p10_scan"]
    p10 = {k: [b[k], n[k]] for k in keys} | {"recursive": [len(b["recursive"]), len(n["recursive"])]}
    ok = rc == 0 and mc == 0 and all(v[1] <= v[0] for v in p10.values())
    return {"pass": ok, "ruff_exit": rc, "ruff": rout.splitlines()[-1:], "mypy_exit": mc,
            "mypy": mout.splitlines()[-1:], "p10_baseline_vs_now": p10}


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        print(__doc__)
        return 2
    repo = pathlib.Path(argv[1]).resolve()
    git = __import__("os").environ.get("NE_GIT", "git")
    r12 = p1_2(repo)
    res = {"P1.1": p1_1(repo), "P1.2": r12, "P1.3": p1_3(repo, pathlib.Path(argv[2]), git),
           "P1.4": p1_4(repo, bool(r12["pass"])), "P1.R": p1_r(repo, pathlib.Path(argv[3]), argv[4]),
           "P1.B": {"pass": None, "note": "needs Blake's own words on each decision; not a machine check"}}
    ok = all(res[k]["pass"] for k in ("P1.1", "P1.2", "P1.3", "P1.4", "P1.R"))
    out = {"label": "P1 gate machine checks; SYNTHETIC test data only", "machine_checks_pass": ok,
           "phase_state_if_pass": "gated (waiting for P1.B)", "checks": res}
    pathlib.Path(argv[5]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k]["pass"] for k in res}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
