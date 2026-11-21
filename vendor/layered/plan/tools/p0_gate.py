"""Evaluate the locked P0 criteria and write the P0 evidence files. No recursion, bounded loops.

  p0_gate.py RUN_A RUN_B CLONE STATUS_AFTER_BASELINE_FILE BASELINE_COMMIT
Writes plan/evidence/P0/{runA/,runB/,P0_RESULTS.json,BASELINE_LOCK.txt}.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import shutil
import sys

import lock_criteria
import p0_baseline

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = ROOT.parent
EV = ROOT / "evidence" / "P0"
CT = dt.timezone(dt.timedelta(hours=-6), "CT")
VOLATILE = (("kernel_results.json", ("results", "K6_cli_roundtrip", "detail", "dir")),)
EXPECTED = {"kernel": (15, 0), "core": (38, 5), "ingest": (57, 0), "viewer_smoke": (10, 0)}
CORE_FAILS = ["C23_isi_controls", "C24_crossings", "C30_abrupt", "C31_scaling_stable", "C36_disagree_relation_only"]
MAX_FILES = 5000


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip_volatile(d: pathlib.Path, name: str) -> object:
    obj = json.loads((d / name).read_text(encoding="utf-8"))
    for fname, path in VOLATILE:
        if fname == name:
            node = obj
            for k in path[:-1]:
                node = node[k]
            node.pop(path[-1], None)
    return obj


def counts(s: dict, suite: str) -> tuple[int, int]:
    v = s[suite]
    if suite == "core":
        return v["passed"], v["failed"]
    return v["n_pass"], v["n_fail"]


def evaluate(a: pathlib.Path, b: pathlib.Path, clone: pathlib.Path, status_file: pathlib.Path, base: str) -> dict:
    sa = json.loads((a / "p0_summary.json").read_text(encoding="utf-8"))
    sb = json.loads((b / "p0_summary.json").read_text(encoding="utf-8"))
    cmp = p0_baseline.compare(str(a), str(b))
    after_strip = {n: strip_volatile(a, n) == strip_volatile(b, n) for n in p0_baseline.RESULT_FILES}
    exp_ok = {k: counts(sa, k) == v for k, v in EXPECTED.items()}
    exp_ok["core_failed_list"] = sa["core"]["failed_list"] == CORE_FAILS
    p01 = bool(cmp["summaries_identical"]) and all(exp_ok.values())
    locks = [sa["core"]["lock_hashes_match"], sb["core"]["lock_hashes_match"],
             *sa["kernel"]["lock_verified"].values(), *sb["kernel"]["lock_verified"].values()]
    p02 = all(x is True for x in locks)
    porcelain = status_file.read_text(encoding="utf-8").strip()
    p03 = porcelain == ""
    rb = EV / "RULES_BASELINE.json"
    rr = b / "RULES_rerun.json"
    p0r = rb.is_file() and json.loads(rb.read_text(encoding="utf-8")) == json.loads(rr.read_text(encoding="utf-8"))
    mism = p0_baseline.checkman(str(clone), str(EV / "MANIFEST.sha256"))
    p0m = not mism
    crit_bad = lock_criteria.verify("criteria/P0/P0_CRITERIA_LOCK.txt")
    checks = {
        "P0.1": {"pass": p01, "summaries_identical_A_B": cmp["summaries_identical"], "per_suite": cmp["per_suite"],
                 "matches_expected": exp_ok, "raw_bytes_identical": cmp["raw_bytes_identical"],
                 "identical_after_removing_volatile": after_strip,
                 "volatile_fields": ["kernel_results.json: results.K6_cli_roundtrip.detail.dir (random temp-folder name)"],
                 "counts_A": {k: counts(sa, k) for k in EXPECTED}},
        "P0.2": {"pass": p02, "core_lock_hashes_match": [sa["core"]["lock_hashes_match"], sb["core"]["lock_hashes_match"]],
                 "kernel_lock_verified": [sa["kernel"]["lock_verified"], sb["kernel"]["lock_verified"]]},
        "P0.3": {"pass": p03, "baseline_commit": base, "git_status_porcelain_after_baseline": porcelain,
                 "note": "Re-checked after the final P0 commit; that result is in HANDOFF.md and the final report."},
        "P0.R": {"pass": p0r, "rules_baseline_sha256": sha(rb) if rb.is_file() else None,
                 "rerun_identical": p0r, "rerun_in": "clean clone"},
        "P0.M": {"pass": p0m, "manifest_sha256": sha(EV / "MANIFEST.sha256"), "mismatches": mism,
                 "checked_against": "clean clone, core.autocrlf=false, core.longpaths=true"},
        "P0.B": {"pass": None, "status": "pending: Blake confirms the baseline"},
    }
    machine = all(checks[k]["pass"] for k in ("P0.1", "P0.2", "P0.3", "P0.R", "P0.M"))
    return {"phase": "P0", "evaluated_ct": dt.datetime.now(CT).isoformat(timespec="seconds"),
            "criteria_file": "plan/criteria/P0/P0_CRITERIA.json",
            "criteria_sha256": sha(ROOT / "criteria" / "P0" / "P0_CRITERIA.json"),
            "lock_hashes_match": not crit_bad, "baseline_commit": base, "checks": checks,
            "machine_checks_pass": machine,
            "state": ("gated" if machine and not crit_bad else "failed"),
            "state_note": ("All machine checks pass; P0 waits in 'gated' for Blake to confirm the baseline (P0.B)."
                           if machine and not crit_bad else "At least one locked check failed; see checks.")}


def copy_runs(a: pathlib.Path, b: pathlib.Path) -> None:
    for src, dst in ((a, EV / "runA"), (b, EV / "runB")):
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.iterdir())[:100]:
            if f.is_file() and f.suffix in (".json", ".log"):
                shutil.copyfile(f, dst / f.name)


def baseline_lock(base: str) -> pathlib.Path:
    groups = {
        "module (working-tree bytes that ran in run A)": sorted((REPO / "src").rglob("*.py")),
        "criteria": sorted((REPO / "private" / "criteria").rglob("*.json")) + [ROOT / "criteria/P0/P0_CRITERIA.json"],
        "lock": sorted((REPO / "private" / "criteria").rglob("*LOCK*.txt"))
        + [ROOT / "SPEC_LOCK.txt", ROOT / "PLAN_LOCK.txt", ROOT / "criteria/P0/P0_CRITERIA_LOCK.txt"],
        "results": sorted(p for p in EV.rglob("*") if p.is_file() and p.name != "BASELINE_LOCK.txt"),
    }
    lines = ["# BASELINE_LOCK.txt: P0 baseline freeze. Never edited; a later baseline gets its own file.",
             f"# written_ct {dt.datetime.now(CT).isoformat(timespec='seconds')}  baseline_commit {base}",
             "# private/ is untracked by design: its hashes are recorded here, its contents are not."]
    n = 0
    for kind, files in groups.items():
        lines.append(f"## {kind}")
        for f in files[:MAX_FILES]:
            lines.append(f"{sha(f)}  {f.relative_to(REPO).as_posix()}")
            n += 1
    out = EV / "BASELINE_LOCK.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"BASELINE_LOCK: {n} files")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(__doc__)
        sys.exit(2)
    A, B, C, S = (pathlib.Path(x) for x in sys.argv[1:5])
    copy_runs(A, B)
    res = evaluate(A, B, C, S, sys.argv[5])
    (EV / "P0_RESULTS.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    baseline_lock(sys.argv[5])
    print(json.dumps({k: v["pass"] for k, v in res["checks"].items()}), res["state"], "lock_hashes_match", res["lock_hashes_match"])
