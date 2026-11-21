"""Write and verify SPEC_LOCK.txt / PLAN_LOCK.txt. No recursion, bounded loops.

phases.json is both a locked plan file and the live state register. So its lock
records two hashes: the full file as approved, and a "structure" hash of the same
JSON with the live-state fields removed (LIVE_* below). Later state updates keep
the structure hash; any change to goals, criteria rules, gates, deps or order breaks it.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CT = dt.timezone(dt.timedelta(hours=-6), "CT")
LIVE_TOP = ("current_state",)
LIVE_PHASE = ("state", "evidence")
LIVE_CRITERIA = ("status", "sha256_lock", "locked_at_ct")
LIVE_CHECK = ("proposed", "result")
MAX_PHASES = 100
MAX_CHECKS = 100
SPEC_FILES = ("SPEC.md",)
PLAN_FILES = ("PLAN.md", "PHASES.md", "phases.json", "system_network.json", "system_network.svg")
MAX_ADDENDA = 50


class LockError(Exception):
    """Raised when a lock is missing, already written, or does not match."""


def sha_file(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def phases_structure_sha(rel: str = "phases.json") -> str:
    d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("phases"), list):
        raise LockError("phases.json has no phases list")
    if len(d["phases"]) > MAX_PHASES:
        raise LockError("too many phases")
    for k in LIVE_TOP:
        d.pop(k, None)
    for ph in d["phases"]:
        for k in LIVE_PHASE:
            ph.pop(k, None)
        crit = ph.get("criteria")
        if isinstance(crit, dict):
            for k in LIVE_CRITERIA:
                crit.pop(k, None)
            checks = crit.get("checks", [])
            if len(checks) > MAX_CHECKS:
                raise LockError("too many checks")
            for c in checks:
                for k in LIVE_CHECK:
                    c.pop(k, None)
    canon = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _write(name: str, title: str, files: tuple[str, ...], approver: str, extra: tuple[str, ...] = ()) -> str:
    out = ROOT / name
    if out.exists():
        raise LockError(f"{name} already exists; a lock is never rewritten (use an addendum)")
    lines = [f"# {title}. Never edited; any change goes in a new addendum lock.",
             f"locked_at_ct: {dt.datetime.now(CT).isoformat(timespec='seconds')}",
             f"approver: {approver}"] + list(extra)
    lines += [f"sha256 {sha_file(f)}  {f}" for f in files]
    if "phases.json" in files:
        lines.append(f"sha256-structure {phases_structure_sha()}  phases.json"
                     f"  (live fields removed: {','.join(LIVE_TOP + LIVE_PHASE + LIVE_CRITERIA + LIVE_CHECK)})")
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return hashlib.sha256(out.read_bytes()).hexdigest()


def verify(name: str, allow_live: bool = True) -> list[str]:
    """Return mismatch messages. phases.json full-hash changes are allowed when its structure hash holds."""
    bad: list[str] = []
    rows = (ROOT / name).read_text(encoding="utf-8").splitlines()
    full = {}
    for row in rows[:1000]:
        parts = row.split()
        if len(parts) >= 3 and parts[0] in ("sha256", "sha256-structure"):
            full[(parts[0], parts[2])] = parts[1]
    for (kind, f), want in full.items():
        got = phases_structure_sha(f) if kind == "sha256-structure" else sha_file(f)
        if got != want and not (allow_live and kind == "sha256" and f == "phases.json"
                                and ("sha256-structure", f) in full):
            bad.append(f"{kind} {f}: lock {want} now {got}")
    return bad


def plan_locks() -> list[str]:
    """PLAN_LOCK.txt followed by its addenda in order (PLAN_LOCK_ADDENDUM_1.txt, _2, ...)."""
    names = ["PLAN_LOCK.txt"]
    for n in range(1, MAX_ADDENDA + 1):
        if not (ROOT / f"PLAN_LOCK_ADDENDUM_{n}.txt").exists():
            break
        names.append(f"PLAN_LOCK_ADDENDUM_{n}.txt")
    return names


def write_addendum(approver: str, reason: str) -> tuple[str, str]:
    """New addendum lock over PLAN_FILES; records the sha256 of the lock it supersedes."""
    prev = plan_locks()[-1]
    name = f"PLAN_LOCK_ADDENDUM_{len(plan_locks())}.txt"
    extra = (f"reason: {reason}", f"supersedes: {prev} {sha_file(prev)}")
    return name, _write(name, "PLAN lock addendum", PLAN_FILES, approver, extra)


def verify_chain() -> list[str]:
    """Each addendum must name the exact bytes of the lock before it; only the latest is checked against files."""
    bad: list[str] = []
    names = plan_locks()
    for i in range(1, len(names)):
        rows = (ROOT / names[i]).read_text(encoding="utf-8").splitlines()
        sup = [r.split() for r in rows[:1000] if r.startswith("supersedes: ")]
        if len(sup) != 1 or sup[0][1] != names[i - 1] or sup[0][2] != sha_file(names[i - 1]):
            bad.append(f"{names[i]}: supersedes line does not match {names[i - 1]}")
    return bad + verify(names[-1])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "lock":
        who = sys.argv[2]
        print("SPEC_LOCK.txt", _write("SPEC_LOCK.txt", "SPEC lock (step S8)", SPEC_FILES, who))
        print("PLAN_LOCK.txt", _write("PLAN_LOCK.txt", "PLAN lock (step PL8)", PLAN_FILES, who))
    elif len(sys.argv) == 2 and sys.argv[1] == "verify":
        msgs = verify("SPEC_LOCK.txt") + verify_chain()
        print("\n".join(msgs) if msgs else f"ok: SPEC_LOCK and {plan_locks()[-1]} match (chain {len(plan_locks())}), 0 mismatches")
        sys.exit(1 if msgs else 0)
    elif len(sys.argv) == 4 and sys.argv[1] == "addendum":
        print(*write_addendum(sys.argv[2], sys.argv[3]))
    else:
        print('usage: plan_lock.py lock "APPROVER" | addendum "APPROVER" "REASON" | verify')
        sys.exit(2)
