"""Lock a phase criteria file: write <NAME>_LOCK.txt beside it (sha256 + CT time). Never rewrites a lock.

  lock_criteria.py criteria/P0/P0_CRITERIA.json "APPROVER"   -> prints sha256 and locked_at_ct
  lock_criteria.py verify criteria/P0/P0_CRITERIA_LOCK.txt     -> 0 mismatches or a list
Line format matches private/criteria/*/..._LOCK.txt: '<sha256>  <file>  locked <ts_ct> by <approver>'.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CT = dt.timezone(dt.timedelta(hours=-6), "CT")


def lock(rel: str, approver: str) -> tuple[str, str]:
    f = ROOT / rel
    out = f.with_name(f.stem + "_LOCK.txt")
    if out.exists():
        raise SystemExit(f"{out.name} exists; a lock is never rewritten (use an addendum)")
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    ts = dt.datetime.now(CT).isoformat(timespec="seconds")
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {f.name} lock. Never edited; changes go in an addendum with its own lock line.\n")
        fh.write(f"{h}  {f.name}  locked {ts} by {approver}\n")
    return h, ts


def verify(rel: str) -> list[str]:
    lf = ROOT / rel
    bad = []
    for ln in lf.read_text(encoding="utf-8").splitlines()[:1000]:
        parts = ln.split()
        if len(parts) >= 3 and parts[2] == "locked":
            got = hashlib.sha256((lf.parent / parts[1]).read_bytes()).hexdigest()
            if got != parts[0]:
                bad.append(f"{parts[1]}: lock {parts[0]} now {got}")
    return bad


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "verify":
        m = verify(sys.argv[2])
        print("\n".join(m) if m else "ok: 0 mismatches")
        sys.exit(1 if m else 0)
    elif len(sys.argv) == 3:
        print(*lock(sys.argv[1], sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
