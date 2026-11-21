"""Update live-state fields in phases.json only. Refuses any edit that changes the PLAN_LOCK structure hash.

  phase_state.py patch PATCH.json
PATCH = {"current_state": {...}?, "phases": {"P0": {"state": "...", "evidence": [...]?, "criteria": {"status": ..,
         "sha256_lock": .., "locked_at_ct": ..}?}}}
No recursion, bounded loops.
"""
from __future__ import annotations

import json
import pathlib
import sys

import plan_lock

ROOT = plan_lock.ROOT
PJ = ROOT / "phases.json"


def patch(spec_path: str) -> str:
    before = plan_lock.phases_structure_sha()
    p = json.loads(pathlib.Path(spec_path).read_text(encoding="utf-8"))
    d = json.loads(PJ.read_text(encoding="utf-8"))
    if "current_state" in p:
        d["current_state"] = p["current_state"]
    by_id = {ph["id"]: ph for ph in d["phases"]}
    for pid, ch in p.get("phases", {}).items():
        ph = by_id[pid]
        for k in plan_lock.LIVE_PHASE:
            if k in ch:
                ph[k] = ch[k]
        for k, v in ch.get("criteria", {}).items():
            if k not in plan_lock.LIVE_CRITERIA:
                raise plan_lock.LockError(f"criteria.{k} is not a live field")
            ph["criteria"][k] = v
    old = PJ.read_bytes()
    PJ.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    if plan_lock.phases_structure_sha() != before:
        PJ.write_bytes(old)
        raise plan_lock.LockError("patch changed locked structure; phases.json restored")
    return before


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "patch":
        print("ok: structure hash unchanged", patch(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
