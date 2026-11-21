"""Append-only, hash-chained step log (steps_log.jsonl). No recursion, bounded loops."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG = ROOT / "steps_log.jsonl"
CT = dt.timezone(dt.timedelta(hours=-6), "CT")
MAX_LINES = 10_000
STATES = ("drafted", "checked", "gated", "locked", "reopened")
# Phase work (P0..P8, R1, L1, L2) is logged with sequence "PHASE" and the phases.json state words.
SEQUENCES = ("SPEC", "PLAN", "PHASE")
PHASE_STATES = ("planned", "drafted", "locked", "in_progress", "gated", "passed", "failed",
                "rca", "amended", "rescoped", "rerun", "on_hold", "stopped")
GENESIS = "0" * 64


class LogError(Exception):
    """Raised when the log or an entry breaks a rule."""


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def section_text(path: str) -> bytes:
    """`FILE.md#S3` -> text of the heading starting '## S3.' up to the next '## ' heading."""
    fname, _, sec = path.partition("#")
    if not sec:
        return (ROOT / fname).read_bytes()
    text = (ROOT / fname).read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(sec)}(?=[.\s]).*?(?=^## |\Z)", text, flags=re.M | re.S)
    if m is None:
        raise LogError(f"section {sec} not found in {fname}")
    return m.group(0).encode("utf-8")


def ref(path: str) -> dict[str, str]:
    return {"path": path, "sha256": sha_bytes(section_text(path))}


def _canon(entry: dict[str, object]) -> bytes:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def read_all() -> list[dict[str, object]]:
    if not LOG.exists():
        return []
    lines = LOG.read_text(encoding="utf-8").splitlines()
    if len(lines) > MAX_LINES:
        raise LogError("log exceeds MAX_LINES")
    return [json.loads(x) for x in lines if x.strip()]


def verify() -> int:
    prev = GENESIS
    rows = read_all()
    for i, e in enumerate(rows):
        if e.get("prev_hash") != prev:
            raise LogError(f"line {i + 1}: prev_hash breaks the chain")
        want = sha_bytes(prev.encode() + _canon(e))
        if e.get("entry_hash") != want:
            raise LogError(f"line {i + 1}: entry_hash mismatch")
        prev = str(e["entry_hash"])
    return len(rows)


@dataclass(frozen=True)
class Step:
    step_id: str
    sequence: str  # SPEC, PLAN or PHASE
    title: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    gate: str
    status: str
    note: str = ""


def append(step: Step) -> dict[str, object]:
    if step.sequence not in SEQUENCES:
        raise LogError("bad sequence")
    allowed = PHASE_STATES if step.sequence == "PHASE" else STATES
    if step.status not in allowed:
        raise LogError("bad status for sequence")
    rows = read_all()
    prev = str(rows[-1]["entry_hash"]) if rows else GENESIS
    entry: dict[str, object] = {
        "step_id": step.step_id, "sequence": step.sequence, "title": step.title,
        "ts_ct": dt.datetime.now(CT).isoformat(timespec="seconds"),
        "inputs": [ref(p) for p in step.inputs], "outputs": [ref(p) for p in step.outputs],
        "gate": step.gate, "status": step.status, "note": step.note, "prev_hash": prev,
    }
    entry["entry_hash"] = sha_bytes(prev.encode() + _canon(entry))
    with LOG.open("a", encoding="utf-8", newline="\n") as f:  # LF on Windows too
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _cli_append(spec_path: str) -> None:
    """`steplog.py append step.json`: JSON with the Step fields; inputs/outputs are lists of paths."""
    d = json.loads(pathlib.Path(spec_path).read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise LogError("step file must hold a JSON object")
    step = Step(str(d["step_id"]), str(d["sequence"]), str(d["title"]),
                tuple(str(x) for x in d["inputs"]), tuple(str(x) for x in d["outputs"]),
                str(d["gate"]), str(d["status"]), str(d.get("note", "")))
    verify()
    e = append(step)
    print(f"appended {e['step_id']} {e['status']} {e['ts_ct']} {e['entry_hash']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        print(f"ok: {verify()} entries, chain intact")
    elif len(sys.argv) == 3 and sys.argv[1] == "append":
        _cli_append(sys.argv[2])
    else:
        print("usage: steplog.py verify | steplog.py append STEP.json")
        sys.exit(2)
