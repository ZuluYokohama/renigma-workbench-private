"""PL7 consistency check: phases.json vs PLAN.md vs PHASES.md vs the SVG layout."""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX = 64
PICTURE_NEEDS = ("P2", "P3", "P4", "P5", "P6", "P7", "P8", "R1", "L1", "L2")


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def check_ids(phases: list[dict[str, object]]) -> list[str]:
    ids = [str(p["id"]) for p in phases[:MAX]]
    errs = [] if len(ids) == 14 and len(set(ids)) == 14 else ["expected 14 unique phases"]
    if sorted(int(str(p["chapter"])) for p in phases[:MAX]) != list(range(1, 15)):
        errs.append("chapters must be 1..14, one per phase")
    for p in phases[:MAX]:
        deps: list[str] = p.get("depends_on", [])  # type: ignore[assignment]
        errs += [f"{p['id']} depends on unknown {d}" for d in deps[:MAX] if d not in ids]
        if p["id"] not in ("H1", "H2") and not p.get("rules_gate"):
            errs.append(f"{p['id']} lacks rules_gate")
    return errs


def check_docs(phases: list[dict[str, object]], plan: str, phases_md: str) -> list[str]:
    book = re.findall(r"^\*\*Chapter (\d+) · ([A-Z]\d)", plan, flags=re.M)
    want = sorted((int(str(p["chapter"])), str(p["id"])) for p in phases[:MAX])
    errs = [] if sorted((int(c), i) for c, i in book) == want else ["PLAN.md chapters do not match phases.json"]
    errs += [f"{p['id']} missing from PHASES.md" for p in phases[:MAX] if f"{p['id']} " not in phases_md]
    if re.search(r"^\| P\d+ \| ", plan, flags=re.M):
        errs.append("a plan step is named with a phase-style P id")
    return errs


def check_picture(layout: dict[str, list[dict[str, str]]]) -> list[str]:
    tagged = " ".join(n["phases"] for n in layout["nodes"][:MAX])
    return [f"system picture lacks a node for {k}" for k in PICTURE_NEEDS if k not in tagged]


def main() -> int:
    phases = json.loads(_read("phases.json"))["phases"]
    errs = check_ids(phases) + check_docs(phases, _read("PLAN.md"), _read("PHASES.md"))
    errs += check_picture(json.loads(_read("system_network.json")))
    for e in errs[:MAX]:
        sys.stdout.write(f"FAIL: {e}\n")
    sys.stdout.write("PASS\n" if not errs else f"{len(errs)} problem(s)\n")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
