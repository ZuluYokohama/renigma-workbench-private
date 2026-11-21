"""Leak check: no sealed P2R held-out seed appears in any repo file. Prints counts only, never seeds."""
from __future__ import annotations

import json
import pathlib
import re
import sys

SEALED = pathlib.Path(r"C:\Users\DEVn-1\MathPhysicsLab\p2r_sealed\HELDOUT_SEEDS.json")
SKIP_DIRS = {".git", ".venv", ".mypy_cache", ".ruff_cache", "__pycache__", "node_modules"}
MAX_FILE_BYTES = 50_000_000
DIGITS = re.compile(rb"\d{6,}")


def scan(root: pathlib.Path) -> tuple[int, int]:
    """Return (files scanned, files containing a sealed seed)."""
    seeds = {str(s).encode() for s in json.loads(SEALED.read_text(encoding="utf-8"))["seeds"]}
    scanned = 0
    hits = 0
    for p in root.rglob("*"):
        if not p.is_file() or SKIP_DIRS.intersection(p.parts) or p.stat().st_size > MAX_FILE_BYTES:
            continue
        scanned += 1
        if seeds.intersection(DIGITS.findall(p.read_bytes())):
            hits += 1
    return scanned, hits


if __name__ == "__main__":
    n, h = scan(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2])
    print(f"leak_check: {n} files scanned, {h} files with a sealed seed")
    sys.exit(1 if h else 0)
