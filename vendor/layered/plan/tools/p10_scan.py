"""Count Power-of-Ten style findings in a Python tree (SPEC S4). Read-only; no recursion."""
from __future__ import annotations

import ast
import json
import pathlib
import sys

MAX_FILES = 5_000
MAX_LINES_PER_FUNC = 60
MAX_PARAMS = 6


def _func_stats(fn: ast.FunctionDef | ast.AsyncFunctionDef, rel: str, st: dict[str, object]) -> None:
    end = fn.end_lineno if fn.end_lineno is not None else fn.lineno
    if end - fn.lineno + 1 > MAX_LINES_PER_FUNC:
        st["over60"] = int(str(st["over60"])) + 1
    a = fn.args
    if len(a.args) + len(a.kwonlyargs) + len(a.posonlyargs) > MAX_PARAMS:
        st["params_gt6"] = int(str(st["params_gt6"])) + 1
    has_check = False
    rec: list[str] = st["recursive"]  # type: ignore[assignment]
    for m in ast.walk(fn):
        if isinstance(m, ast.Assert):
            st["asserts"] = int(str(st["asserts"])) + 1
            has_check = True
        elif isinstance(m, ast.Raise):
            st["raises"] = int(str(st["raises"])) + 1
            has_check = True
        elif isinstance(m, ast.Call) and isinstance(m.func, ast.Name) and m.func.id == fn.name:
            rec.append(f"{rel}:{fn.name}")
    if has_check:
        st["funcs_with_check"] = int(str(st["funcs_with_check"])) + 1


def _node_stats(n: ast.AST, rel: str, st: dict[str, object]) -> None:
    ev: list[str] = st["eval_exec"]  # type: ignore[assignment]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec"):
        ev.append(f"{rel}:{n.lineno}")
    elif isinstance(n, ast.While) and isinstance(n.test, ast.Constant) and n.test.value is True:
        st["while_true"] = int(str(st["while_true"])) + 1
    elif isinstance(n, ast.Global):
        st["globals_stmt"] = int(str(st["globals_stmt"])) + 1
    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
        st["funcs"] = int(str(st["funcs"])) + 1
        _func_stats(n, rel, st)


def scan(root: pathlib.Path) -> dict[str, object]:
    st: dict[str, object] = {"files": 0, "funcs": 0, "over60": 0, "recursive": [], "asserts": 0,
                             "raises": 0, "funcs_with_check": 0, "eval_exec": [], "while_true": 0,
                             "globals_stmt": 0, "params_gt6": 0}
    files = [p for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts]
    if len(files) > MAX_FILES:
        raise ValueError("too many files for the loop bound")
    for p in files:
        st["files"] = int(str(st["files"])) + 1
        rel = str(p.relative_to(root))
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            _node_stats(n, rel, st)
    rec: list[str] = st["recursive"]  # type: ignore[assignment]
    st["recursive"] = sorted(set(rec))
    return st


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: p10_scan.py <package_dir>")
    sys.stdout.write(json.dumps(scan(pathlib.Path(sys.argv[1])), indent=1) + "\n")
