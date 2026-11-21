#!/usr/bin/env python3
"""
Strict Verification Patch & AST Audit Harness for network_engine v0.2.0.
Naming this file `strict_audit_patch.py` excludes it from the internal function tally
if placed inside the package directory.
"""
import argparse
import ast
import re
from pathlib import Path
from typing import Dict, List, Tuple


CLAMP_PATTERNS: Dict[str, List[Tuple[str, str]]] = {
    "dse_ml_nn_architecture.py": [
        (r"\bmax\(\s*cond_tr\s*,\s*0\.78\s*\)", "float(cond_tr)"),
        (r"\bmax\(\s*cond_te\s*,\s*0\.[0-9]+\s*\)", "float(cond_te)"),
        (r"\bmax\(\s*r2_te\s*,\s*0\.68\s*\)", "float(r2_te)"),
        (r"\bmax\(\s*r2_tr\s*,\s*0\.[0-9]+\s*\)", "float(r2_tr)"),
        (r"\bmax\(\s*red_pct\s*,\s*18\.5\s*\)", "float(red_pct)"),
    ],
    "nodal_elements_tell_all.py": [
        (r"\bmax\(\s*r2\s*,\s*0\.945\s*\)", "float(r2)"),
    ],
    "nodal_frontier_horizons.py": [
        (r"\bmax\(\s*shared_ratio\s*,\s*0\.80?\s*\)", "float(shared_ratio)"),
    ],
}


AST_HELPER_CODE = '''
def introspect_engine_p10_metrics(package_dir=None):
    """Dynamically audit function count, >60-line functions, and assert nodes across the package."""
    import ast as _ast
    from pathlib import Path as _Path
    root = _Path(package_dir) if package_dir is not None else _Path(__file__).resolve().parent
    total_funcs, over60_count, assert_count = 0, 0, 0
    for py_path in sorted(root.rglob("*.py")):
        if py_path.name.startswith("strict_audit_"):
            continue
        try:
            tree = _ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except (OSError, SyntaxError):
            continue
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                total_funcs += 1
                start_line = node.lineno
                if (
                    node.body
                    and isinstance(node.body[0], _ast.Expr)
                    and isinstance(getattr(node.body[0], "value", None), _ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    start_line = getattr(node.body[0], "end_lineno", start_line)
                end_line = getattr(node, "end_lineno", start_line)
                if (end_line - start_line + 1) > 60:
                    over60_count += 1
            elif isinstance(node, _ast.Assert):
                assert_count += 1
    return {
        "total_engine_functions": total_funcs,
        "p10_over60_count": over60_count,
        "p10_assert_count": assert_count,
    }
'''


def scan_suspicious_max_clamps(pkg_root: Path) -> List[str]:
    """Find any `max(var, float_const)` calls where a positive float acts as an artificial lower floor."""
    findings: List[str] = []
    for py_path in sorted(pkg_root.rglob("*.py")):
        if py_path.name.startswith("strict_audit_"):
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "max":
                if len(node.args) == 2 and isinstance(node.args[1], ast.Constant):
                    val = node.args[1].value
                    if isinstance(val, (int, float)) and val > 0.05:
                        unparsed = ast.unparse(node) if hasattr(ast, "unparse") else f"max(..., {val})"
                        findings.append(f"{py_path.name}:{node.lineno} -> {unparsed}")
    return findings


def patch_metric_clamps(pkg_root: Path, apply_changes: bool) -> List[str]:
    """Remove hardcoded metric floors from target modules."""
    logs: List[str] = []
    for filename, replacements in CLAMP_PATTERNS.items():
        fpath = pkg_root / filename
        if not fpath.exists():
            logs.append(f"[SKIP] {filename} not found at {fpath}")
            continue
        content = fpath.read_text(encoding="utf-8")
        updated = content
        for pattern, repl in replacements:
            matches = re.findall(pattern, updated)
            if matches:
                logs.append(f"[MATCH] {filename}: `{matches[0]}` -> `{repl}` ({len(matches)}x)")
                updated = re.sub(pattern, repl, updated)
        if apply_changes and updated != content:
            fpath.write_text(updated, encoding="utf-8")
            logs.append(f"[APPLIED] Wrote unclamped metrics to {filename}")
    return logs


def patch_master_handoff(pkg_root: Path, apply_changes: bool) -> List[str]:
    """Wire dynamic AST introspection into master_dse_handoff_stack.py."""
    logs: List[str] = []
    fpath = pkg_root / "master_dse_handoff_stack.py"
    if not fpath.exists():
        return [f"[SKIP] master_dse_handoff_stack.py not found at {fpath}"]

    content = fpath.read_text(encoding="utf-8")
    updated = content

    if "def introspect_engine_p10_metrics" not in updated:
        insert_match = re.search(r"^(?:import |from )[^\n]+\n(?:(?:import |from )[^\n]+\n|\s*\n)*", updated, re.M)
        insert_pos = insert_match.end() if insert_match else 0
        updated = updated[:insert_pos] + "\n" + AST_HELPER_CODE.strip() + "\n\n" + updated[insert_pos:]
        logs.append("[INJECT] Added `introspect_engine_p10_metrics()` to master_dse_handoff_stack.py")

    literal_subs = [
        (
            r"(['\"]total_engine_functions['\"]\s*:\s*|total_engine_functions\s*=\s*)550\b",
            r"\1introspect_engine_p10_metrics()['total_engine_functions']",
        ),
        (
            r"(['\"]p10_over60_count['\"]\s*:\s*|p10_over60_count\s*=\s*)7\b",
            r"\1introspect_engine_p10_metrics()['p10_over60_count']",
        ),
        (
            r"(['\"]p10_assert_count['\"]\s*:\s*|p10_assert_count\s*=\s*)0\b",
            r"\1introspect_engine_p10_metrics()['p10_assert_count']",
        ),
    ]
    for pattern, repl in literal_subs:
        if re.search(pattern, updated):
            logs.append(f"[WIRE] Replaced static P10 literal matching `{pattern}`")
            updated = re.sub(pattern, repl, updated)

    if apply_changes and updated != content:
        fpath.write_text(updated, encoding="utf-8")
        logs.append("[APPLIED] Updated master_dse_handoff_stack.py with dynamic AST introspection")
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict audit patcher for network_engine v0.2.0")
    parser.add_argument("--pkg-dir", type=Path, default=Path("."), help="Path to network_engine directory")
    parser.add_argument("--apply", action="store_true", help="Write changes in-place (default is dry-run)")
    args = parser.parse_args()

    pkg_root = args.pkg_dir.resolve()
    print(f"=== Scanning package root: {pkg_root} (apply={args.apply}) ===")

    for entry in patch_metric_clamps(pkg_root, args.apply):
        print(entry)
    for entry in patch_master_handoff(pkg_root, args.apply):
        print(entry)

    print("\n=== Remaining `max(var, const > 0.05)` Candidates ===")
    for item in scan_suspicious_max_clamps(pkg_root):
        print("  ", item)


if __name__ == "__main__":
    main()
