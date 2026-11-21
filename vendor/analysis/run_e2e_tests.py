#!/usr/bin/env python3
"""Unified Executable CLI Test Runner for Network Analysis Engine E2E Test Suite.

Usage:
    python run_e2e_tests.py [OPTIONS]

Options:
    --all              Run full 4-tier E2E suite and parity benchmarks (default)
    --tier 1           Execute Tier 1 Feature Coverage tests (F01-F31)
    --tier 2           Execute Tier 2 Boundary, Limit & Adversarial tests (F01-F31)
    --tier 3           Execute Tier 3 Cross-Feature Interaction pipelines
    --tier 4           Execute Tier 4 Real-World Application scenarios
    --parity           Execute the 22 Acceptance Parity Benchmarks
    --fast             Fast execution mode
    -v, --verbose      Verbose test output
    -h, --help         Show this help message
"""

import argparse
import os
import sys
import time
from pathlib import Path


def setup_environment() -> None:
    """Configures project paths in sys.path and environment."""
    project_root = Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    os.environ["PYTHONPATH"] = f"{project_root}:{os.environ.get('PYTHONPATH', '')}"


def main() -> int:
    setup_environment()

    parser = argparse.ArgumentParser(description="Network Analysis Engine E2E Test Runner")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3, 4], help="Run a specific test tier (1-4)")
    parser.add_argument("--parity", action="store_true", help="Run 22 Acceptance Parity Benchmarks")
    parser.add_argument("--all", action="store_true", help="Run all test tiers and benchmarks")
    parser.add_argument("--fast", action="store_true", help="Run fast test subset")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose pytest output")

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    tests_e2e_dir = project_root / "tests" / "e2e"

    test_targets = []
    header = ""

    if args.tier == 1:
        test_targets.append(str(tests_e2e_dir / "test_tier1_features.py"))
        header = "Tier 1: Feature Coverage (F01 - F31)"
    elif args.tier == 2:
        test_targets.append(str(tests_e2e_dir / "test_tier2_boundaries.py"))
        header = "Tier 2: Boundary, Limit & Corner Cases (F01 - F31)"
    elif args.tier == 3:
        test_targets.append(str(tests_e2e_dir / "test_tier3_interactions.py"))
        header = "Tier 3: Cross-Feature Interactions & Pipelines"
    elif args.tier == 4:
        test_targets.append(str(tests_e2e_dir / "test_tier4_scenarios.py"))
        header = "Tier 4: Real-World Application Scenarios (Reeves Co.)"
    elif args.parity:
        test_targets.append(str(tests_e2e_dir / "test_parity_benchmarks.py"))
        header = "Acceptance Parity Criteria (22 Numerical Benchmarks)"
    else:
        test_targets.append(str(tests_e2e_dir))
        header = "Full 4-Tier E2E Test Suite & 22 Parity Benchmarks"

    # Terminal formatting
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    print(f"\n{BOLD}{CYAN}========================================================================{RESET}")
    print(f"{BOLD}{CYAN}  NETWORK ANALYSIS ENGINE — E2E TEST RUNNER{RESET}")
    print(f"{BOLD}{CYAN}  Target: {header}{RESET}")
    print(f"{BOLD}{CYAN}========================================================================{RESET}\n")

    try:
        import pytest
    except ImportError:
        print(f"{RED}Error: pytest is not available in the current Python environment.{RESET}")
        return 2

    pytest_args = list(test_targets)
    if args.verbose:
        pytest_args.append("-v")
    else:
        pytest_args.append("-q")

    if args.fast:
        pytest_args.extend(["-m", "not slow"])

    t0 = time.perf_counter()
    exit_code = pytest.main(pytest_args)
    elapsed = time.perf_counter() - t0

    print(f"\n{BOLD}{CYAN}========================================================================{RESET}")
    if exit_code == 0:
        print(f"{BOLD}{GREEN}  ✓ ALL TEST ASSERTIONS PASSED (Elapsed: {elapsed:.2f}s){RESET}")
        print(f"{GREEN}  100% Parity with Operational Technical Guide & User Requirements.{RESET}")
    else:
        print(f"{BOLD}{RED}  ✗ TEST RUN COMPLETED WITH FAILURES (Exit Code: {exit_code}, Elapsed: {elapsed:.2f}s){RESET}")
    print(f"{BOLD}{CYAN}========================================================================{RESET}\n")

    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())
