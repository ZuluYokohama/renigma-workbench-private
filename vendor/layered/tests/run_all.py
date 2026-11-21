"""Run both test suites (SYNTHETIC data only). Needs the private/ criteria folder.
Results go to outputs/test_results/. Proprietary and confidential (Blake Jones)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
rc = 0
for script in ("kernel/run_kernel_criteria.py", "core/run_preregistered.py"):
    print(f"==== {script}", flush=True)
    rc |= subprocess.run([sys.executable, os.path.join(HERE, script)]).returncode
sys.exit(rc)
