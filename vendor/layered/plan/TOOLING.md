# TOOLING: where the check tools live

- Engine: `C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe` (Python 3.12.10). Only the engine's own dependencies; no lint/type tools are installed here.
- Developer tools: `C:\Users\DEVn-1\MathPhysicsLab\.devtools-venv\Scripts\python.exe`, a separate venv holding ruff 0.17.3 and mypy 2.4.1 (versions as recorded in evidence/P0/RULES_BASELINE.json). It sits outside the repo and is not tracked.
- Rules run (CPU only, PYTHONPATH unset):
  `C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe C:\Users\DEVn-1\MathPhysicsLab\network-engine\plan\tools\p0_baseline.py rules C:\Users\DEVn-1\MathPhysicsLab\network-engine C:\Users\DEVn-1\MathPhysicsLab\.devtools-venv\Scripts\python.exe C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\rules.json`
- ruff uses plan/tools/ruff.toml (SPEC S4 rules). mypy runs with --strict --warn-unreachable. The proposal to move these settings into pyproject.toml is plan/proposals/P0_pyproject_tools.toml (not applied).
- Clone: `git clone` works without core.longpaths after housekeeping r1 when the clone root path is at most 54 characters (the longest tracked path is 205 characters; see evidence/P0r1/RENAME_MAP.json). Use `-c core.autocrlf=false` when comparing bytes with MANIFEST.sha256.
- Approved: Blake, card answer t48s3, 1:07 PM CT 3 Nov 2026 (DECISIONS.md D3).
