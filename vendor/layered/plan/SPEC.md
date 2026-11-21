# Network engine: SPEC sequence (S1–S8)

*Confidential. Proprietary to Blake Jones. Local use only. Do not publish.*
Written Tue 3 Nov 2026, CT. Scope: the **headless engine only**. The front end (editor, timeline, viewer app) is a separate future project.

## How to read this file

The spec is built as a numbered sequence of steps, **S1 to S8**. Each step:
- takes named inputs
- produces a named output (a section of this file)
- has a gate that has to pass before the next step starts
- gets one entry in the shared step log, `steps_log.jsonl`, with the sha256 of what it produced

The plan (`PLAN.md`) runs the same way, with its own steps PL1–PL8. Step states are listed in §0.

| Mark | Meaning |
|---|---|
| **BUILT** | The code is in `/workspace/export/network-engine/` and a test exercises it. |
| **DESIGNED** | Written down well enough to build (engine private docs or the Network studio research report), but no code yet. |
| **IDEA** | A direction only. No design yet. |

### §0 Step states (shared by SPEC and PLAN)

| State | Meaning |
|---|---|
| `drafted` | Written, not yet checked. |
| `checked` | Its own gate passed (self-check), with output hashed into the log. |
| `gated` | Waiting for Blake's approval. Nothing downstream may treat it as final. |
| `locked` | Blake approved. Its sha256 is frozen; a change means a new step and a new hash, never an edit in place. |
| `reopened` | A later step found a problem. The step is redone as a new log entry that names the one it replaces. |

| Step | Name | Gate to pass | State now |
|---|---|---|---|
| S1 | Intent record | Quotes are verbatim and sourced | checked |
| S2 | Compress to principles | Every principle traces to a quote | checked |
| S3 | Layered design | Every item has a mark and evidence | checked |
| S4 | Rules filter (NASA/JPL → Python) | Every rule has a Python counterpart and a check tool, or is marked "not applicable" with a reason | checked |
| S5 | Other standards | Every standard cited from a fetched source | checked |
| S6 | Libraries and formats | Licences recorded; no GPL in the core | checked |
| S7 | The returned expression | One typed result covers every layer | checked |
| S8 | Spec lock | Blake approves; SPEC.md sha256 frozen | **gated** |

---

## S1. Intent record

**Inputs:** Blake's messages in this conversation, and his own document `ARTICULATION.md` in the engine repo.
**Output:** the quotes below, unedited. Spelling is Blake's own.

**Q1 (message pt46u, 3 Nov 2026):**
> "well i dont want anyone getting credit for anything related so if you can do a brainstorming:spec then transition into phases with the dynamic we currently have with all the condition and states related to how https://github.com/ZuluYokohama/swinglogic-microsim2-review was constructed which was amazing to watch...i think we got a winner."

**Q2 (message pt47u, 3 Nov 2026):**
> "i like the spec->plan idea where the spec is basically a compressed representation of the users linguistically expressed idea transformed into a cohesive framework and design for code in layers and filtered through best practices like NASA's JPL codewriting rules and others adapted for the scope like available libraries etc and formats for optimizing the internals in like i said a higher order returned expression...which then in plan mode..both seqences btw with all the same controls and steps notated and logged for precision and step through...and the final plan is the table of contents basically with acts, chapters and the paragraphs of how its is all going to tie together with a network rendering in SVG of the final way by which the system takes input and does what it will do....then each phase is aligned to the system we have built. Make sense?"

**Q3 (`ARTICULATION.md`, headings and key lines, Blake's text):**
> "Nothing exists on its own … The relationships are what is real."
> "Time is the spacing between things happening."
> "Everything is a weight … how much of its possible range it is using."
> "The network is alive … The thing worth extracting isn't any single value. It's the network itself, its weights, and the conditions under which it changes."
> "Missing is not zero … absent stays absent. It is never filled in."

Earlier ideas from the research conversation are carried in as summarised in the previous spec. They are not verbatim: the float64 reference with an "ellipse of uncertainty", bit-depth provenance, memory-tool vs surface alignment with drift, the spectral single-band view, key fill/rotation, the C core, and the LLM.

**Gate S1:** quotes are copied, not paraphrased, and each has a source. **Passed.**

## S2. Compress the intent into principles

**Input:** S1. **Output:** ten principles, each traced to a quote.

| # | Principle | Plain meaning | From |
|---|---|---|---|
| I1 | No outside credit | Nothing in the code or docs names or credits outside people or plugins. Proprietary, local only. | Q1 |
| I2 | Spec → plan, two sequences | First turn the idea into a design (spec), then turn the design into ordered work (plan). Both run under the same controls. | Q2 |
| I3 | Same controls everywhere | Numbered steps, gates, a log, hashes and explicit states, in the swinglogic style. | Q1, Q2 |
| I4 | Layers | The code is designed in layers, and each layer only talks to its neighbours through the contract. | Q2 |
| I5 | Filtered by proven rules | NASA/JPL coding rules, adapted to Python, decide how the code is allowed to be written. | Q2 |
| I6 | Fitted to what exists | Choose the libraries and file formats that are available and suitable, not an ideal world. | Q2 |
| I7 | One returned expression | A run gives back one complete, typed result that carries everything: network, states, bounds and fingerprint. | Q2 ("higher order returned expression") |
| I8 | A book, not a list | The final plan reads like a book: acts, chapters and paragraphs that explain how it ties together, plus one picture of the whole system. | Q2 |
| I9 | Aligned to what is built | Every phase points at real code, or says plainly that the code doesn't exist yet. | Q2 |
| I10 | The engine's own ideas | Relations first, time as spacing, everything a weight, a living network, missing is not zero. | Q3 |

**Gate S2:** each principle cites at least one quote. **Passed.**

## S3. Layered design

**Inputs:** S2; the engine code; `/workspace/research/network_studio_stack.md`.
**Output:** seven layers. Each item is marked, and BUILT items point to code and tests.

Evidence for the current state comes from the test suites, re-run on a scratch copy (`/tmp/ne`) on 3 Nov 2026. The results matched `outputs/test_results/*.json`:
- core pre-registered: 38 pass, 5 fail, lock hashes match
- kernel: 15/15
- ingest: 57
- viewer smoke: 10

The last commit is `7b38f93` (10:36 AM CT). The uncommitted work counts as BUILT here.

```
L6 Export & API      .netpkg, formats, run/stream/export/verify/align
L5 Security          sign, encrypt, key IDs and rotation
L4 Telemetry         the network's own life as a replayable stream
L3 Dynamics          relations over time, change events, states
L2 Kernel            relations, levels, multiscale, modes, fingerprints
L1 Data              intake, index, weights, missing-data rules
L0 Contract          one versioned schema + the 5 states, read/written by all
--- cross-cutting:   precision & provenance (float64 reference, bounds, bit-depth)
--- later:           C core (L2 swap), model handoff (after L6), spectral view (R1)
```

### L0 Contract — DESIGNED (partly BUILT)
- **BUILT:**
  - a versioned input schema (`schema_export.py`, `core.schema.json`, `$id urn:blake-jones:core:v0.1`)
  - `kernel_version` "0.1" written into `summary.json`
  - a mode hash on every run
- **DESIGNED (research report):**
  - one shared contract; modules never import each other's internals
  - element IDs that are never reused
  - a topology revision log
  - change events with a mode hash
  - the five states: ABSENT, GATED_OFF, ACTIVE, OUT_OF_RANGE, REFUSED
- **Versioning:** SemVer 2.0.0 (S5).

### L1 Data — BUILT
- **Intake:** `viewer/ingest.py` reads delimited files, record files, LAS and SQL dumps (57 checks). It should move out of `viewer/` into an engine module.
- **Index:** `index.py`, with any channel as the backbone (C1, C17, K7a).
- **Weights:** `weights.py`, physical and observed (C34, K7b).
- **Missing is not zero:** K10, K11, and the ingest NULL check.
- **Time as intervals:** `intervals.py`, `stream.py` (C20–C22, C33, K12).

### L2 Kernel — BUILT
- **Relations:** `relations.py` (C15–C18).
- **Relations as nodes, with repeatable levels:** `linegraph.py` (C25a–e, C26).
- **Multiscale variance networks:** `multiscale.py` (C35 passes; C36 relation-only fails).
- **Modes and fingerprints:** `kernel/mode.py` (K5, K8).
- **Entry point:** `kernel.run(data, spec, mode) -> NetworkResult`.

### L3 Dynamics — BUILT, with known failures
- **BUILT:** `dynamics.py` (`DynamicLinearRelation`, `regime_changes`); C29, C32, C33 pass.
- **Failing:** C30 (the change is located late) and C31 (a false change). The detector is **not tuned**.
- **Also failing:** C23 (a wrong locked expectation) and C24 (an edge convention). See PHASES.md.

### L4 Telemetry — DESIGNED
The network's own life is published as change events, and a replay rebuilds any moment. Formats: Arrow IPC, MCAP, Rerun. A search of `src/` finds no streaming code.
- **Two-view alignment (memory vs surface) with drift — IDEA.** The foundations are BUILT: C10, C11, K12 and the clock-jump/reset fixtures. Real client data stays on Blake's PC.

### L5 Security — IDEA
The swinglogic pattern is reused:
- AES-256-GCM, with the path as authenticated data
- PBKDF2-SHA256 at 600k iterations
- a magic header
- fail-closed checks

New in this layer:
- a manifest signature
- key IDs with scheduled rotation (cryptoperiods per NIST SP 800-57)

Keys are never stored, printed or logged.

### L6 Export & API — BUILT v0, DESIGNED v1
- **BUILT:**
  - `summary.json`, `mode.json`, `arrays.npz`
  - involvement output
  - JSON Schema export
  - the CLI
  - plugins
- **DESIGNED:**
  - `.netpkg` (Parquet tables + manifest with sha256s, `levels.zarr`)
  - GEXF, GraphML
  - PyG arrays with a validity mask
  - safetensors
  - a frozen v1 API: run, stream, export, verify, align

### Cross-cutting: precision & provenance — IDEA, with BUILT foundations
- **BUILT:**
  - all math in float64
  - `effective_time_resolution_s()`
  - a required residual `sigma` (C18)
  - stated tolerances (C20–C21)
- **IDEA:**
  - a float64 reference run
  - bounds carried through every step: the drilling-style "ellipse of uncertainty"
  - bit-depth provenance per channel
  - any faster path must land inside the reference bounds

### Later
- **C core — DESIGNED (rules only).** Python stays the reference. The C core is trusted only after it reproduces the Python numbers inside the bounds. Bindings via nanobind or cffi.
- **Model handoff / LLM — IDEA (pilot DESIGNED).** Runs on the RTX 5070, which stays reserved for ML/NN.
- **Spectral single-band view — IDEA.** A way of drawing and comparing networks only. It proves nothing about number theory.

**Gate S3:** every item has a mark, and every BUILT item names a file and a check. **Passed.**

## S4. Rules filter: NASA/JPL rules adapted to Python

**Inputs:**
- **Power of Ten:** G. J. Holzmann, "The Power of Ten — Rules for Developing Safety Critical Code", NASA/JPL Laboratory for Reliable Software, *IEEE Computer*, June 2006, pp. 93–95. Fetched from https://spinroot.com/gerard/pdf/P10.pdf.
- **JPL C standard:** *JPL Institutional Coding Standard for the C Programming Language*, version 1.0, 3 March 2009 (JPL document CL#09-0763). Its levels are LOC-1 Language, LOC-2 Predictable Execution, LOC-3 Defensive Coding and LOC-4 Code Clarity. LOC-5/6 (MISRA) are not in the public edition. Fetched from https://yurichev.com/mirrors/C/JPL_Coding_Standard_C.pdf.
- **Tool documentation:** ruff rules (https://docs.astral.sh/ruff/rules/), mypy command line (https://mypy.readthedocs.io/en/stable/command_line.html), and the Python language reference for `assert` (https://docs.python.org/3/reference/simple_stmts.html).

**Output:** the mapping below. These rules were written for C on spacecraft, so some have no exact Python equivalent. Where that happens, the table gives the closest honest substitute and says so.

### S4.1 Mapping table

| # | NASA/JPL rule (source) | Python version for this engine | How it is checked |
|---|---|---|---|
| R1 | Simple control flow; **no recursion**, so the call graph has no cycles (P10 #1; JPL 4) | No recursion anywhere in the engine. Tree or graph walks use an explicit stack with a size limit. | AST scan (`tools/p10_scan.py` in this folder); code review |
| R2 | **Fixed upper bound on every loop**, provable; exceeding it is an error (P10 #2; JPL 3) | Loops run over sized things (`range(n)`, arrays). Any `while` has a named `MAX_*` bound and raises `BoundExceeded` when it is hit. One annotated server loop (`# non-terminating: telemetry server`) is allowed, as in JPL 3. | AST scan for `while True` and unbounded `while`; review |
| R3 | **No dynamic memory after init** (P10 #3; JPL 5) | No exact Python equivalent, because Python allocates all the time. The substitute: in hot paths, preallocate NumPy arrays and ring buffers at setup, size them from the spec, and don't grow lists inside per-sample loops. | Benchmarks plus review on kernel and telemetry hot paths |
| R4 | **Function fits on a page, about 60 lines** (P10 #4; JPL 25 adds **≤ 6 parameters**) | ≤ 60 lines per function, ≤ 6 parameters, cyclomatic complexity ≤ 10. | ruff `C901` (complexity), `PLR0913` (too many arguments), `PLR0915` (too many statements, default 50); AST line count |
| R5 | **Assertions: at least 2 per function on average**, side-effect free, with an explicit recovery on failure (P10 #5; JPL 16: every function over 10 lines has at least one) | Use explicit checks that raise a named error: `if not cond: raise ContractError(...)`. **Do not use bare `assert`**: the Python reference says no code is emitted for `assert` when Python runs with `-O`, so the check would silently disappear. Target: ≥ 1 check per function over 10 lines, and ≥ 2 on average across a module. | ruff `S101` (flags `assert`), `B011`; AST scan for raises per function |
| R6 | **Smallest scope**; no shadowing; prefer pure functions and immutable data (P10 #6; JPL 13) | No mutable module-level state, and no `global`. Frozen dataclasses for settings and results. No shadowing of built-ins. | ruff `A001`/`A002` (builtin shadowing), `PLW0603` (global statement), `B006` (mutable default); mypy |
| R7 | **Check every return value; validate parameters** at the start of every public function (P10 #7; JPL 14, 15) | Public functions validate inputs first. No silently ignored results. No bare or blind `except`, and no `except: pass`. | mypy `--strict` (includes `--warn-return-any`); ruff `BLE001` (blind except), `S110` (try-except-pass), `B904` |
| R8 | **Limited preprocessor**; no tricks that change code at build time (P10 #8; JPL 20–23, 31) | No `eval`/`exec`, no `pickle` on outside data, and no import-time side effects. Imports are not conditional except for clearly marked optional extras (for example `cairosvg`). | ruff `S307` (eval), `S102` (exec), `S301` (pickle) |
| R9 | **Restricted pointers; no function pointers** (P10 #9; JPL 26–30) | The nearest Python risk is dispatch by name. Plugins come from a **fixed, named registry** (a frozen dict built at import), never from `getattr` on a string or a dynamic import of user text. | ruff `B009`; review of `kernel/plugins/` |
| R10 | **All warnings on; static analysis daily with zero warnings** (P10 #10) | Run `ruff check` and `mypy --strict --warn-unreachable` on every change. `--warn-unreachable` is not part of `--strict`, so it is added. Zero warnings in new or touched code from P0 on (a "ratchet": the counts can only go down). | ruff + mypy in the pre-commit/CI script |
| R11 | **Sized types** (JPL 17: `U32`, `I16`, …) | Explicit NumPy dtypes (`float64`, `int64`, `int32`) on every array that crosses a layer boundary. Seeded `numpy.random.Generator`, never the legacy global RNG. | ruff `NPY002`; contract schema |
| R12 | **No side effects in boolean expressions; explicit parentheses** (JPL 18, 19) | No walrus or calls with side effects inside conditions on hot paths. Parenthesise mixed `and`/`or`. | Review; ruff `SIM` rules |
| R13 | **Data-only messages between tasks; one owner per shared data** (JPL 6, 8) | Telemetry carries data only (Arrow/MCAP records), never callbacks or objects. Each table has exactly one writer module. Ownership moves explicitly through the contract. | Contract schema; review |
| R14 | **Locks in a fixed order, unlocked in the same function** (JPL 9) | If threads are used: `with lock:` blocks only, with one documented lock order. | Review |
| R15 | **No task delays for synchronisation** (JPL 7) | No `time.sleep` used to wait for another part of the system. Use events or queues. | AST scan for `sleep` in `src/` |
| R16 | **One statement per line** (JPL 24) | No `;`-joined statements. | ruff `E702` |
| R17 | Extra for Python: honest time and comparisons | Timezone-aware datetimes; `zip(..., strict=True)`. | ruff `DTZ005`, `B905` |
| R18 | Waivers (JPL: a deviation needs independent approval; review the standard at most once a year and at least every five years) | Any rule exception is written down with a reason and approved by Blake. These rules are reviewed when the plan is locked and then yearly. | `WAIVERS.md` (planned) |

### S4.2 Where the code stands today (measured, not fixed)

These counts come from the scratch copy `/tmp/ne`, run on 3 Nov 2026 with ruff 0.17.3 and mypy 2.4.1. Nothing in the original repo was changed. They are a **baseline** to ratchet down from. They are not a verdict, since the code was not written to these rules.

| Measure | Count |
|---|---|
| Python files / functions | 31 / 322 |
| Functions longer than 60 lines (R4) | 7 |
| Functions with more than 6 parameters (R4) | 2 |
| ruff `C901` complexity / `PLR0913` / `PLR0915` | 23 / 9 / 7 |
| Recursive functions (R1) | 3 (`kernel/mode.py:_merge`, `kernel/pipeline.py:_jsonable`, `kernel/pipeline.py:_pred`) |
| `while True` loops (R2) | 1 |
| `assert` statements / explicit `raise` (R5) | 0 / 153 (65 of 322 functions contain at least one check) |
| `eval`/`exec` (R8), `global` (R6) | 0 / 0 |
| ruff `BLE001` blind except / `B905` zip without strict / `E702` (R7, R17, R16) | 3 / 11 / 45 |
| mypy `--strict` errors | 805 across 25 files |

Line length (E501, 862 hits) and unused imports (F401, 78) are style findings. They are left to the formatter and are not part of the safety rules.

**Gate S4:** every NASA/JPL rule maps to a Python rule and a check, or is plainly marked as having no exact equivalent (R3). **Passed.**

## S5. Other standards (fetched sources)

| Standard | What it decides here | Source |
|---|---|---|
| **SemVer 2.0.0** | Contract and API versions. A released version is never modified; `0.y.z` means unstable; `1.0.0` defines the public API (P8 freezes v1). | https://semver.org/ |
| **IEEE 754 binary64 via Python floats** | The float64 reference. Each operation can add up to about 1 part in 2^53 of rounding error. Use `math.fsum` / compensated sums for long totals and `math.isclose` for comparisons, never `==` on floats. | https://docs.python.org/3/tutorial/floatingpoint.html |
| **NIST SP 800-57 Part 1 Rev. 5** (Barker, May 2020) | Key management: key IDs, cryptoperiods, and rotation ("key fill") for P7. | https://doi.org/10.6028/NIST.SP.800-57pt1r5 |
| **OWASP Password Storage Cheat Sheet** | Key derivation from a passphrase: Argon2id (m = 19 MiB, t = 2, p = 1), or PBKDF2-HMAC-SHA256 at 600,000 iterations when FIPS is needed. That matches swinglogic. | https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html |
| **mypy `--strict`** | Type checking, listed in R7/R10. | https://mypy.readthedocs.io/en/stable/command_line.html |
| **ruff rule set** | Lint, listed in R4–R17. | https://docs.astral.sh/ruff/rules/ |

**Gate S5:** every row has a fetched URL. **Passed.**

## S6. Libraries and formats (from the Network studio research report)

**Input:** `/workspace/research/network_studio_stack.md`. Versions and licences are as recorded there.

| Need | Choice | Why |
|---|---|---|
| Tables in memory | **pyarrow 26.0.1** (Apache-2.0) | A validity bitmap per column keeps "absent" separate from zero, so the missing-data rule holds at the storage level. |
| Fast table work | **Polars**, **DuckDB 2.0.0** (MIT) | Column operations and SQL over Parquet without copies. |
| On-disk tables | **Parquet** | Columnar, typed, hashable per file. |
| Levels / big arrays | **Zarr 3.4.2** | Chunked arrays for multiscale levels. |
| Telemetry | **Arrow IPC + MCAP (mcap 1.6.0, MIT)**; **Rerun** viewer | A replayable, timestamped record stream. |
| In-process events | **psygnal** (BSD-3) | Data-only signals (R13). |
| Graph exchange | **NetworkX 3.7** (BSD-3); GEXF, GraphML | Standard formats. **igraph is avoided because it is GPL.** |
| Speed-ups | NumPy now; **Numba 0.68.1** later; C core in L1 | Each must match the float64 reference (S5). |
| Model handoff | safetensors, PyG arrays + validity mask | Safe tensor format; nulls survive. |
| Package | **`.netpkg`**: `manifest.json` (sha256 of every file, versions, mode hash) + `elements/topology/weights/conditions.parquet` + `levels.zarr` | One self-checking bundle. |
| Build/test tools | ruff, mypy, jsonschema | S4 checks; contract validation. |

**Gate S6:** licences are recorded and nothing GPL is in the core. **Passed.**

## S7. The returned expression

Blake asked for "a higher order returned expression". In plain terms: one run of the engine is **one function call that returns one complete, typed answer**. Every layer adds its part to that answer, and nothing important travels on the side.

```
RunResult = run(source, spec, mode)

  where run is the fixed chain
    intake  → index → weigh → relate → multiscale → dynamics      (L1–L3)
  and the returned RunResult holds
    network      relations, levels, weights           (L2)
    states       one of the 5 states per element/time (L0)
    events       change events, replayable            (L3 → L4)
    bounds       float64 reference + error bounds     (cross-cutting)
    provenance   source hashes, bit-depth, versions   (cross-cutting)
    fingerprint  mode hash + contract version         (L0)

  and everything after the run reads RunResult, never the internals:
    stream(RunResult)  → telemetry                    (L4)
    package(RunResult) → sign → (encrypt) → .netpkg   (L5, L6)
    align(RunResult_a, RunResult_b) → drift report     (L4, IDEA)
```

Today `kernel.run(data, spec, mode) -> NetworkResult` is **BUILT** and already carries the network, arrays and mode hash. `RunResult` is **DESIGNED**: `NetworkResult` grows into it in P3/P4 by adding states, events, bounds and provenance under the contract. The chain has a fixed number of stages, contains no recursion and runs in a fixed order. That is R1 and R2 applied at the top level.

The picture of this chain is `system_network.svg` (PNG: `system_network.png`).

**Gate S7:** each layer from S3 appears in the returned expression. **Passed.**

## S8. Spec lock — gated

**Action:** Blake reads S1–S7. If he approves, the sha256 of this file is recorded in `steps_log.jsonl` as step S8 with state `locked`. Until then S8 is `gated`, and the plan treats the spec as a draft.

The SPEC.md sha256 for this version is in `steps_log.jsonl` under S7/S8. It isn't written here, because a file can't contain its own hash.
