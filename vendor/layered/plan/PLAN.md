# Network engine: PLAN sequence (PL1–PL8) and the book

*Confidential. Proprietary to Blake Jones. Local use only. Do not publish.*
Written Tue 3 Nov 2026, CT. Input: `SPEC.md` (S1–S8). Phase details: `PHASES.md` and `phases.json`.

## Why the plan steps are called PL, not P

The phases already use the IDs **P0–P8** (the main track), plus H1–H2 for history, R1 for research and L1–L2 for later work. If the plan steps were also numbered P1, P2, …, then "P2" could mean "plan step 2" or "phase P2, change-detector tuning". To keep one meaning per name:
- plan steps are **PL1–PL8**
- spec steps are **S1–S8**
- phase IDs stay exactly as they were

## The plan sequence

It uses the same controls as the spec: numbered steps, a gate per step, one log line per step in `steps_log.jsonl` with sha256 hashes, and the same step states (`drafted → checked → gated → locked`, or `reopened`). They are defined in SPEC.md §0.

| Step | Name | Inputs | Output | Gate | State now |
|---|---|---|---|---|---|
| PL1 | Take in the spec | SPEC.md | Its sha256, matched to the S7 log entry | Hash matches; any change to SPEC.md reopens S-steps | checked |
| PL2 | Trace spec to phases | SPEC.md S3 layers, phases.json | Traceability table (below) | Every spec layer lands in at least one phase; every phase serves a layer | checked |
| PL3 | Order and dependencies | phases.json `depends_on` | Act order (below) | No phase starts before the phases it depends on; no cycles | checked |
| PL4 | Fold in the rules filter | SPEC.md S4 | A `rules_gate` on every code phase, plus a P0 rules baseline | Every code phase carries the rules gate | checked |
| PL5 | Write the book | PL2–PL4 | Acts, chapters, paragraphs (below) | Each chapter maps to exactly one phase ID; all 14 phases appear | checked |
| PL6 | Draw the system | SPEC.md S7, PL5 | `system_network.svg` / `.png` (made by `tools/render_system_network.py`) | Every S3 layer appears as a node; each node is tagged with its phase | checked |
| PL7 | Consistency check | All of the above | `tools/check_plan.py` result in the log | Script passes: IDs match, hashes match, no missing phase | checked |
| PL8 | Plan lock | Everything | sha256 of PLAN.md, PHASES.md and phases.json recorded as `locked` | **Blake approves** | **gated** |

### Changes made to the phases (and why)

No phase was added, removed or renamed. All 14 phases are kept. Three additions were made in `phases.json`, each driven by the spec:
1. **`act` and `chapter` on every phase**, so the book and the data say the same thing.
2. **A `rules_gate` on every phase that writes code** (P0–P8, R1, L1, L2; the finished phases H1 and H2 are excluded). It comes from SPEC S4, rule R10. New or touched code must add **zero** new ruff/mypy findings, and the `tools/p10_scan.py` counts may not go up. That is the "ratchet": the code gets cleaner every phase without a big-bang rewrite.
3. **P0 gains one deliverable:** `RULES_BASELINE.json`, holding the S4.2 counts, and the ruff/mypy settings proposed for `pyproject.toml`. Blake makes that change when he commits, as part of P0.

P3 also gains a check: the contract follows SemVer 2.0.0 (SPEC S5).

### Traceability: spec layer → phase

| Spec layer (S3) | Phases |
|---|---|
| L0 Contract | P3 (and every later phase reads it) |
| L1 Data | H2 (built), P3 (ingest moves out of `viewer/`) |
| L2 Kernel | H1, H2 (built), P0 baseline, L1 (C core) |
| L3 Dynamics | P1, P2 |
| L4 Telemetry | P5, P6 |
| L5 Security | P7 |
| L6 Export & API | P8, L2 (model handoff) |
| Cross-cutting precision & provenance | P4 |
| Spectral view (research) | R1 |

---

# The book

This is the table of contents of the whole build. It reads in order: acts are the big movements, chapters are the phases, and the paragraphs explain in plain words how each piece connects to the next. The picture of the finished system is `system_network.svg`.

## Act I — Ground truth: know exactly where we stand

**Chapter 1 · H2 — What already works.**
The engine can already take a file of measurements, put it on a chosen backbone (time, depth or any channel), turn every value into a weight, and build the relation network. All of this happens through one call, `run(data, spec, mode)`, which stamps every run with a fingerprint of its settings. Kernel checks pass 15/15, ingest passes 57 and the viewer smoke passes 10. This is the floor everything else stands on, and nothing later is allowed to quietly change it.

**Chapter 2 · H1 — The core, and the five honest failures.**
The core has 43 pre-registered checks (C1–C36, some in lettered parts); 38 pass and 5 fail. The failures stay on the record as they are: none was hidden and none was re-scored. They matter because they show the method working. The checks were written before the code ran, so a miss is a real miss. Two failures look like wrong expectations or edge conventions; three come from one untuned change finder.

**Chapter 3 · P0 — Freeze the baseline.**
Before anything moves, Blake commits the working tree. Then the test results, the lock hashes and the code-rules counts from SPEC S4.2 are all written down. From here on, every phase can prove it changed only what it meant to change. This is also where the code-rules ratchet starts: from now on, new or touched code adds no new warnings.

## Act II — Make it honest: fix what the checks found

**Chapter 4 · P1 — Triage, with no tuning.**
Each of the five failures gets a written decision before any code changes: either "the expectation was wrong", with a new addendum and its own lock, or "the code is wrong", which sends it to P2. Blake approves each one. That order (decide first, then fix) keeps the fix from bending the test.

**Chapter 5 · P2 — Tune the change finder.**
The change finder is the part that says "the system just changed what it's doing". It currently fires late and once falsely. It is tuned on one set of synthetic seeds and then judged once, on a separate held-out set chosen and hashed in advance. One look, no retries. If it fails, it goes to root-cause analysis, not to another attempt.

## Act III — One shared language: the contract and the truth about numbers

**Chapter 6 · P3 — The network contract.**
Every module gets one versioned contract to read and write. It defines what an element is, its ID (never reused), the five states (absent, gated off, active, out of range, refused), and how changes are recorded. Modules stop reaching into each other; they only talk through the contract. Ingest moves out of the viewer into the engine. The contract is versioned by SemVer, so a released version never changes. When Blake freezes it, it becomes v1.

**Chapter 7 · P4 — Precision and provenance.**
Every number carries where it came from (its source, its original bit-depth, every conversion) and how sure we can be of it. One float64 run becomes the reference, and error bounds grow step by step like the uncertainty ellipse along a drilled well. Any faster version later (float32, GPU, C) has to land inside those bounds or it isn't trusted.

## Act IV — The network goes live: telemetry and two views

**Chapter 8 · P5 — The network as telemetry.**
The network's own life is published as a stream of small data-only records: links appearing, strengthening, fading or breaking, and states switching. Each record is stamped with the contract version and fingerprint. Replaying the stream rebuilds any moment exactly. This is the feedback loop in the picture: the engine's output is itself a network the engine can read.

**Chapter 9 · P6 — Memory vs surface, with drift.**
The same system is often recorded twice: in full in the tool's memory, and thinner and later at the surface. Each copy becomes a network. The two are lined up by the spacing of their events, not by trusting their clocks, and the engine reports where they disagree and how that disagreement drifts. Synthetic tests run on the box; the real-data check runs only on Blake's PC.

## Act V — Protect and hand off

**Chapter 10 · P7 — Encryption, signing and key rotation.**
Packages are signed, so tampering shows without opening them. They can also be encrypted, with the same proven pattern as swinglogic: AES-256-GCM tied to the file's path, and keys from a passphrase via PBKDF2-SHA256 at 600k. Keys get IDs and planned rotation periods, following NIST SP 800-57. New packages use the new key, and old ones stay checkable. Blake holds the keys; they are never stored, printed or logged.

**Chapter 11 · P8 — Export, model handoff and API v1.**
The finished run leaves as one self-checking `.netpkg`: Parquet tables, a Zarr store for levels, and a manifest with a hash of every file. GEXF, GraphML and model-ready arrays (with a mask so missing stays missing) come out of the same package. The API is frozen as v1 (run, stream, export, verify, align), each part with a compatibility test. That is what the future front end and any model will build on.

## Act VI — Horizons: research and later work

**Chapter 12 · R1 — The spectral single-band picture (research).**
This chapter tests whether the whole network can be drawn as one band of frequencies, and whether that picture helps compare networks or spot change better than a plain baseline. It is a way of seeing, not a proof of anything mathematical. If it passes its locked test, it can be promoted into the main track; if not, it stops and stays on record.

**Chapter 13 · L1 — The C core (later).**
Once the contract, the bounds and the API are frozen, the slow inner loops can be rebuilt in C. Python stays the referee: the C core is trusted only when it reproduces the Python numbers inside the P4 bounds on a locked test set. This is where the original NASA/JPL rules apply to the letter, not just adapted.

**Chapter 14 · L2 — The language-model pilot (later).**
Text is cut into blocks where the network sees a change, and the model gets the network's state for each block. The pilot is pre-registered (hashed corpus, simple baseline, one pass/fail number) and runs on the RTX 5070, which stays reserved for this kind of work.

## How it all ties together (one paragraph)

Data comes in from any field and is read honestly: gaps stay gaps. It is put on a chosen backbone, every value becomes a weight, and the engine builds a network of what moves with what, at short and long scales, and how that changes over time. All of that comes back as one complete answer. That answer streams out live as telemetry, which the engine can read back to compare two views of the same system. It is also packaged, signed and sealed for any program or model that comes next. A shared contract runs underneath everything, so every part speaks the same language. Every number carries its origin and its error bounds, every step is logged with a hash, and nothing becomes final until Blake approves it.

The picture: `system_network.svg` (PNG `system_network.png`).
