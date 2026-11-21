# Network engine: gated phases

*Confidential. Proprietary to Blake Jones. Local use only. Do not publish.*
Written Tue 3 Nov 2026 (CT); revised the same day for the SPEC/PLAN sequences (phases.json v0.2). The machine-readable version is `phases.json` in this folder; it is the source of truth for states and gates. The scope is the headless engine; the front end is a separate project.

## How the phases sit inside the SPEC → PLAN process

- **SPEC.md** (steps S1–S8) turns Blake's words into a layered design filtered by NASA/JPL rules adapted to Python.
- **PLAN.md** (steps PL1–PL8) turns that design into these phases and tells the story as a book: one chapter per phase.
- Both sequences log every step in `steps_log.jsonl`.
- Plan steps are called **PL** so they never clash with phase IDs P0–P8.

| Act | Chapter · Phase | Spec layer |
|---|---|---|
| I Ground truth | 1 · H2, 2 · H1, 3 · P0 | L1, L2 (built); baseline |
| II Make it honest | 4 · P1, 5 · P2 | L3 Dynamics |
| III One shared language | 6 · P3, 7 · P4 | L0 Contract, precision & provenance |
| IV The network goes live | 8 · P5, 9 · P6 | L4 Telemetry |
| V Protect and hand off | 10 · P7, 11 · P8 | L5 Security, L6 Export & API |
| VI Horizons | 12 · R1, 13 · L1, 14 · L2 | Spectral view, C core, model handoff |

**What changed in v0.2:** no phase was added, removed or renamed.
- Every code phase (P0–P8, R1, L1, L2) now has a **rules gate**. New or touched code adds zero new ruff/mypy findings, and the `tools/p10_scan.py` counts (recursion, unbounded loops, functions over 60 lines or 6 parameters) may not rise (SPEC S4, R10).
- P0 adds `RULES_BASELINE.json` (check P0.R).
- P3 adds the SemVer check P3.S.

The whole system is drawn in `system_network.svg` / `.png`; each node is tagged with its phase.

## Where the process comes from

### Borrowed from swinglogic-microsim2-review

Read-only, from Blake's own repo. Its section content is encrypted, so only the plaintext files were read. Nothing was decrypted.

1. **Hash-locked verification with a "0 mismatches" gate.**
   - `MANIFEST.sha256` lists the sha256 of every repo file.
   - Each content set has an encrypted manifest holding a sha256 per file (`tools/build_site.py`).
   - `tools/decrypt_all.py` exits 1 on any mismatch and writes `MANIFEST.plain.sha256`.
   - `assets/app.js` re-checks each file in the browser ("✓ re-verified in browser").
   - `HANDOFF.md` step 3: the verify step "must report 0 SHA-256 mismatches".
2. **A numbered publish pipeline that fails closed.**
   - `HANDOFF.md` steps 1–6: regen → build → verify → secret scan (fails closed; its known false positive is named) → PDF and four checks → push, wait for the Pages workflow, check at 1280 px and 390 px.
   - `tools/build_site.py` aborts on a password that does not match ("GCM auth failed. Aborting."), on a missing meta header, and on a bad set name.
   - `.gitignore` opens with "# never commit plaintext".
3. **Explicit states on every open item, and pre-registered gated runs.**
   - `HANDOFF.md` open items:
     - "PROTEUS1 run 1: FAIL, 5 of 9 gates", followed by the root cause (the PC logger), an amended G3/G1b method, and "run 2 on hold per Nomo".
     - ML/NN items marked OPEN / STOP / Running / Next, with "frozen single-look confirmation".
     - SFM2 marked UNKNOWN.
   - The gate definitions themselves sit inside the encrypted pack and were not read.
4. **A signed, timestamped handoff, with provenance rules.**
   - `HANDOFF.md`: "Last updated: Mon 2 Nov 2026, 9:30 AM CT. Signed: Nomo". It also holds the layout, the procedure, the standing rules and the open items.
   - Its standing rules: label relayed facts UNVERIFIED; cite file, modified time (CT) and sha256; never fabricate.
   - `README.md`: two-way `file:line` citations, an unresolved-citations list (`assets/app.js` marks these "unresolved:"), and a "withheld on purpose" list decided before any file was read.
5. **Modular sets that merge without conflict, plus deterministic small rebuilds.**
   - `sections/index.d/<name>.json` fragments per feature branch, merged into `sections/index.json` by `--merge-only`.
   - Sections are ordered by a meta header (`id/order/title/nav`). Fractional orders (1.5, 5.5 in `sections/index.json`) let a section slot in without renumbering.
   - IDs are HMACs of the path. Unchanged files keep their ciphertext (matched by sha256), and orphaned blobs are removed (`tools/build_site.py`).

**Commit cadence in swinglogic.** 16 commits from Sun 1 Nov 2026, 5:37 PM CT, to Mon 2 Nov, 9:29 AM CT:
- It starts with "main: core review pack".
- The first big step is labelled as such: "Phase 2: two-way code<->content links…" at 6:37 PM CT.
- Then come small topical commits, including three wording commits on the closing note within about 2 minutes (7:51–7:53 PM CT).
- Next morning: a dated "Nov 2 update: … run 1 result and RCA …" commit.
- Finally "Add HANDOFF.md (plaintext-safe)", committed last.

### Already in network-engine (kept, not replaced)

- **Criteria locks.** sha256 plus a CT timestamp, written before the runs: `private/criteria/core/CRITERIA_LOCK.txt`, `private/criteria/kernel/KERNEL_CRITERIA_LOCK.txt`.
- **Locked before running.** Each addendum is titled "Written and locked BEFORE any test run" (`PREREGISTERED_CRITERIA_ADDENDUM_dynamics.json`).
- **The original lock is preserved,** and the change is explained (`KERNEL_CRITERIA_LOCK.original.txt`, `private/README_PRIVATE.md`).
- **Lock checks in the results:** `lock_hashes_match` and `lock_verified` (`outputs/test_results/*.json`).
- **A code-identity proof:** `K9_core_untouched` and `private/verify_export_equivalence.py`.

## States

| State | Meaning |
|---|---|
| planned | Phase defined; criteria not yet written |
| drafted | Pass/fail criteria written, not locked |
| locked | sha256 and CT time recorded in a LOCK file **before any run**; the file is never edited again |
| in_progress | Building and running against the locked criteria |
| gated | Results written with lock_hashes_match, waiting for gate review |
| passed | Every exit check passed, and any approval recorded |
| failed | At least one locked check failed; the FAIL stays on record |
| rca | Root cause written for each failed check |
| amended | A **new** addendum is drafted and locked; the original lock is untouched |
| rescoped | Superseded by a new addendum at Blake's direction; the FAIL stays on record (amendment 1, Blake t52s2) |
| rerun | A fresh single look against the amended lock |
| on_hold | Paused by Blake |
| stopped | Closed without passing; the negative result is kept |

```mermaid
stateDiagram-v2
    [*] --> planned
    planned --> drafted
    drafted --> locked : sha256 + CT time, before any run
    locked --> in_progress
    in_progress --> gated : results + lock_hashes_match
    gated --> passed : all checks pass (+ Blake approval where marked)
    gated --> failed
    failed --> rca : FAIL kept on record
    rca --> amended : new addendum (post hoc label)
    amended --> locked
    locked --> rerun : frozen single look
    rerun --> gated
    rca --> stopped
    rca --> rescoped : Blake's direction (amendment 1)
    rescoped --> drafted : new addendum criteria
    passed --> [*]
    stopped --> [*]
    note right of in_progress : any state --> on_hold (Blake) and back
```

## Rules for every phase

1. Write the criteria and sha256-lock them before any run.
2. Never edit a locked file. Changes go in a new addendum with its own lock line, and the original lock is kept.
3. Every results file carries a lock check. A mismatch fails the gate automatically.
4. A FAIL is never deleted or relabelled. Amendments are labelled post hoc.
5. Tune on a tuning seed set. Accept on one frozen single look at a held-out seed set.
6. Only synthetic data on the box. Real or client data is validated by Blake on his PC.
7. One commit per state change, prefixed with the phase id (e.g. `P2: lock criteria`). HANDOFF.md is updated, timestamped (CT) and signed last.
8. The verify step must report 0 sha256 mismatches before anything is copied or shipped.
9. Never print or store keys. The secret scan fails closed.

## Phase map

```mermaid
flowchart LR
    H1[H1 Core v0.2<br/>gated: 38/43] --> P0
    H2[H2 Kernel 0.1<br/>passed 15/15] --> P0
    P0[P0 Baseline freeze] -->|Blake| P1[P1 Failure triage]
    P1 -->|Blake| P2[P2 Change-detector tuning]
    P2 -->|Blake| P3[P3 Contract v1]
    P3 --> P4[P4 Precision & provenance]
    P3 --> P5[P5 Telemetry]
    P3 --> P7[P7 Encryption & signing]
    P3 -. research .-> R1[R1 Spectral single-band]
    P4 --> P6[P6 Memory vs surface alignment]
    P5 --> P6
    P5 --> P8[P8 Export & API v1]
    P7 --> P8
    P4 --> L1[L1 C core]
    P8 --> L1
    P8 --> L2[L2 LLM pilot]
```

"Blake" on an arrow means his approval is needed to cross it. Every approval point is listed in the phase details below and in `phases.json` (`approval_required`).

## Phase details

Thresholds marked *(proposed)* are suggestions. Blake fixes them when the phase is locked.

### H1: Core v0.2 (done). State: **gated**
- **Result:** 38 pass, 5 fail: C23, C24, C30, C31, C36_disagree_relation_only.
- **Lock:** `private/criteria/core/CRITERIA_LOCK.txt` (locked 8:20–8:34 AM CT, 3 Nov).
- It cannot pass as-is. The failures carry into P1.

### H2: Kernel 0.1 (done). State: **passed**
- 15/15 pass, with `lock_verified` true for both kernel criteria files.
- Lock: `private/criteria/kernel/KERNEL_CRITERIA_LOCK.txt`.

### P0: Baseline freeze. State: planned. **Blake approval required**
- **Goal:** record exactly where things stand.
- **Entry:** H1 and H2 results present; uncommitted work identified (`git status`).
- **Deliverables:**
  - a commit of the current working tree (Blake, on his PC)
  - `BASELINE_LOCK.txt` with the sha256 of every module, criteria file and results file
  - HANDOFF.md v1
- **Pass/fail:**
  - a re-run reproduces the recorded summaries exactly
  - the locks match
  - git status is clean
- **Exit gate:** all pass, and Blake confirms.

### P1: Failure triage (no tuning). State: planned. **Blake approval required**
- **Goal:** a written disposition for each of the 5 failures before anything changes.
- **Entry:** P0 passed.
- **Deliverables:** `FAILURE_REGISTER.md`, plus a draft amendment for C23 (wrong expectation) and C24 (edge convention), labelled post hoc.
- **Pass/fail:**
  - each failure has cited evidence and a disposition
  - the original criteria files are byte-identical
- **Exit gate:** Blake approves each disposition.

### P2: Change-detector tuning. State: planned. **Blake approval required** (lock, K3 re-baseline, results)
- **Goal:** fix the detector's late location and its false changes.
- **Entry:** P1 passed; tuning and held-out seed sets chosen and hashed.
- **Deliverables:**
  - an addendum with candidate variants: first-crossing location, step-model fit, delta_min scaled with the window
  - a tuning report
  - one frozen single-look run
- **Pass/fail:**
  - C30 within 5 s (the existing tolerance)
  - C31 has zero false changes *(proposed)*
  - C36 relation-only is classified not_aligned
  - held-out rates meet the locked thresholds
  - no regression in C29, C32, C33, the other two C36 cases, or K1–K12
- **Exit gate:** all pass on the single look; otherwise failed → rca.

### P3: Network contract v1. State: planned. **Blake approval required** (freeze)
- **Goal:** one versioned contract for all modules; move ingest out of `viewer/`.
- **Entry:** P2 passed, or Blake OKs working in parallel.
- **Pass/fail:**
  - kernel outputs round-trip unchanged
  - null stays null
  - all suites pass
- **Exit gate:** Blake freezes v1.

### P4: Precision and provenance. State: planned. **Blake approval required** (targets)
- **Goal:**
  - a float64 reference
  - propagated error bounds and a per-relation uncertainty ellipse
  - bit-depth provenance
- **Entry:** P3 passed.
- **Pass/fail** *(proposed)*:
  - Monte Carlo reruns fall inside the bounds at the locked coverage rate
  - a float32 run lands inside the float64 bounds
  - an undeclared encoding is refused or flagged
- **Exit gate:** all pass.

### P5: Network as telemetry. State: planned
- **Goal:** the network's life as a stream of change events that replays exactly.
- **Entry:** P3 passed.
- **Pass/fail:**
  - replay reproduces every snapshot bitwise
  - event order is deterministic
  - every event carries the mode hash
- **Exit gate:** all pass.

### P6: Memory vs surface alignment with drift. State: planned. **Blake approval required** (real-data sign-off on his PC)
- **Goal:** align two views of one system; report how their networks disagree and how that drifts.
- **Entry:** P4 and P5 passed.
- **Pass/fail:**
  - injected offset, drift and resets are recovered within the locked tolerances
  - unidentifiable cases are refused
- **Exit gate:** synthetic checks pass, and Blake signs off the real-data check.

### P7: Encryption, signing, key rotation. State: planned. **Blake approval required** (key policy; Blake holds the keys)
- **Goal:** packages protected at rest, with tampering provable.
- **Entry:** P3 passed; key policy approved.
- **Pass/fail:**
  - a flipped byte or a moved blob fails
  - a wrong key fails closed
  - old packages still verify after rotation
  - the secret scan is clean
- **Exit gate:** all pass.

### P8: Export, model handoff, API v1. State: planned. **Blake approval required** (API freeze)
- **Goal:** stable exports (.netpkg, GEXF, GraphML, PyG with a validity mask) and a frozen API: run, stream, export, verify, align.
- **Entry:** P5 and P7 passed.
- **Pass/fail:**
  - round-trip equality, nulls included
  - format validation
  - compatibility tests
- **Exit gate:** Blake freezes API v1.

### R1: Spectral single-band representation (research track, kept separate). State: planned. **Blake approval required** (start, locked test)
- **Goal:** test whether a one-band spectral picture (a primes/zeros-style map) helps compare networks or detect change. It is a representation, not a proof.
- **Pass/fail:** a pre-registered usefulness test against a plain baseline.
- **Exit gate:** pass → may be promoted; fail → stopped and kept on record.

### L1: C core (later). State: planned. **Blake approval required**
- **Entry:** P4 and P8 passed.
- **Pass/fail:** reproduces the locked test set inside the P4 bounds.

### L2: LLM pilot (later). State: planned. **Blake approval required** (start, GPU time on the RTX 5070)
- **Entry:** P8 passed.
- **Pass/fail:** prototype bits-per-byte ≤ baseline × 1.02 and mean block ≥ 4 bytes. This is the draft from the research report.
