# Context, execution and control hypergraphs

The graph gives each source revision, AST, compiler context, native execution
receipt and release gate an address derived from its contents. A hyperedge can
bind several of these objects at once. For example, a native result is connected
to its current source inventory, compiler projection and Jovin receipts. The
qualification edge requires all declared gates together; a CPU pass cannot
replace missing compiler or trace evidence.

The three layers keep different kinds of evidence separate:

| Layer | Contents | Meaning |
| --- | --- | --- |
| Context | Raw source hashes, canonical Python ASTs, compiler declarations and compile contexts | What source and static relationships were inspected |
| Execution | Native build/check receipts, observed process and socket/FD syscall relationships | What the governed Jovin native attempt observed |
| Control | Static compiler CFG relations and the required-gate conjunction | Possible compiler control flow and the policy for qualifying this evidence |

Every hyperedge also records its evidence kind. A static source association is
not labeled as an observed function call. Kernel syscall observations do not
establish that a particular SDK function or CFG block ran. ASTs and runtime
projections retain their separate scope inside the same hypergraph.

## Run it

The context-only scan uses the workbench interpreter and executes no inspected
module:

```powershell
.\.venv\Scripts\python.exe -B -m verification.hypergraph build --root . --output evidence/hypergraph/context.json
.\.venv\Scripts\python.exe -B -m verification.hypergraph verify --root . --document evidence/hypergraph/context.json
```

Its `context_only` status and `harness_qualified: false` are intentional. A
context scan does not authorize a release.

For the full harness prerequisite, use a fresh evidence directory and the
separately installed, pinned Jovin environment. The Linux native image and its
collector must be available in Podman; no host execution fallback is provided.

```powershell
$jovinPython = "$env:LOCALAPPDATA\jovin-harness-dev\venv\Scripts\python.exe"
$evidence = '.cache/ci/jovin-fresh-attempt'
.\scripts\verify_jovin.ps1 -JovinPython $jovinPython -OutputDir $evidence -WithAst -WithTrace
& $jovinPython -B -m verification.hypergraph build --root . --output evidence/hypergraph/current.json --jovin-root $evidence --require-jovin
& $jovinPython -B -m verification.hypergraph verify --root . --document evidence/hypergraph/current.json --require-jovin
```

The full path enrolls the native sources, builds and runs the C11 fixtures and
interfaces, parses compiler ASTs, and runs a fresh traced native build/check
attempt. It preserves unsuccessful receipts. The adapter invokes Jovin's actual
read-only native, AST and trace validators, verifies the chain, and checks every
copied native input against the current workbench source. It imports compiler
CFG and observed runtime relationships into typed hyperedges. Failed or missing
gates keep `harness_qualified` false and make the strict command return nonzero.

The harness prerequisite is one part of release CI. Windows execution, GPU
parity, application tests, installer/package checks, redistribution policy and
publication permissions have their own gates. This graph cannot replace them.

## What AST purification means here

Python purification is a deterministic serialization of `ast.parse` output using
`ast.dump(..., include_attributes=False)`. It removes comments and source-position
attributes. It preserves identifiers, literal values, docstrings and AST field
order. It neither edits the input nor imports or executes it. This makes syntax
structure comparable while the raw-byte hash still distinguishes formatting
changes. The parser version and policy are recorded.

The Python AST scope covers `workbench.py` and owned Python under `backend`,
`scripts` and `verification`. Other configured source trees, archives, workflow
policy and build metadata are hashed as context. TypeScript/TSX, PowerShell,
CUDA and third-party Python are not claimed as purified Python ASTs.

The current Jovin compiler frontend exposes explicit Clang C++20 profiles even
when the input filename ends in `.c`. The native execution build remains C11.
The recorded C++20 declaration/CFG projection is a separate static profile; it
does not certify every C11, Windows, CUDA or conditional compilation context.
Unresolved calls remain unresolved. Canonicalization and AST coverage are not
behavioral purification, mathematical proof, whole-program data-flow analysis,
or a security sandbox.

## Trace and identity limits

The genuine Jovin collector covers the governed Linux native build and checks.
Its process lifecycle and selected process/socket/FD-I/O syscall scope is
`native_build_and_checks`. It is not packet/payload capture or a trace of the
Windows GUI, host orchestration, GPU kernels or unrelated processes. External
network denial does not imply that loopback or local IPC had no activity.
Unsupported collectors, lost events, report limits and incomplete cleanup block
the trace gate. The adapter never turns those results into a passing static
substitute.

`verify` recomputes the inventory, ASTs, validator-source identities, receipt
validation and graph. Source additions, source edits, parser changes, modified
receipts or a changed chain head invalidate the saved graph. Keep the source tree
stable while capturing it. Generate output under `evidence` or `.cache`, outside
the hashed source scope, and rebuild it after the final source change.

Hashes detect edits relative to the saved graph; they do not authenticate its
author or prevent an attacker from replacing an entire writable evidence store.
Publish the verified receipt heads and graph hash through the trusted CI/release
channel to anchor that identity. Jovin receipts retain their enrollment paths;
fresh checkouts should enroll and execute a fresh attempt rather than edit old
receipts to change their paths. The redistributable application does not require
Jovin to run.
