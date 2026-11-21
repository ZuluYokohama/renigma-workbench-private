# Renigma Workbench

A private Windows research application for Network Engine analysis, Renigma signal search, OrbitLock, VeriSeam, and three-body experiments. Each engine runs in a separate worker process. Every run stores its settings, input hashes, actual backend, output files, and log.

The private distribution channel is [ZuluYokohama/renigma-workbench-private](https://github.com/ZuluYokohama/renigma-workbench-private). Everyone granted repository read access can download its [releases](https://github.com/ZuluYokohama/renigma-workbench-private/releases). See the [installation guide](docs/installation.md) and [private distribution permission](PRIVATE_DISTRIBUTION.md).

## Run the application

Open `RenigmaWorkbench.exe` from the installed application or extracted portable folder. The desktop uses the Windows WebView2 runtime. The same executable accepts `--browser` to open the local interface in your browser, or `--serve --port 8765` for a local service. `--data-dir D:\ResearchRuns` chooses where datasets and results are stored. The default is `Renigma Workbench` in your Windows user directory.

Start with a synthetic example, or upload a dataset. Review the input preview, choose an engine and operation, then run it. Use the Runs list to revisit a result. Exports contain the input snapshots, parameters, numerical artifacts, and run metadata. A cancelled or interrupted run keeps its status and log.

## Engines

| Engine | Purpose | Compute |
| --- | --- | --- |
| Layered Network Engine | Declared streams, measurement axes, relations, missing observations, and reproducible modes | CPU |
| Network Analysis | Affinity, precision, diffusion, multiscale structure, hierarchy, and sheaf analysis | CPU, with GPU precision and diffusion operations |
| Renigma | Causal signal search with configurable objectives and coupling tiers | Native CPU |
| OrbitLock | Cislunar propagation probe from the Renigma library | Native CPU |
| VeriSeam | Evidence-gating probe from the Renigma library | Native CPU |
| Spatial three-body | General positions and momenta, KS/LogH chart selection, and physical-time landing | Native CPU |
| Planar three-body | Equal-mass, zero-velocity initial conditions on the existing two-dimensional slice | CPU or CUDA |

CPU, Auto, and Require GPU choices are operation-specific. The result records what actually ran. The GPU implementation uses FP64 for Network Engine math and the trajectory solver. Rendering the graph in the interface is separate from numerical GPU execution.

Synthetic examples are generated measurements. Renigma's returns example is a research fixture. OrbitLock and VeriSeam probes measure their configured cases. Numerical test outcomes and timing measurements have the scope recorded in the release evidence.

## Build from source

The current native build targets Windows x64 CPUs with AVX2 and FMA3. Source builds use Python 3.12, CMake, the pinned LLVM/Ninja tools fetched by `scripts/setup_tools.ps1`, and the Windows x64 SDK from Visual Studio Build Tools. GPU source builds use NVIDIA CUDA 13.5, a compatible NVIDIA driver, and Visual Studio C++ tools. Frontend builds use Node 24 and pnpm 11.25.0 with the checked-in lockfile.

```powershell
.\scripts\build.ps1 -Python python -Package
# Include the planar CUDA solver and redistributable runtime:
.\scripts\build.ps1 -Python python -Cuda -Package
```

These commands install pinned Python/frontend dependencies, build the native libraries and interface, run workbench checks, and package the release. For development, omit `-Package`, then run `.venv\Scripts\python.exe -B workbench.py`.

Newly frozen source builds identify themselves as unverified builds. The original release's hardware and numerical evidence remains available as a baseline; it does not automatically certify changed binaries.

Run `pytest tests` from the root with the lab interpreter. The original archive test suites and their reproduction results are recorded in `evidence`. The matching private Layered criterion files recovered from the older local checkout are included with this private source build. Their assertions remain intact. Legacy change detection, variance networks, and scale-alignment criteria have open research outcomes recorded in the validation report.

`scripts/build_package.ps1` freezes the executable, compiles the Windows installer, and creates source and portable archives. `dist` holds the consolidated private release and SHA-256 manifests. Build tools, package caches, and the development environment remain outside the source archive.

The installer offers an optional NVIDIA runtime component. `Setup.exe /S /GPU=1` includes it during a silent installation; a CPU-only upgrade removes that optional component. This release's portable archive includes the runtime; source builds include it when built with `-Cuda`. An installed NVIDIA driver is required for CUDA execution. The desktop requires WebView2, which was present on the tested Windows workstation.

## What the validation means

The original 0.1.0 package is an unsigned private release candidate. Its 19 workbench tests and the Network Analysis archive's 1,179 tests passed. The current CI also runs the added distribution, hypergraph, and qualification-policy tests and records its actual totals. Packaged execution was checked with developer tools and the system CUDA toolkit hidden, including CPU operation and numerical CUDA execution on an RTX 5070 and GTX 1660 Ti. A separate clean Windows machine was unavailable.

GPU results agree with CPU references within the recorded FP64 tolerances. The measured Network Analysis workloads were slower on GPU once transfers and setup were included, so Auto uses CPU for those operations. Require GPU executes the supported numerical operation on the selected device. A GPU selection does not imply Tensor Core execution or a speed improvement.

The rebuilt planar solver passes the frozen independent-label target at 98.81% weighted agreement. The existing adaptive maps score 91.19% when rescored; those maps were not regenerated. These checks cover the declared planar initial-condition slice. The spatial solver was compared against independently computed 106- and 122-digit Cartesian references; the smaller tested time step passed the recorded full-trajectory error gate. Jovin evidence chains bind the native Renigma and spatial checks to their source and binaries.

The Layered archive's locked tests retain 13/15 kernel and 37/43 core passes. Some failures concern obsolete source/preset expectations or inconsistent numerical criteria; change timing, count scaling, and relation-only alignment also have open research outcomes. Those features remain exploratory. Passing the software and numerical checks does not establish a general solution to the three-body problem or publication readiness. See `evidence/release-validation.json` and the preserved criterion results for exact scopes and limits.

## CI, Jovin, and the hypergraph

GitHub-hosted Windows CI builds CPU/native components and the interface, runs regression suites and browser workflows, and verifies a source-context hypergraph. It preserves the locked research failures as failures and checks for regressions against the declared baseline.

The manually dispatched private release workflow runs on a trusted Windows CUDA/Jovin runner. It builds fresh binaries, tests CPU and GPU execution, checks the desktop and installer lifecycle, and requires fresh Jovin execution, compiler-AST, tracing, and hypergraph receipts before creating a draft release. New binaries keep historical numerical benchmarks and reference studies labeled as baselines.

The hypergraph has three explicit layers. Context nodes bind source bytes, configuration, and normalized ASTs. Execution nodes bind recorded runs and artifacts. Control hyperedges express the conjunction of gates needed for qualification. A source or receipt change invalidates the corresponding binding.

Here, AST “purification” means a documented structural normalization: source text remains unchanged, Python comments and locations are omitted from AST identities, and identifiers, literals, and syntax remain represented. It does not prove safe or pure program behavior. Jovin's native execution uses C11; its current compiler-AST profile is C++20 and is labeled as a distinct inspection context. Observed process/syscall tracing has its declared collection scope. See [verification details](verification/README.md).

The release channel keeps each GitHub asset below 2 GiB. The installer and portable ZIP download individually; the complete ZIP is also provided in hash-checked parts. Release publication checks repository privacy, committed source provenance, installer qualification, Jovin bindings, and artifact hashes.

## Data and privacy

The service binds to `127.0.0.1`. The interface uses bundled assets. Inputs remain on the workstation and are copied into their run before computation. NPZ imports reject Python object arrays. Dataset imports accept files up to 1 GiB. Run bundles can contain private inputs, so share them only with their intended readers.

The original source archives and a member-by-member hash inventory are preserved. Modifications and package versions are included in the release evidence. This combined package is private. Component copyright and proprietary notices remain attached to their sources.
