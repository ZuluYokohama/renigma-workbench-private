# Native Windows build

Use Windows PowerShell or PowerShell 7 on x64 and run this command from the workbench root.

```powershell
& .\scripts\build_native.ps1
```

Source builds use CMake and the Visual Studio 2022 x64 Build Tools and Windows SDK. Setup downloads LLVM Clang and LLD 23.1.6 and Ninja 1.13.2 into `native/tools`, checks the archives with SHA-256, and uses them locally. The tool archives and extracted files stay in the workbench. Clang compiles the C11 sources and links the PE x64 binaries against the Windows SDK and static CRT. The installed app ships the binaries and uses them directly.

| Artifact | Purpose |
|---|---|
| `native/build/renigma.dll` | Renigma, OrbitLock, and VeriSeam exports for the Python SDK |
| `native/build/spatial-runner.exe` | Spatial three-body trajectory worker |
| `native/build/spatial-fixtures.exe` | Figure-eight, inclined close encounter, scattering, and lattice fixtures |
| `native/build/spatial-regression.exe` | KS and LogH time landing and rollback, KS roundtrip, and selector checks |

The SDK loads `renigma.dll` from `native/build` on Windows. The optional `RENIGMA_LIBRARY` environment variable accepts an absolute path to a staged copy. Build setup runs both spatial CTest programs. The Renigma archive suite can exercise the staged DLL through the same SDK. The suite generates a fixture and receipt, so replay it in a separate working copy.

## Trajectory worker

`spatial-runner.exe orbit SELECTOR STEPS [trace|summary]` reads whitespace-separated numbers from standard input. Send `G`, three masses, final physical time, nine position components, and nine momentum components. Arrange each set of components as three Cartesian triples in body order. Close the input stream after the last number.

The selectors are `full`, `radius`, `geometry`, `conditional`, and `cartesian`. The JSON result includes the latest requested and achieved time, coordinates, momenta, chart, work counters, and numerical diagnostics. Trace mode adds the initial state and sampled accepted steps. A malformed request exits with status 2. A valid request whose integration stops early returns a JSON result with `ok` set to false and the step where it stopped. The research modes `kozai` and `forced` retain their binary64 hexadecimal coordinate fields.

## Installer build tool

```powershell
$compiler = & .\scripts\setup_tools.ps1 -InstallerOnly
& $compiler.Nsis /VERSION
```

The portable NSIS 3.13 bundle comes from the pinned electron-builder binaries release. The helper extracts the verified bundle into `native/tools` and returns the wrapper that sets the correct compiler resource directory. Use it on the build machine.

## Optional Jovin verification

```powershell
& .\scripts\verify_jovin.ps1
```

This command uses an existing external Jovin installation and its pinned local Podman image. It enrolls fresh Renigma and spatial source snapshots and records linked Linux native fixture, FFI, and CLI receipts in `evidence/jovin`. Set `-OutputDir` to use a fresh output directory on a repeat run. Windows PE execution and CUDA hardware checks have their own evidence. The receipt stores contain source snapshots and follow the workspace's private sharing terms.
