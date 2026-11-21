# Private GitHub verification

`ci.yml` runs on GitHub-hosted Windows for pushes and pull requests. It installs pinned dependencies, builds native CPU engines and the interface, runs workbench and Analysis tests in separate processes, exercises the browser interface, and verifies a context hypergraph. CPU CI intentionally hides CUDA. Its context graph is not a Jovin execution qualification.

Hosted CPU CI explicitly passes `-UseInstalledTools` to use the Windows 2022 image's LLVM 20.1.8 and Ninja 1.13.2, avoiding the large LLVM archive download. Each executable is resolved from PATH before the Visual Studio environment is loaded; Chocolatey shim targets are resolved to their payloads. Any version mismatch or missing tool fails without falling back. Actual compiler, linker, and Ninja paths, full version output, and executable SHA-256 hashes are recorded in `.cache/ci/toolchain.json` and the job summary. The retained CPU evidence therefore identifies this distinct compiler profile. The [official runner image inventory](https://github.com/actions/runner-images/blob/main/images/windows/Windows2022-Readme.md) documents these installed versions.

Ordinary source builds and `private-release.yml` continue to use checksum-verified LLVM 23.1.6 and Ninja 1.13.2 from `setup_tools.ps1`. The installed profile cannot be combined with `-Cuda` or `-Package`.

The Layered criterion files stay locked. Their eight current failing criteria remain `false` in the reports and appear in the job summary. CI tracks that reviewed baseline while rejecting new failures, exceptions, missing criteria, and lock drift. An operationally green CI job therefore does not mean all research criteria passed.

`private-release.yml` only accepts an explicit dispatch on the private repository's `main` branch. It uses the `private-release` environment and a trusted, preferably ephemeral, self-hosted runner labeled `renigma-cuda-jovin`. Protect `main`, configure that environment's deployment branch rules/reviewers as supported by the account, and restrict repository write access. Never add a pull-request trigger to this self-hosted workflow.

The runner needs Windows x64 with AVX2/FMA3, two visible NVIDIA GPUs for the current qualification matrix, a compatible NVIDIA driver, CUDA 13.5, Visual Studio x64 C++ tools and SDK, CMake, WebView2, Podman, the pinned Jovin installation, and its native image already available. Actions using Node 24 require runner version 2.327.1 or newer. Set repository or environment variables:

| Variable | Value |
|---|---|
| `JOVIN_PYTHON` | Absolute path to the external Jovin environment's `python.exe` |
| `JOVIN_NATIVE_IMAGE` | The enrolled local `sha256:…` image ID or registry image with `@sha256:…` |

The release job rebuilds source, requires actual GPU tests without skips, obtains fresh Jovin native, compiler AST, process trace, and network trace receipts, and verifies the qualified hypergraph. It then tests frozen CPU/GPU execution, browser and native desktop launch, the installer lifecycle, and package integrity. Fresh receipts and selected test evidence are preserved under `evidence/ci/release-<run>-<attempt>` in the source archive. Caches remain outside that evidence.

The staged runtime report distinguishes new checks from historical numerical references and timing studies. It does not copy earlier research success onto changed binaries. Clean-machine validation and code signing remain separate from this trusted workstation job. Publication creates a draft release only after verifying private visibility, artifact hashes and source binding.

Pinned Actions were resolved from official GitHub repositories on 2026-11-20. Workflow syntax was checked with checksum-verified [actionlint 1.7.12](https://github.com/rhysd/actionlint/releases/tag/v1.7.12). The runner trust model follows [GitHub's secure-use guidance](https://docs.github.com/en/actions/reference/security/secure-use).
