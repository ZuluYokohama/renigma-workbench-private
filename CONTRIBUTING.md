# Working on the private workbench

Use Python 3.12 x64, Node 24, pnpm 11.25.0, CMake, and the Visual Studio x64 C++ Build Tools/SDK. See the README for CPU and CUDA builds. Keep engine workers isolated: their upstream packages intentionally have overlapping names.

Open a pull request with the concrete behavior changed and the checks run. The hosted CI builds CPU/native components and the interface, runs software tests, and reports the unchanged Layered research criteria. Do not weaken a locked criterion to make a software check green. A new research outcome must be reported as a new study with its own reference evidence.

Numerical backends must report the backend and precision actually used. GPU acceleration requires measured agreement and explicit hardware execution; drawing with a GPU does not qualify. Do not promote a baseline receipt or historical result into fresh validation of changed source.

The Jovin integration projects source context, normalized AST identities, execution receipts, and release controls into a typed hypergraph. Its documentation defines each evidence kind. AST normalization preserves the original source; it is not a claim that arbitrary code has become safe or mathematically pure.

Keep the repository and artifacts private. Never commit environments, caches, toolkit DLLs, credentials, or real user datasets. Existing private historical receipts retain their original bytes and may contain local paths.
