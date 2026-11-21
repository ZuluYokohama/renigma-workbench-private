# E2E Test Infrastructure Specification & Architecture
**Project**: Network Analysis Engine & Native Desktop GUI Suite  
**Author**: E2E Test Writer (`teamwork_test_writer_e2e_1`)  
**Track**: Parallel E2E Testing Track (Independent & Opaque-Box)  
**Standard**: Requirement-Driven Verification & Operational Guide Parity  
**Date**: 2026-11-10  

---

## 1. Test Philosophy & Strategic Principles

The Network Analysis Engine (NAE) and its native Desktop GUI Suite represent a multi-paradigm analytical platform spanning continuous physical time-series, graph spectral analysis, 4-level topological hierarchies, cellular-sheaf process stalks, and real-time operational state decoders.

The testing architecture adheres to five foundational tenets:

### 1.1 Opaque-Box & Requirement-Driven Design
All end-to-end (E2E) test suites are derived strictly from:
1. User requirements in `ORIGINAL_REQUEST.md` (R1 Engine, R2 Desktop GUI, R3 Multi-Scale Structural Involvement, and Cellular Sheaf Process Stalks).
2. The authoritative *Operational Technical Guide — Multi-Level Structural Involvement & Scale-Locked Discovery (Well: REV GF STATE T7-50-41 1H, Reeves Co., TX)*.
3. Physical and mathematical invariance laws (conservation of force, hydraulic power continuity, Shannon information bounds, Laplacian positive semi-definiteness, Betti number counts, cocycle consistency).

Tests do **not** inspect or depend on private implementation internals, internal function names, or module-private state. They verify observable public contracts, mathematical invariants, transformed topological structures, decoded state sequences, and alert triggers.

### 1.2 Multi-Scale & Multi-Level Topological Invariance
Unlike conventional scalar testing (which tests scalar equality $y = f(x)$), relational testing validates topological invariants:
- **Relational Invariance**: Pairwise correlation across physical subsystems under scale-smoothing ($L = 1\text{s} \to 128\text{s}$).
- **Monotonic Dispersion Tightening**: The degree coefficient of variation must tighten monotonically ($0.619 \to 0.302 \to 0.223 \to 0.172$) as microscopic gauge readings ascend to macroscopic meta-structures.
- **Sheaf Consistency & Cocycle Vanishing**: Commuting paths through the process graph base space must yield zero cocycle norm on compatible structure stalks, while structural alterations yield strictly positive cocycles.

### 1.3 Progressive Testability & Oracle Isolation
The test suite is structured to allow progressive validation across development milestones:
- Self-contained synthetic generators and reference datasets reproduce the 82,592-second Reeves County drilling log.
- Reference oracle implementations (from the verified Julia sheaf experiments and subsystem scanner archives) establish authoritative outputs.
- Test suites can execute in mock/oracle verification mode or against the native `network_engine` package as milestones land.

### 1.4 Adversarial Robustness & Negative Controls
To prevent facade testing and false confidence:
- High-noise and pathological edge cases (dead sensors at $-999.25$, stuck zero-variance indicators, $32,998\,\text{ft}\cdot\text{lbf}$ iron-roughneck connection spikes) are systematically injected.
- Scrambled-edge negative controls are evaluated alongside positive tests; invalid inputs or broken topological morphisms must deterministically trigger non-zero cocycles or explicit invariant violations.

---

## 2. Feature Inventory & Verification Mapping (Features 1 – 31)

Every feature defined in `PROJECT.md` is mapped to an authoritative verification requirement, expected input/output contract, and targeted failure modes.

| Feature ID | Feature Name | Milestone | Scope & Functional Contract | Input Contract | Expected Output Contract | Error / Boundary Handling |
|---|---|---|---|---|---|---|
| **F01** | Generalized EquationGraph | M1 | Directed acyclic computational operator graph with configurable boundary/sink ports, typed ports, and lineage tracking. | Node definitions with typed input/output ports and operator callables. | Executable DAG topological order, intermediate artifact cache, lineage trace. | Cycles raise `CyclicGraphError`; missing required port inputs raise `PortBindingError`. |
| **F02** | Invariant Check Framework | M1 | Strict pre/post-condition validation ensuring causal order, typing, and non-dangling outputs. | Target function/matrix and list of `Check` specifications. | `tuple[bool, list[CheckResult]]` recording pass/fail, condition names, and diagnostics. | Violation flags `CheckFailure`; negative tests verify rejection of corrupted inputs. |
| **F03** | 3-Layer Inbound Pipeline | M1 | Layer 1 Ingest (hold/intersect), Layer 2 Lift (raw/jet/delay with calibration standardization & SVD sign-fixed mode), Layer 3 Project. | Heterogeneous multi-channel time-series or dict of series. | `InboundNetwork` with standardized arrays, dominant SVD modes, and holdout masks. | Timestamp misalignment handled by causal intersection; zero variance handled cleanly. |
| **F04** | Four Affinity Families | M1 | Marginal NMI (Shannon identity check), Tikhonov partial correlation, State-space RBF geometry, and GF(2) persistent homology. | `InboundNetwork` node matrices ($N \times d$). | Symmetric affinity matrices $W \in [0, 1]^{K \times K}$ with zero diagonal. | Shannon identity $H(X,X)=H(X)$ verified; ill-conditioned covariance regularized by Tikhonov $\lambda$. |
| **F05** | Spectral & Island-Tolerant Assembly | M1 | kNN support, combinatorial Laplacian $L = D - W$, Fiedler normalized cut sweep, diffusion maps, and nullity-based island labeling. | Affinity matrix $W$ and context dictionary. | Laplacian $L$, Fiedler vector, partition sweep cut, and Betti-0 island count $\beta_0$. | Disconnected islands ($\beta_0 \ge 2$) fail connected-graph preconditions but pass topological island map. |
| **F06** | Synthetic Benchmark Suite | M1 | Deterministic 6-subsystem coupled synthetic generator with ground-truth clusters and independent control. | Sample count $N$, random seed, coupling strength $\alpha$. | Multi-channel dataset with known ground-truth cluster labels $C = [0, 0, 1, 1, 2, 2]$. | Deterministic output reproducibility across identical random seeds. |
| **F07** | Oilfield Sensor Ingestion & Quarantine | M2 | Automated quarantine of 12 dead ($-999.25$) and stuck (`SLBD`=0.00) channels, isolating 22 active channels into S1-S5. | 40-channel drilling log containing null sentinels and dead signals. | Exactly 22 active channels admitted; 12 dead and 1 stuck sensor quarantined in manifest. | 100% null channel flagged `DEAD_CHANNEL`; $\sigma < 10^{-6}$ over $>1,000\text{s}$ flagged `STUCK_SENSOR`. |
| **F08** | Physical Subset Networks (S1-S5) | M2 | Channel partitioning: S1 Hoisting (5), S2 Rotary (4), S3 Hydraulics (5), S4 Depth (4), S5 Telemetry (4). | 22 active channel mnemonics. | 5 disjoint subsystem groups matching engineering domain definitions. | Unrecognized mnemonics categorized as unassigned without halting pipeline. |
| **F09** | Dyadic Multi-Scale Correlation Search | M2 | Sliding window correlation across 8 dyadic scales ($1\text{s}, 2\text{s}, 4\text{s}, 8\text{s}, 16\text{s}, 32\text{s}, 64\text{s}, 128\text{s}$) across 1,672 combinations. | 22 active channels over $N$ seconds. | Scale-dependent correlation matrix $R(L)$ for each $L \in \{2^k\}_{k=0}^7$. | Evaluates exactly $209 \times 8 = 1,672$ candidate combinations. |
| **F10** | Scale-Locking Discovery & Gain Engine | M2 | Correlation gain calculation $\Delta r = \|r(L^*)\| - \|r(1\text{s})\|$, discovering locked scales. | Multi-scale correlation trajectories. | Identified peak scales $L^*$, peak coupling strength $\|r(L^*)\|$, and positive gain $\Delta r$. | Gain clamped to 0 if 1-second correlation exceeds all smoothed scales. |
| **F11** | Active Link Admittance Filtering | M2 | Thresholding $\|r^*\| \ge 0.55$ yielding exactly 52 active scale-locked links across 22 channels. | Discovered peak correlation matrix across 209 candidate pairs. | Adjacency matrix $A \in \{0, 1\}^{22 \times 22}$ with exactly 52 active edges. | Threshold configurable; default $\theta = 0.55$ strictly yields 52 edges on benchmark. |
| **F12** | 4-Level Structural Hierarchy Engine | M2 | Recursive element tracking: $L^0$ (22 ch, 52 links) $\to$ $L^1$ (52 links, 288 junc) $\to$ $L^2$ (288 junc, 3,194 loops) $\to$ $L^3$ (3,194 nodes, 71,182 meta-links). | Level $k$ graph and adjacency complex. | Level $k+1$ higher-order incidence graph and element counts. | Sparse representation via CSR matrix prevents memory explosion at $L^3$. |
| **F13** | Monotonic Degree CV Tightening | M2 | Calculation and verification of structural spread tightening ($0.619 \to 0.302 \to 0.223 \to 0.172$). | Degree sequences across $L^0, L^1, L^2, L^3$. | Degree CV sequence $\mathrm{CV}(L^k) = \sigma_k / \bar{k}$ exhibiting strict monotonic decrease. | Zero mean degree guarded against division by zero. |
| **F14** | Subsystem Involvement Trajectories $W_G(t)$ | M3 | Instantaneous and windowed normalized involvement weights for S1-S5 matching baseline distributions. | Time-series windows across active channels. | Normalized weight vector $\mathbf{W}(t) \in \Delta^4$ ($\sum W_k = 1.0$) per time step. | In zero-energy idle state, weights default to uniform $[0.2, 0.2, 0.2, 0.2, 0.2]$. |
| **F15** | Physical Bridge Ledgers | M3 | Tracking 12 cross-subset bridges: bridge weight $W_a$ vs relational stalk mismatch $\|\Delta z_a\|$. | Coupled bridge channel pairs and standardized signals. | 12-element bridge ledger recording weight $W_a(t)$ and mismatch $|\Delta z_a(t)|$. | Missing bridge channel sets bridge state to inactive. |
| **F16** | 1-Hz Rig Activity Barcode Decoder | M3 | Unsupervised decoding: Rotary Drilling (49.7%), Circulation (14.3%), Reaming (2.7%), Connection (1.0%), Tripping (32.3%). | Involvement vector $\mathbf{W}(t)$ and key drilling channels. | $1\,\text{Hz}$ Activity state barcode sequence. | Iron-roughneck torque spikes up to $32,998\,\text{ft}\cdot\text{lbf}$ classified as Connection, suppressing alarm. |
| **F17** | Structural Condition Alert Classifier | M3 | Health classification: Nominal (77.1%), Hydraulic-Rotary Break (3.5% at 720.5ft, 888.3ft), Pack-Off (10.7%), Stick-Slip (6.0%). | Bridge ledgers, pressure/torque anomalies, downhole vibration. | Continuous 4-state condition ribbon and threshold alert flags. | Debouncing over sliding 3-second buffer prevents momentary single-tick noise alerts. |
| **F18** | Microsecond Execution Benchmark | M3 | Sub-3 $\mu$s/tick execution ($\le 2.77\,\mu\text{s}$), $\le 250\,\text{ms}$ for 23h file, memory footprint $\le 236\,\text{KB}$. | Full 82,592-second dataset benchmark run. | Latency measurement, total elapsed execution time, and memory profile. | Execution time exceeding $250\,\text{ms}$ on 82k ticks triggers performance failure. |
| **F19** | Cellular Sheaf Process Stalks | M4 | Process graph as base space, nodes carrying structure graphs as stalks, operations as edges carrying structure graph maps. | Directed process graph with node stalks and edge morphisms. | Evaluated cellular sheaf complex with restriction map validation. | Incompatible stalk dimension or invalid morphism mapping raises `SheafMorphismError`. |
| **F20** | Loop-Closure & Cocycle Consistency Checks | M4 | Consistency validation across converging operation sequences; nonzero cocycle flags structural discrepancy. | Diverging and converging paths $P_A, P_B$ in process graph. | `CocycleResult(is_consistent: bool, cocycle_norm: float, discrepancy_subgraph)`. | Zero cocycle ($\|\delta\| < 10^{-6}$) on valid paths; strictly positive cocycle on perturbed stalk. |
| **F21** | Unfolding Path Barrier/Cost Scoring | M4 | Directed walk back from folded to unfolded states with barrier/cost scoring over alternate sequencing paths. | Unfolding paths and cost matrix / energy landscape. | Minimum barrier cost, optimal path selection, and path ranking. | Unreachable folded-to-unfolded target states raise `PathNotFoundError`. |
| **F22** | Toy Bead-Chain Test with Scrambled Control | M4 | Concrete test on bead-chain process graph with scrambled-edge negative control that must fail. | Bead chain configuration, operation sequences, scrambled edge control. | Native path loop closure passes ($\|\delta\|=0$); scrambled control fails ($\|\delta\| > 0$). | Assertion failure if scrambled control erroneously passes. |
| **F23** | Meta-Controller & Budget Gating | M4 | ScanBudget, coarse-to-fine gating with homology replanning logging saved evaluations, split-stability selection, consensus mapping. | Budget limit, initial coarse evaluation graph, stability parameters. | Refined consensus graph, saved evaluation count, stability score. | Exceeded budget triggers clean early termination and partial result delivery. |
| **F24** | HMAC-SHA256 Evidence Sealing & Replay | M4 | Canonical JSON serialization, payload digests, cryptographic sealing, and offline replay tool. | Graph and discovery payload, secret key. | Canonical JSON payload, SHA-256 digest, HMAC signature. | Any single-bit tampering of sealed payload fails verification. |
| **F25** | Native Desktop GUI Application Core | M5 | PyQt6/PySide6 main window, dark theme styling, dockable multi-pane layout, data loading (CSV/LAS). | Application initialization arguments, dataset paths. | Rendered main window, active docking layout, loaded dataset model. | Missing UI backend runs in headless test mode with mocked display contexts. |
| **F26** | Interactive Graph Visualization Views | M5 | Circular chord diagram with subset coloring, force-directed spring layout, interactive node/edge selection. | Adjacency matrix, subsystem labels, user selection events. | Rendered node-edge graph and chord diagram; selected element state highlights. | Empty graph renders empty state message without crashing canvas. |
| **F27** | Multi-Scale Heatmap Inspector | M5 | 2D dyadic scale vs candidate pair correlation heatmap with interactive thresholding and scale slicing. | 1,672 correlation values ($209 \times 8$), threshold slider value. | Rendered 2D heatmap matrix with dynamic threshold filtering. | Invalid pair index safely bounded; tooltip displays gain $\Delta r$. |
| **F28** | Real-Time Timeline Scrubbers & Barcodes | M5 | 23-hour synchronized timelines: $W_G(t)$ ribbons, 1-Hz activity barcodes, condition alert ribbons, bridge mismatch curves. | Decoded activity/condition arrays and bridge arrays over 82,592 ticks. | Synchronized time scrubbers and 4 parallel timeline ribbon displays. | Scrubbing outside $[0, T_{\max}]$ clamped to valid time bounds. |
| **F29** | Playback & Stepping Engine | M5 | Step forward/back, scrubbing, live playback at 1x, 5x, 20x, 100x speeds. | Play/Pause/Step events, speed multiplier commands. | Timer tick events driving synchronized viewport updates. | Rapid scrubbing debounced; playback stops gracefully at end-of-log. |
| **F30** | Full E2E Test Suite (Tiers 1-4) | M6 | Comprehensive opaque-box test suite covering all 22 parity benchmarks and edge cases. | Test suite runner invocation. | 100% pass of all Tier 1-4 test cases across all 31 features. | Zero test failures tolerated for milestone gate passage. |
| **F31** | Adversarial Coverage Hardening (Tier 5) | M6 | White-box adversarial testing, stress testing, and edge case coverage. | Fuzzed inputs, memory pressure, corrupted packets, extreme scales. | Engine robustness verification without uncaught exceptions or memory leaks. | System cleanly catches and logs all adversarial anomalies. |

---

## 3. 4-Tier Test Architecture

The E2E testing framework is structured into four ascending verification tiers, ensuring comprehensive test coverage from individual feature behavior to real-world drilling operations.

```
┌────────────────────────────────────────────────────────────────────────┐
│               Tier 4: Real-World Application Scenarios                 │
│    (Reeves County 23-Hour Log, 82,592 Ticks, Pack-Off, Bridge Breaks)  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               Tier 3: Cross-Feature Interactions & Workflows           │
│      (Ingest -> Multi-Scale -> Hierarchy -> Involvement -> Barcodes)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               Tier 2: Boundary, Limit & Adversarial Cases              │
│     (>= 5 Boundary/Corner Tests per Feature across Features 1-31)      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               Tier 1: Feature Coverage (Representative Inputs)         │
│         (>= 5 Primary Tests per Feature across Features 1-31)          │
└────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Tier 1: Feature Coverage (>= 5 Tests per Feature)
Tier 1 exercises the primary functional behavior and nominal input/output contracts for every feature in the inventory ($31 \times 5 = 155$ minimum tests):
- **EquationGraph & Invariants (F01-F02)**: DAG execution order, node dependency propagation, type-checked port interfaces, invariant validation passes, lineage recording.
- **Inbound Pipeline & Affinity (F03-F04)**: Causal intersection, SVD dominant mode extraction, MI quantile binning, Shannon identity check ($H(X,X)=H(X)$), Tikhonov partial precision, RBF distance matching, GF(2) persistent homology.
- **Spectral Assembly & Synthetic (F05-F06)**: Combinatorial Laplacian semi-definiteness ($x^T L x \ge 0$), Fiedler vector cut minimization, diffusion coordinates, Betti-0 island separation, 6-subsystem synthetic cluster recovery.
- **Ingestion & Subsets (F07-F08)**: 40-channel log quarantine of 12 null channels, stuck sensor exclusion, 22-channel partition into S1 (Hoisting), S2 (Rotary), S3 (Hydraulics), S4 (Depth), S5 (Telemetry).
- **Multi-Scale Correlation & Gain (F09-F11)**: 8 dyadic rolling windows ($1\text{s}$ to $128\text{s}$), 1,672 candidate combinations, scale-locking peak discovery, correlation gain metric calculation, threshold admittance of 52 active edges.
- **Hierarchy Complex & CV Tightening (F12-F13)**: Construction of $L^0$ (22 nodes, 52 edges), $L^1$ (52 nodes, 288 edges), $L^2$ (288 nodes, 3,194 edges), $L^3$ (3,194 nodes, 71,182 edges), verification of degree CV tightening sequence $0.619 \to 0.302 \to 0.223 \to 0.172$.
- **Involvement Trajectories & Bridges (F14-F15)**: Calculation of 5-element weight vector $\mathbf{W}(t)$, verification of 23h baseline weights ($0.28, 0.24, 0.30, 0.10, 0.08$), evaluation of 12 bridge weights and relational mismatch $|\Delta z_a|$.
- **Barcode Decoding & Alert Classification (F16-F17)**: $1\,\text{Hz}$ Activity decoding (Rotary Drilling, Circulating, Reaming, Connection, Tripping), condition classification (Nominal Green, Hydraulic Break Red, Pack-Off Purple, Stick-Slip Amber).
- **Execution Latency & Budget (F18)**: Microsecond per-tick timing ($\le 2.77\,\mu\text{s}$), full-dataset execution time ($\le 250\,\text{ms}$), memory cache bounding ($\le 236\,\text{KB}$).
- **Cellular Sheaf & Cocycle Engine (F19-F22)**: Process graph base space, structure graph stalks, edge restriction morphisms, loop-closure verification, zero cocycle on commuting paths, non-zero cocycle on perturbed paths, unfolding path cost scoring, toy bead-chain model with scrambled-edge negative control.
- **Meta-Controller & Security (F23-F24)**: ScanBudget quota management, coarse-to-fine gating with saved evaluation logging, split-stability consensus, canonical JSON serialization, HMAC-SHA256 evidence sealing and tamper detection.
- **Desktop GUI Views & Controls (F25-F29)**: Headless initialization, node-edge canvas layout, circular chord arc rendering, dyadic heatmap grid rendering, synchronized 23-hour timeline scrubbers, playback speed step controller.
- **Verification Suites & Hardening (F30-F31)**: Automated test suite runner execution, parity benchmark validation, stress testing under memory and timing limits.

### 3.2 Tier 2: Boundary & Corner Cases (>= 5 Tests per Feature)
Tier 2 evaluates extreme boundary conditions, degenerate shapes, domain limits, and negative controls ($31 \times 5 = 155$ minimum tests):
1. **Empty / Minimal Datasets**: 0-length series, 1-sample series, single-channel inputs, completely disconnected graphs ($0$ edges).
2. **Pathological Sensor Data**: $100\%$ null value channels ($-999.25$), stuck zero-variance series ($\sigma = 0.00$), extreme high-frequency noise ($\mathrm{SNR} < -20\,\text{dB}$), infinite / NaN float values.
3. **Extreme Scale Windows**: Observation window equal to dataset length ($L = N$), window larger than dataset ($L > N$), fractional scale requests.
4. **Spectral Degeneracies**: Completely disconnected islands ($K$ isolated components), fully connected complete graphs ($K_{22}$), zero-weight affinity edges.
5. **Drilling Physical Extremes**:
   - Iron-roughneck torque spike ($32,998\,\text{ft}\cdot\text{lbf}$) occurring at zero WOB and zero flow (must classify as Connection Make/Break, suppressing over-torque alarms).
   - Rapid pipe velocity ($|\mathrm{PSPD}| > 8\,\text{ft/s}$) during tripping (must classify as Tripping, preventing penetration rate errors).
   - Zero flow / pump-off during tripping (hydraulics weight $W_{G3} \to 0$, zero-division guards on bridges $B_{01}$ and $B_{02}$).
6. **Sheaf & Cocycle Perturbations**:
   - Diverging paths that do not commute (must compute exact non-zero cocycle discrepancy norm).
   - Scrambled-edge negative controls where stalk indices are permuted (must fail consistency check).
   - Disconnected stalk subgraphs and cyclic process loops.
7. **Security & Tampering**:
   - 1-bit payload modification of HMAC-sealed JSON (must fail cryptographic signature verification).
   - Invalid key rejection, replay attacks with mismatched timestamp windows.
8. **UI & Viewport Bounds**:
   - Scrubbing timestamp $t < 0$ or $t > 82,592\,\text{s}$ (must clamp cleanly without exception).
   - Zero-link graphs rendered in circular chord view (must render clean empty state).

### 3.3 Tier 3: Cross-Feature Interactions & Pipeline Integrations
Tier 3 tests end-to-end multi-module pipelines across architectural boundaries:
- **Pipeline 1: Ingestion $\to$ Quarantine $\to$ Multi-Scale Search $\to$ Active Admittance**:
  Ingests raw 40-channel log, filters 12 nulls and 1 stuck, executes 1,672 scale evaluations, applies threshold $|r^*| \ge 0.55$, and produces exactly the 52-edge $L^0$ network.
- **Pipeline 2: Admitted Graph $\to$ 4-Level Topological Expansion $\to$ Monotonic CV Verification**:
  Constructs $L^0 \to L^1 \to L^2 \to L^3$ and validates the structural spread tightening sequence ($0.619 \to 0.302 \to 0.223 \to 0.172$).
- **Pipeline 3: Multi-Scale Windowing $\to$ Subsystem Involvement $\to$ 1-Hz Barcode Decoding $\to$ False-Alarm Suppression**:
  Computes continuous $\mathbf{W}(t)$ trajectories, decodes rig activity barcodes, and verifies the iron-roughneck suppression rule.
- **Pipeline 4: Bridge Ledgers $\to$ Relational Mismatch $\to$ Condition Alert Engine**:
  Tracks all 12 physical bridges, monitors $|\Delta z_a(t)|$, and triggers Red Alerts at depths $720.5\,\text{ft}$ and $888.3\,\text{ft}$ while isolating Pack-Off purple alerts at $801.4\,\text{ft}$ and $1,243.8\,\text{ft}$.
- **Pipeline 5: Cellular Sheaf Process Graph $\to$ Morphism Stalks $\to$ Cocycle Loop Closure $\to$ Unfolding Scorer**:
  Executes full sheaf verification on protein/bead-chain models, validates path commutativity, detects topological obstructions, and ranks alternate unfolding pathways.
- **Pipeline 6: Analytical Engine $\to$ Headless GUI Viewport Binding $\to$ Timeline Scrubbing $\to$ Playback Dispatch**:
  Feeds live engine outputs into GUI controller models, simulates timeline scrubs, and verifies view synchronization across chord, heatmap, and barcode views.

### 3.4 Tier 4: Real-World Application Scenarios
Tier 4 reproduces empirical field scenarios from the Reeves County 23-hour drilling dataset (Well: REV GF STATE T7-50-41 1H, 82,592 seconds):
- **Scenario A: Nominal On-Bottom Drilling Stand (Stand 14, 128s Window)**:
  Simulates steady rotary drilling at $75\,\text{RPM}$, $18\,\text{klbf}$ WOB, $650\,\text{gpm}$ flow. Verifies scale-locked mud-motor coupling `RPM` $\leftrightarrow$ `SPP_I` at $r = 0.920$ and condition green nominal equilibrium.
- **Scenario B: Directional Slide Motor Steering (Slide Window, 32s Telemetry Lock)**:
  Simulates directional drilling with surface `SLBD` stuck at $0.00$. Verifies that multi-scale search links `SPM1`/`TFLO` to downhole `DTF` at $32\text{s}$ ($r = 0.800$), restoring directional toolface steering tracking.
- **Scenario C: Hydraulic-Rotary Bridge Break (Depth 720.5 ft & 888.3 ft)**:
  Simulates standpipe pressure drop of $1,050\,\text{psi}$ below pump law while rotary torque surges $1.85\times$ above WOB law. Verifies immediate RED ALERT trigger and Bridge B08 mismatch $|\Delta z| > 0.65$.
- **Scenario D: Cuttings-Bed Pack-Off Loading (Depth 801.4 ft & 1,243.8 ft)**:
  Simulates gradual simultaneous increase in standpipe pressure ($+420\,\text{psi}$) and torque ($+3,100\,\text{ft}\cdot\text{lbf}$) at constant flow rate. Verifies PURPLE ALERT pack-off warning prior to string stall.
- **Scenario E: Torsional Stick-Slip Resonance**:
  Simulates extreme torque oscillations ($\mathrm{std}/\mathrm{mean} = 0.52$) and lateral downhole vibration spikes ($12.5\,\text{G}$). Verifies AMBER ALERT stick-slip classification.
- **Scenario F: Pipe Connection Joint Make-Up**:
  Simulates hoist pickup, setting string in slips, zero flow, and iron roughneck makeup torque spiking to $32,998\,\text{ft}\cdot\text{lbf}$. Verifies classification as ACT-4 Connection Make/Break with zero false over-torque alarms.

---

## 4. Acceptance Parity Criteria (22 Numerical Targets)

The test suite validates compliance with the 22 authoritative numerical targets established in the Operational Technical Guide and Survey Report:

| Target # | Benchmark Metric | Reference Target Value | Acceptable Parity Tolerance | Verification Test Case |
|---|---|---|---|---|
| **P01** | Active Sensor Channels Ingested | Exactly **22 channels** | $\pm 0$ channels (exact integer match) | `test_p01_active_channel_count` |
| **P02** | Quarantined Dead Channels | Exactly **12 channels** ($-999.25$ / null sentinels) | $\pm 0$ channels | `test_p02_quarantined_dead_channels` |
| **P03** | Quarantined Stuck Sensors | Exactly **1 channel** (`SLBD` = $0.00$) | $\pm 0$ channels | `test_p03_quarantined_stuck_sensor` |
| **P04** | Multi-Scale Candidate Combinations | Exactly **1,672 evaluations** ($209 \text{ pairs} \times 8 \text{ scales}$) | $\pm 0$ evaluations | `test_p04_candidate_combinations_count` |
| **P05** | Active Scale-Locked Links Admitted | Exactly **52 links** ($|r^*| \ge 0.55$) | $\pm 0$ links | `test_p05_active_links_count` |
| **P06** | Peak Coupling: `RPM` $\leftrightarrow$ `SPP_I` | $r(1\text{s}) = 0.110$, $r(128\text{s}) = 0.920$, $\text{Gain} = +0.810$ | $r(128\text{s}) \in [0.910, 0.930]$, $\text{Gain} \ge +0.80$ | `test_p06_rpm_spp_coupling_benchmark` |
| **P07** | Peak Coupling: `SPM1` $\leftrightarrow$ `DTF` | $r(1\text{s}) = 0.039$, $r(32\text{s}) = 0.800$, $\text{Gain} = +0.761$ | $r(32\text{s}) \in [0.790, 0.810]$, $\text{Gain} \ge +0.75$ | `test_p07_spm1_dtf_coupling_benchmark` |
| **P08** | Peak Coupling: `TFLO` $\leftrightarrow$ `DTF` | $r(1\text{s}) = 0.042$, $r(32\text{s}) = 0.798$, $\text{Gain} = +0.756$ | $r(32\text{s}) \in [0.785, 0.810]$, $\text{Gain} \ge +0.75$ | `test_p08_tflo_dtf_coupling_benchmark` |
| **P09** | Peak Coupling: `SPPA` $\leftrightarrow$ `HKL_I` | $r(1\text{s}) = 0.031$, $r(32\text{s}) = 0.752$, $\text{Gain} = +0.721$ | $r(32\text{s}) \in [0.740, 0.765]$, $\text{Gain} \ge +0.70$ | `test_p09_sppa_hkli_coupling_benchmark` |
| **P10** | Peak Coupling: `HKLD` $\leftrightarrow$ `SPP_I` | $r(1\text{s}) = 0.037$, $r(32\text{s}) = 0.748$, $\text{Gain} = +0.711$ | $r(32\text{s}) \in [0.735, 0.760]$, $\text{Gain} \ge +0.70$ | `test_p10_hkld_sppi_coupling_benchmark` |
| **P11** | Peak Coupling: `TQA` $\leftrightarrow$ `SPP_I` | $r(1\text{s}) = 0.179$, $r(128\text{s}) = 0.808$, $\text{Gain} = +0.629$ | $r(128\text{s}) \in [0.795, 0.820]$, $\text{Gain} \ge +0.60$ | `test_p11_tqa_sppi_coupling_benchmark` |
| **P12** | Hierarchy Level 0 Topology | 22 elements, 52 couplings, Degree $\mathrm{CV} = 0.619$ | Nodes: 22, Edges: 52, $\mathrm{CV} \in [0.610, 0.628]$ | `test_p12_hierarchy_l0_topology` |
| **P13** | Hierarchy Level 1 Topology | 52 elements, 288 couplings, Degree $\mathrm{CV} = 0.302$ | Nodes: 52, Edges: 288, $\mathrm{CV} \in [0.295, 0.310]$ | `test_p13_hierarchy_l1_topology` |
| **P14** | Hierarchy Level 2 Topology | 288 elements, 3,194 couplings, Degree $\mathrm{CV} = 0.223$ | Nodes: 288, Edges: 3,194, $\mathrm{CV} \in [0.215, 0.230]$ | `test_p14_hierarchy_l2_topology` |
| **P15** | Hierarchy Level 3 Topology | 3,194 elements, 71,182 couplings, Degree $\mathrm{CV} = 0.172$ | Nodes: 3,194, Edges: 71,182, $\mathrm{CV} \in [0.165, 0.180]$ | `test_p15_hierarchy_l3_topology` |
| **P16** | Monotonic Degree CV Tightening | $\mathrm{CV}(L^0) > \mathrm{CV}(L^1) > \mathrm{CV}(L^2) > \mathrm{CV}(L^3)$ | Strict monotonic decrease; $\ge 70\%$ drop | `test_p16_monotonic_cv_tightening` |
| **P17** | Baseline Subsystem Weights $W_G$ | Hoist $0.28$, Rot $0.24$, Hyd $0.30$, Depth $0.10$, Tele $0.08$ | Each subset within $\pm 0.02$; $\sum W = 1.00$ | `test_p17_baseline_subsystem_weights` |
| **P18** | Rig Activity Barcode Breakdown | Drilling $49.7\%$, Circ $14.3\%$, Ream $2.7\%$, Conn $1.0\%$, Trip $32.3\%$ | Each activity state within $\pm 1.5\%$ | `test_p18_activity_barcode_breakdown` |
| **P19** | False-Alarm Connection Suppression | Iron-roughneck spike $32,998\,\text{ft}\cdot\text{lbf}$ suppressed | Zero false over-torque alarms triggered | `test_p19_false_alarm_suppression` |
| **P20** | Structural Condition Breakdown | Nominal $77.1\%$, Break $3.5\%$, Pack-Off $10.7\%$, Stick-Slip $6.0\%$ | Nominal $\ge 75.0\%$; Alert states within $\pm 1.5\%$ | `test_p20_condition_state_breakdown` |
| **P21** | Tracked Physical Bridges & Mismatches | 12 physical bridges; nominal $|\Delta z_a| \le 0.25$; Red Break $> 0.65$ | 12 bridges active; break correctly flagged | `test_p21_physical_bridge_mismatches` |
| **P22** | Execution Latency & Cache Budget | $\le 2.77\,\mu\text{s}$/tick; 23h $\le 250\,\text{ms}$; cache $\le 236\,\text{KB}$ | Peak latency $\le 2.77\,\mu\text{s}$; total $\le 250\,\text{ms}$ | `test_p22_execution_latency_budget` |

---

## 5. Test Suite Implementation Structure & Layout

The E2E test suite resides entirely within the project tree at `/home/roguegringo/teamwork_projects/network_analysis_engine/`:

```
network_analysis_engine/
├── TEST_INFRA.md               # This document (Architecture & Parity Specifications)
├── TEST_READY.md               # Readiness gate publication & milestone signoff
├── run_e2e_tests.py            # Unified executable E2E CLI test runner
└── tests/
    ├── __init__.py
    ├── conftest.py             # Pytest fixtures, test hooks & synthetic generators
    ├── fixtures/               # Reference fixtures & synthetic 23h log generator
    │   ├── __init__.py
    │   └── reeves_well_data.py # Authoritative generator reproducing Reeves Co. log
    ├── e2e/
    │   ├── __init__.py
    │   ├── test_tier1_features.py       # Tier 1: 155+ Feature coverage tests (F01-F31)
    │   ├── test_tier2_boundaries.py     # Tier 2: 155+ Boundary & corner tests (F01-F31)
    │   ├── test_tier3_interactions.py   # Tier 3: Cross-feature integration pipelines
    │   ├── test_tier4_scenarios.py      # Tier 4: Real-world drilling operational scenarios
    │   └── test_parity_benchmarks.py    # 22 Numerical acceptance parity tests (P01-P22)
    └── unit/                   # Co-located component unit tests (M1-M5)
```

---

## 6. Test Runner (`run_e2e_tests.py`) Execution Interface

The test suite provides a self-contained test runner (`run_e2e_tests.py`) that can be executed directly or through `pytest`:

```bash
# Execute entire E2E test suite across all 4 tiers and 22 parity benchmarks
python run_e2e_tests.py

# Execute specific tier
python run_e2e_tests.py --tier 1
python run_e2e_tests.py --tier 2
python run_e2e_tests.py --tier 3
python run_e2e_tests.py --tier 4
python run_e2e_tests.py --parity

# Fast diagnostic mode (exercises core invariants and sample windows)
python run_e2e_tests.py --fast

# Standard pytest invocation
/home/roguegringo/.venv/bin/pytest tests/e2e/ -v
```

### Exit Codes and Reporting
- `0`: All executed tests passed with 100% assertion parity.
- `1`: One or more test assertions failed (parity discrepancy or invariant violation).
- `2`: Configuration or environment failure (e.g. missing dependency).

Detailed test execution logs, failure diagnoses, and parity comparison tables are output to stdout and formatted for immediate automated CI consumption.
