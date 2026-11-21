# Project: Network Analysis Engine & Native Desktop GUI Suite

## Architecture
A modular, high-performance Python-based relational network analysis engine and native cross-platform desktop GUI suite. The system ingests multidimensional time-series and indexed sensor streams, executes multi-scale relational graph discovery, tracks a 4-level structural involvement hierarchy with monotonic degree CV tightening, decodes rig activity barcodes and structural condition breaks, supports cellular-sheaf process graphs with structure stalks and cocycle consistency checks, and provides real-time interactive timeline playback and graph visualization.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Native Desktop GUI Suite                        │
│   (PyQt6 / PySide6, PyQtGraph Timeline Scrubber, Interactive Chords)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                       Network Analysis Engine                          │
│                                                                        │
│  ┌────────────────────────┐  ┌──────────────────────────────────────┐  │
│  │ 3-Layer Inbound Engine │  │ 4 Affinity Families & Spectral Maps  │  │
│  │ (Ingest, Lift, Project)│  │ (MI, Ridge Partial, RBF, GF2 Homol)  │  │
│  └───────────┬────────────┘  └──────────────────┬───────────────────┘  │
│              │                                  │                      │
│              ▼                                  ▼                      │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │     Dyadic Multi-Scale Correlation Search (1s - 128s Scales)     │  │
│  │         Scale-Locking Discovery & Correlation Gain Engine        │  │
│  └──────────────────────────────────┬───────────────────────────────┘  │
│                                     │                                  │
│                                     ▼                                  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │          4-Level Structural Hierarchy (L0 -> L1 -> L2 -> L3)     │  │
│  │           Monotonic Degree CV Tightening (0.619 -> 0.172)        │  │
│  └──────────────────────────────────┬───────────────────────────────┘  │
│                                     │                                  │
│                                     ▼                                  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Subsystem Involvement Trajectories W_G(t) & 12 Physical Bridges  │  │
│  │  1-Hz Activity Barcode Decoder & Structural Condition Alerts     │  │
│  └──────────────────────────────────┬───────────────────────────────┘  │
│                                     │                                  │
│                                     ▼                                  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Cellular Sheaf Process Stalks, Cocycle Checking & Unfolding Path │  │
│  │ Meta-Controller: Budget Gating, Split-Stability, HMAC Sealing    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Generalized EquationGraph | Directed acyclic computational operator graph with configurable boundary/sink ports, typed ports, and lineage tracking | M1 | Reference Archive (`subsystem_scanner/equation_graph`) |
| 2 | Invariant Check Framework | Strict pre/post-condition validation ensuring causal order, typing, and non-dangling outputs | M1 | Reference Archive (`subsystem_scanner`) |
| 3 | 3-Layer Inbound Pipeline | Layer 1 Ingest (hold/intersect), Layer 2 Lift (raw/jet/delay with calibration standardization & SVD sign-fixed mode), Layer 3 Project | M1 | Reference Archive (`subsystem_scanner/inbound.py`) |
| 4 | Four Affinity Families | Marginal NMI (Shannon identity check), Tikhonov partial correlation, State-space RBF geometry, and GF(2) persistent homology | M1 | Reference Archive (`subsystem_scanner/nodes.py`) |
| 5 | Spectral & Island-Tolerant Assembly | kNN support, combinatorial Laplacian, Fiedler normalized cut sweep, diffusion maps, and nullity-based island labeling | M1 | Reference Archive (`subsystem_scanner/nodes.py`) |
| 6 | Synthetic Benchmark Suite | Deterministic 6-subsystem coupled synthetic generator with ground-truth clusters and independent control | M1 | Reference Archive (`subsystem_scanner/synthetic.py`) |
| 7 | Oilfield Sensor Ingestion & Quarantine | Channel aliasing, automated quarantine of 12 dead (-999.25) and stuck (SLBD=0.00) channels, isolating 22 active channels into S1-S5 | M2 | Technical Guide p. 1 |
| 8 | Physical Subset Networks (S1-S5) | S1 Hoisting (5), S2 Rotary (4), S3 Hydraulics (5), S4 Depth (4), S5 Telemetry (4) | M2 | Technical Guide p. 1 |
| 9 | Dyadic Multi-Scale Correlation Search | Sliding window correlation across 8 dyadic scales (1s, 2s, 4s, 8s, 16s, 32s, 64s, 128s) across 1,672 candidate combinations | M2 | Technical Guide p. 1 |
| 10 | Scale-Locking Discovery & Gain Engine | Correlation gain calculation $\Delta r = \|r(L^*)\| - \|r(1\text{s})\|$, reproducing RPM<->SPP_I (+0.810), SPM1<->DTF (+0.761), etc. | M2 | Technical Guide p. 1 |
| 11 | Active Link Admittance Filtering | Thresholding $\|r^*\| \ge 0.55$ yielding exactly 52 active scale-locked links across 22 channels | M2 | Technical Guide p. 2 |
| 12 | 4-Level Structural Hierarchy Engine | Element tracking: L0 (22 channels, 52 links) -> L1 (52 links, 288 junctions) -> L2 (288 junctions, 3,194 loops) -> L3 (3,194 nodes, 71,182 meta-couplings) | M2 | Technical Guide p. 2 |
| 13 | Monotonic Degree CV Tightening | Calculation and verification of structural spread tightening ($0.619 \to 0.302 \to 0.223 \to 0.172$) | M2 | Technical Guide p. 2 |
| 14 | Subsystem Involvement Trajectories $W_G(t)$ | Instantaneous and windowed normalized involvement weights for S1-S5 matching baseline distributions | M3 | Technical Guide p. 3 |
| 15 | Physical Bridge Ledgers | Tracking 12 cross-subset bridges: bridge weight $W_a$ vs relational stalk mismatch $\|\Delta z_a\|$ | M3 | Technical Guide p. 3 |
| 16 | 1-Hz Rig Activity Barcode Decoder | Unsupervised decoding: Drilling (49.7%), Circulation (14.3%), Reaming (2.7%), Connection (1.0% suppressing 32k ft-lbf spikes), Tripping (32.3%) | M3 | Technical Guide p. 3 |
| 17 | Structural Condition Alert Classifier | Health classification: Nominal (77.1%), Hydraulic-Rotary Break (3.5% at 720.5ft & 888.3ft), Pack-Off (10.7%), Stick-Slip (6.0%) | M3 | Technical Guide p. 3 |
| 18 | Microsecond Execution Benchmark | Sub-3 $\mu$s/tick execution ($\le 2.77\ \mu\text{s}$), $\le 250\ \text{ms}$ for 23h file, memory footprint $\le 236\ \text{KB}$ | M3 | Technical Guide p. 2 |
| 19 | Cellular Sheaf Process Stalks | Process graph as base space, nodes carrying structure graphs as stalks, operations as edges carrying structure graph maps | M4 | User Follow-up Request |
| 20 | Loop-Closure & Cocycle Consistency Checks | Consistency validation across converging operation sequences; nonzero cocycle flags structural discrepancy | M4 | User Follow-up Request |
| 21 | Unfolding Path Barrier/Cost Scoring | Directed walk back from folded to unfolded states with barrier/cost scoring over alternate sequencing paths | M4 | User Follow-up Request |
| 22 | Toy Bead-Chain Test with Scrambled Control | Concrete test on bead-chain process graph with scrambled-edge negative control that must fail | M4 | User Follow-up Request |
| 23 | Meta-Controller & Budget Gating | ScanBudget, coarse-to-fine gating with homology replanning logging saved evaluations, split-stability selection, consensus mapping | M4 | Reference Archive (`subsystem_scanner/meta.py`) |
| 24 | HMAC-SHA256 Evidence Sealing & Replay | Canonical JSON serialization, payload digests, cryptographic sealing, and offline replay tool | M4 | Reference Archive (`mission_lab_v0_1/seal.py`) |
| 25 | Native Desktop GUI Application Core | PyQt6 / PySide6 main window, dark theme styling, dockable multi-pane layout, data loading (CSV/LAS) | M5 | Requirement R2 & Survey Report |
| 26 | Interactive Graph Visualization Views | Circular chord diagram with subset coloring, force-directed spring layout, interactive node/edge selection | M5 | Requirement R2 & Technical Guide p. 2 |
| 27 | Multi-Scale Heatmap Inspector | 2D dyadic scale vs candidate pair correlation heatmap with interactive thresholding and scale slicing | M5 | Requirement R2 & Technical Guide p. 1 |
| 28 | Real-Time Timeline Scrubbers & Barcodes | 23-hour synchronized timelines: $W_G(t)$ ribbons, 1-Hz activity barcodes, condition alert ribbons, bridge mismatch curves | M5 | Requirement R2 & Technical Guide p. 3 |
| 29 | Playback & Stepping Engine | Step forward/back, scrubbing, live playback at 1x, 5x, 20x, 100x speeds | M5 | Requirement R2 |
| 30 | Full E2E Test Suite (Tiers 1-4) | Comprehensive opaque-box test suite covering all 22 parity benchmarks and edge cases | M6 | Acceptance Criteria & Dual Track |
| 31 | Adversarial Coverage Hardening (Tier 5) | White-box adversarial testing, stress testing, and edge case coverage | M6 | Implementation Final Milestone Phase 2 |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Core Engine, Inbound Pipeline & Operator Graph | Generalized `EquationGraph`, `Check` framework, 3-layer inbound pipeline (`ingest`, `lift`, `project`), 4 affinity families (MI, Tikhonov partial, RBF geometry, GF2 homology), spectral/island assembly, synthetic benchmark (Features 1-6) | none | DONE (368 tests passed, Gate Approved) |
| M2 | Multi-Scale Dyadic Search & 4-Level Structural Hierarchy | Oilfield sensor partitioning (S1-S5, dead/stuck sensor filter), 8 dyadic scales (1s-128s), scale-locking discovery & correlation gain benchmarks, active link thresholding, 4-level hierarchy ($L^0 \to L^3$) with element counts & monotonic degree CV tightening (Features 7-13) | M1 | DONE (756 tests passed, Remediated Line-Graph Gate Approved) |
| M3 | Subsystem Involvement, State Barcodes & Condition Alerting | Subsystem involvement trajectories $W_G(t)$, 12 physical bridge ledgers ($W_a$ vs $\|\Delta z_a\|$), unsupervised 1-Hz activity barcode decoding, structural condition alert classification, performance benchmarks ($\le 2.77\ \mu\text{s}$/tick, $\le 236\ \text{KB}$) (Features 14-18) | M2 | DONE (36 involvement tests passed, 855 full suite passed, Gate Approved) |
| M4 | Cellular Sheaf Process Stalks, Cocycle Checking & Meta-Controller | Cellular sheaf process-graph base space with structure-graph stalks, operation edge maps, loop-closure cocycle consistency checks, unfolding path barrier/cost scoring, toy bead-chain test with scrambled-edge control, ScanBudget, coarse-to-fine replanning, split-stability, consensus, HMAC sealing (Features 19-24) | M1, M2 | DONE (73 unit tests passed, 978 full suite passed, Gate Approved) |
| M5 | Cross-Platform Native Desktop GUI Suite | PyQt6/PySide6 desktop suite, interactive circular chord & spring-embedded network views, dyadic heatmaps, synchronized 23h timeline scrubbers with dual activity/condition ribbons & bridge ledgers, stepped/real-time playback controller, CSV/LAS data loader (Features 25-29) | M2, M3 | DONE (65 unit tests, 60 challenger tests passed, Gate Approved) |
| M6 | E2E Test Pass & Adversarial Hardening | Phase 1: 100% pass of E2E Test Suite (Tiers 1-4) published by E2E Testing Track; Phase 2: White-box adversarial coverage hardening (Tier 5) (Features 30-31) | M1, M2, M3, M4, M5, TEST_READY.md | DONE (1,179 tests passed, Final Gate Approved) |

## Interface Contracts

### M1 Core Inbound & Operator Graph ↔ M2 Multi-Scale & Hierarchy
- Inbound output: `InboundNetwork(nodes: tuple[ConfiguredNode, ...], holdout_mask: np.ndarray, prior_adjacency: np.ndarray | None)`
- Node data: Each `ConfiguredNode` exposes `.data` ($N \times d$ aligned array) and `.mode_1d` ($N \times 1$ SVD dominant signal)
- Port definitions: Standardized string literals `"ensemble"`, `"affinity"`, `"laplacian"`, `"relation_map"`

### M2 Multi-Scale & Hierarchy ↔ M3 Involvement, Barcodes & Alerting
- Dyadic result dictionary: `DyadicScaleResult(pair: tuple[str, str], scale_seconds: int, r_raw: float, r_scale: float, gain: float, is_locked: bool)`
- Hierarchy levels: `HierarchyGraph(level: int, nodes: list[str], edges: list[tuple[str, str]], degrees: np.ndarray, mean_degree: float, cv_degree: float)`
- Hierarchy contract: Level 0 (22 nodes, 52 edges, CV=0.619) -> Level 1 (52 nodes, 288 edges, CV=0.302) -> Level 2 (288 nodes, 3,194 edges, CV=0.223) -> Level 3 (3,194 nodes, 71,182 edges, CV=0.172)

### M2 / M3 Involvement & States ↔ M5 Desktop GUI Suite
- Trajectory feed: `InvolvementTrajectory(timestamps: np.ndarray, weights: dict[str, np.ndarray])` where keys are `'S1_Hoisting'`, `'S2_Rotary'`, `'S3_Hydraulics'`, `'S4_Depth'`, `'S5_Telemetry'`
- Bridge feed: `BridgeLedger(timestamp: float, bridge_name: str, weight: float, mismatch: float)`
- Barcode feed: `ActivityTimeline(timestamps: np.ndarray, states: list[str])` where states are `'Rotary Drilling'`, `'Circulating'`, `'Reaming'`, `'Connection'`, `'Tripping'`
- Condition feed: `ConditionTimeline(timestamps: np.ndarray, conditions: list[str])` where conditions are `'Nominal'`, `'Hydraulic-Rotary Break'`, `'Pack-Off'`, `'Stick-Slip'`

### M1 Operator Graph ↔ M4 Cellular Sheaf Process Stalks
- Process Base Space: `ProcessGraph(states: dict[str, ProcessNode], operations: list[ProcessEdge])`
- Stalk mapping: Each `ProcessNode` contains `structure_graph: nx.Graph | AdjacencyMatrix`
- Operation map: Each `ProcessEdge` carries `morphism: dict[NodeId, NodeId]` mapping stalks
- Cocycle evaluation: `verify_loop_closure(path_a: list[str], path_b: list[str]) -> CocycleResult(is_consistent: bool, cocycle_norm: float, discrepancy_subgraph: nx.Graph | None)`
- Unfolding score: `score_unfolding_path(path: list[str], cost_matrix: np.ndarray) -> float`

## Code Layout
```
/home/roguegringo/teamwork_projects/network_analysis_engine/
├── pyproject.toml              # Project dependencies (numpy, scipy, pytest, PyQt6/PySide6, etc.)
├── README.md                   # System documentation & usage instructions
├── network_engine/             # Core Python Network Analysis Engine package
│   ├── __init__.py
│   ├── core/                   # Generalized EquationGraph, typed ports, Check invariants
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── ports.py
│   │   ├── checks.py
│   │   └── topology.py
│   ├── inbound/                # 3-Layer Inbound Ingestion Pipeline
│   │   ├── __init__.py
│   │   ├── ingest.py
│   │   ├── lift.py
│   │   ├── project.py
│   │   └── sensors.py          # S1-S5 partitioning & dead/stuck sensor quarantine
│   ├── affinity/               # 4 Relational Affinity Families
│   │   ├── __init__.py
│   │   ├── mi.py               # Normalized Mutual Information
│   │   ├── precision.py        # Tikhonov Partial Precision
│   │   ├── geometry.py         # State-Space RBF Geometry
│   │   └── homology.py         # GF(2) Persistent Homology
│   ├── spectral/               # Graph Spectral Assembly & Islands
│   │   ├── __init__.py
│   │   ├── laplacian.py
│   │   ├── cuts.py
│   │   ├── diffusion.py
│   │   └── islands.py
│   ├── multiscale/             # Dyadic Multi-Scale Correlation Search
│   │   ├── __init__.py
│   │   ├── windows.py          # 1s to 128s sliding windows
│   │   ├── search.py           # 1,672 candidate combinations & scale locking
│   │   └── gain.py             # Correlation gain engine
│   ├── hierarchy/              # 4-Level Structural Hierarchy
│   │   ├── __init__.py
│   │   ├── levels.py           # L0 -> L1 -> L2 -> L3 graph construction
│   │   └── metrics.py          # Degree distribution & CV tightening
│   ├── involvement/            # Subsystem Involvement, Barcodes & Alerting
│   │   ├── __init__.py
│   │   ├── trajectories.py     # W_G(t) calculation
│   │   ├── bridges.py          # 12 Physical bridge ledgers & mismatch
│   │   ├── barcodes.py         # 1-Hz Rig activity state decoding
│   │   └── conditions.py       # Structural condition alert classification
│   ├── sheaf/                  # Cellular Sheaf Process Stalks & Cocycle Engine
│   │   ├── __init__.py
│   │   ├── base.py             # Process graph base space
│   │   ├── stalks.py           # Structure graph stalks & operation morphisms
│   │   ├── cocycle.py          # Loop-closure & cocycle consistency checks
│   │   ├── unfolding.py        # Path barrier/cost scoring
│   │   └── bead_chain.py       # Toy bead-chain model & scrambled control
│   └── meta/                   # Meta-Controller, Budgeting & Sealing
│       ├── __init__.py
│       ├── budget.py           # ScanBudget & replanning
│       ├── stability.py        # Recursive split-stability
│       ├── consensus.py        # Stability-weighted consensus
│       └── seal.py             # HMAC-SHA256 evidence sealing
├── network_gui/                # Native Desktop GUI Suite
│   ├── __init__.py
│   ├── app.py                  # PyQt6 Application entrypoint
│   ├── main_window.py          # Main window & dockable layout
│   ├── views/                  # GUI visual components
│   │   ├── __init__.py
│   │   ├── network_view.py     # Circular chord & spring-embedded network
│   │   ├── heatmap_view.py     # Dyadic scale vs correlation heatmap
│   │   ├── timeline_view.py    # Synchronized 23h scrubber & dual barcodes
│   │   └── bridge_view.py      # Bridge ledger bar / mismatch curves
│   ├── controllers/            # Playback & state controllers
│   │   ├── __init__.py
│   │   ├── playback.py         # Step / live playback controller
│   │   └── loader.py           # CSV / LAS dataset loader & channel aliasing
│   └── styles/                 # Dark theme styling & palettes
│       └── theme.py
└── tests/                      # Automated Verification & Test Suite
    ├── __init__.py
    ├── conftest.py
    ├── test_inbound.py         # 3-Layer pipeline & sensor quarantine tests
    ├── test_affinity.py        # 4 Affinity families & Shannon check tests
    ├── test_multiscale.py      # Dyadic search & scale-locked benchmark tests
    ├── test_hierarchy.py       # L0->L3 hierarchy & monotonic CV tests
    ├── test_involvement.py     # W_G(t), activity barcodes & condition alerts
    ├── test_sheaf.py           # Process stalks, cocycle checks & bead chain
    ├── test_meta.py            # Budget replan, split-stability & HMAC seal
    ├── test_gui.py             # GUI component unit & headless launch tests
    └── test_parity.py          # 22 Numerical baseline parity tests
```
