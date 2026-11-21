# Network Analysis Engine & Desktop / WSL-Bridge GUI Suite

Modular Python relational network analysis engine and GUI suite for multi-scale structural correlation discovery, iterated line-graph involvement hierarchies ($L^0 \to L^3$), oilfield time-series & indexed telemetry diagnostics, and cellular-sheaf process-graph cocycle verification.

## Core Modules

- **`network_engine/core/`**: Immutable `EquationGraph`, typed ports, simplicial topology primitives, and algebraic invariant checks.
- **`network_engine/inbound/`**: 3-layer ingestion pipeline (`ingest` → `lift` → `project`) and oilfield sensor partitioning/quarantine (`-999.25` dead channels and zero-variance stuck gauges).
- **`network_engine/affinity/` & `network_engine/spectral/`**: Four relational affinity families (Mutual Information, Tikhonov Ridge Partial Correlation, Adaptive RBF Geometry, GF(2) Persistent Homology), graph Laplacians, diffusion maps, and spectral island partitioning.
- **`network_engine/multiscale/`**: Exhaustive dyadic observation window search (`1s`, `2s`, `4s`, `8s`, `16s`, `32s`, `64s`, `128s`), scale-locking discovery, and correlation gain metrics.
- **`network_engine/hierarchy/`**: Authentic 4-level iterated line-graph functor ($G^0 \to G^1 \to G^2 \to G^3$) with monotonic degree CV contraction and sparse `csr_matrix` $L^3$ representation.
- **`network_engine/involvement/`**: 5-subsystem involvement trajectories $W_G(t)$, 12 physical inter-subset bridge ledgers ($W_a$ vs. $|\Delta z_a|$), 1-Hz rig activity barcode decoding (with iron-roughneck spike suppression), and structural condition classification.
- **`network_engine/sheaf/` & `network_engine/meta/`**: Cellular sheaf process-graph base space with local structure-graph stalks, loop-closure cocycle consistency gates, Dijkstra unfolding barrier path scoring, `ScanBudget` quota enforcement, and HMAC-SHA256 run sealing.
- **`network_gui/`**: Native desktop GUI (`tk_desktop.py` / `main_window.py`), headless offscreen compatibility layer (`_qt_compat.py`), and HiDPI WSL ↔ Windows localhost Web Bridge (`web_bridge.py`).

## Quick Start

```bash
# Run full automated test suite (1,179 tests)
pytest tests/ -q

# Run 4-tier E2E & parity suite
python run_e2e_tests.py --all

# Launch native desktop GUI
python run_gui.py

# Launch WSL <-> Windows localhost Web GUI Bridge (http://localhost:8765)
python run_gui.py --web --port 8765
```
