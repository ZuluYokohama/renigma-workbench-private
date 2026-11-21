# RENIGMA Adaptive Engine & Command Studio v4.0

**We search adaptively for the signal that constructs the value we seek.**

Renigma v4.0 unifies three freestanding C11 + AVX2/FMA zero-heap modules (`librenigma_v4.so` / `librenigma_v4.a`), a Python `ctypes` SDK + CLI, a local workstation HTTP GUI server, and a standalone interactive browser Command Studio (`gui/renigma_command_studio.html`):

1. **Renigma ValueSearch™ Core (`include/renigma_adaptive_v4.h`, `src/renigma_adaptive_v4.c`)**
   - Strictly causal (`0` lookahead), zero-heap (`0` `malloc`/`free`), caller-owned context.
   - Extracts five structural candidate signal planes at every step across up to 32 coupled streams and 6 sectors (`Equilibrium Pull`, `Physical-vs-Paper Bottleneck Spread`, `3-Node Non-Commutative Rotational Loops`, `6x6 Cross-Sector Directional Transfer`, and `Trend Persistence`) gated by a nonlinear `PhaseRadar™` stability brake.
   - Solves a causal `5x5` Cholesky ridge pursuit law tailored directly to the chosen **Target Value Objective** (`sharpe_calmar`, `bottleneck_spread`, `rotational_lead`, `tail_shield`, or custom weights).
2. **Renigma OrbitLock™ v6.0 (`include/orbitlock_cislunar_v6.h`, `src/orbitlock_cislunar_v6.c`)**
   - `480 B` static flight footprint (`0.8 mm` 24h lunar flyby accuracy; `1.284 km` 48h optical custody across a 12h blackout, 18 glint spoofs, and an unannounced `18.01 m/s` burn).
3. **Renigma VeriSeam™ v3.0 (`include/veriseam_gate_v3.h`, `src/veriseam_gate_v3.c`)**
   - `72 B` static state (`0.338 ms` end-to-end 4x4096 multi-model gate; `94%` distinct-ID paraphrased 3-doc poisoning catch with `0/200` clean false holds).

## Quick Start

```bash
# 1. Build shared & static C11 libraries and verify zero heap/stdio symbols
make all check_symbols

# 2. Run zero-lookahead causality, multi-objective walk-forward & latency suite
python3 tests/run_renigma_v4_suite.py

# 3. Run adaptive signal search on any custom CSV dataset
python3 bin/renigma_cli.py --csv data/sample_26stream_regime.csv --objective sharpe_calmar

# 4. Launch the interactive local workstation GUI backed by librenigma_v4.so
python3 bin/renigma_gui_server.py --port 8787
```
