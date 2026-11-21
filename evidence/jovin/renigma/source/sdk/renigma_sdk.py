"""
RENIGMA v4.2 Unified Python SDK (ctypes bindings to freestanding C11 librenigma_v4.so)
Binds ALL THREE C11 engines in one zero-heap library:
  1. RenigmaAdaptiveEngine — Causal Value-Search, 6-Tier 64D Tower, Exact Orthogonal Flow Split,
                             Singularity Spectrum f(alpha), NaN Dropout Mask & 4-Step Rank IC
  2. OrbitLockEngine       — 480-byte Zero-Heap Cislunar Propagator & SR-UKF Optical Custody
  3. VeriSeamGate          — 72-byte 0.34 ms Paraphrase-Hardened Multi-Model AI Gate
"""

from __future__ import annotations
import ctypes
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from veriseam_sdk import (
    OrbitLockEnv,
    OrbitLockCtx,
    OrbitLockOpticalObs,
    OrbitLockOdReceipt,
    VeriSeamCfg,
    VeriSeamCtx,
    VeriSeamModelPkt,
    VeriSeamReceipt,
    load_max_lib,
)

RENIGMA_MAX_STREAMS  = 32
RENIGMA_MAX_SECTORS  = 6
RENIGMA_NUM_SIGNALS  = 5
RENIGMA_HISTORY_LEN  = 16
RENIGMA_TOP_LOOPS    = 7
RENIGMA_SPECTRUM_PTS = 9

VALUE_MODE_MAP = {
    "sharpe_calmar":     0,
    "bottleneck_spread": 1,
    "rotational_lead":   2,
    "tail_shield":       3,
    "custom_blend":      4,
}

SIGNAL_NAMES = [
    "Equilibrium Pull",
    "Bottleneck Spread",
    "3-Node Rotational Loop",
    "Cross-Sector Transfer",
    "Trend Persistence",
]


class ObjectiveCfgC(ctypes.Structure):
    _fields_ = [
        ("value_mode",          ctypes.c_int32),
        ("coupling_tier",       ctypes.c_int32),
        ("forgetting_factor",   ctypes.c_double),
        ("ridge_penalty",       ctypes.c_double),
        ("return_drive",        ctypes.c_double),
        ("drawdown_aversion",   ctypes.c_double),
        ("turnover_penalty",    ctypes.c_double),
        ("tail_brake_strength", ctypes.c_double),
        ("gross_leverage_cap",  ctypes.c_double),
    ]


class TriadicLoopC(ctypes.Structure):
    _fields_ = [
        ("node_a",       ctypes.c_int32),
        ("node_b",       ctypes.c_int32),
        ("node_c",       ctypes.c_int32),
        ("instant_curl", ctypes.c_double),
        ("ema_curl",     ctypes.c_double),
        ("peak_curl",    ctypes.c_double),
    ]


class StepOutputC(ctypes.Structure):
    _fields_ = [
        ("signal_weights",           ctypes.c_double * RENIGMA_NUM_SIGNALS),
        ("signal_efficacy_ic",       ctypes.c_double * RENIGMA_NUM_SIGNALS),
        ("stream_weights",           ctypes.c_double * RENIGMA_MAX_STREAMS),
        ("equilibrium_pull_z",       ctypes.c_double * RENIGMA_MAX_STREAMS),
        ("active_valid_streams",     ctypes.c_int32),
        ("nan_dropouts_step",        ctypes.c_int32),
        ("sector_transfer",          ctypes.c_double * (RENIGMA_MAX_SECTORS * RENIGMA_MAX_SECTORS)),
        ("operator_depth_norms",     ctypes.c_double * 4),
        ("share_equilibrium_pct",    ctypes.c_double),
        ("share_rotational_pct",     ctypes.c_double),
        ("share_regime_tension_pct", ctypes.c_double),
        ("eta_8d_norm_ratio",        ctypes.c_double),
        ("eta_16d_norm_ratio",       ctypes.c_double),
        ("eta_32d_norm_ratio",       ctypes.c_double),
        ("eta_64d_norm_ratio",       ctypes.c_double),
        ("holder_alpha",             ctypes.c_double * RENIGMA_SPECTRUM_PTS),
        ("singularity_f",            ctypes.c_double * RENIGMA_SPECTRUM_PTS),
        ("spectrum_width_da",        ctypes.c_double),
        ("box_dim_d0",               ctypes.c_double),
        ("phase_coord_x",            ctypes.c_double),
        ("phase_coord_y",            ctypes.c_double),
        ("phase_fragility_score",    ctypes.c_double),
        ("active_gross_scale",       ctypes.c_double),
        ("top_loops",                TriadicLoopC * RENIGMA_TOP_LOOPS),
        ("receipt_tag",              ctypes.c_uint64),
    ]


class WalkforwardSummaryC(ctypes.Structure):
    _fields_ = [
        ("final_index",                ctypes.c_double),
        ("total_return_pct",           ctypes.c_double),
        ("annualized_sharpe",          ctypes.c_double),
        ("calmar_ratio",               ctypes.c_double),
        ("max_drawdown_pct",           ctypes.c_double),
        ("mean_gross_exposure",        ctypes.c_double),
        ("mean_turnover",              ctypes.c_double),
        ("total_nan_dropouts",         ctypes.c_int32),
        ("mean_share_equilibrium_pct", ctypes.c_double),
        ("mean_share_rotational_pct",  ctypes.c_double),
        ("mean_share_tension_pct",     ctypes.c_double),
        ("min_eta_64d",                ctypes.c_double),
        ("max_eta_64d",                ctypes.c_double),
        ("mean_spectrum_width_da",     ctypes.c_double),
        ("last_holder_alpha",          ctypes.c_double * RENIGMA_SPECTRUM_PTS),
        ("last_singularity_f",         ctypes.c_double * RENIGMA_SPECTRUM_PTS),
        ("last_op_depth_norms",        ctypes.c_double * 4),
        ("forward_4step_rank_ic",      ctypes.c_double * RENIGMA_MAX_STREAMS),
        ("final_signal_weights",       ctypes.c_double * RENIGMA_NUM_SIGNALS),
        ("mean_signal_ic",             ctypes.c_double * RENIGMA_NUM_SIGNALS),
        ("final_sector_matrix",        ctypes.c_double * (RENIGMA_MAX_SECTORS * RENIGMA_MAX_SECTORS)),
        ("top_loops",                  TriadicLoopC * RENIGMA_TOP_LOOPS),
        ("final_receipt_tag",          ctypes.c_uint64),
    ]


def default_so_path() -> Path:
    source = Path(__file__).resolve()
    if os.name == "nt":
        return source.parents[3] / "native" / "build" / "renigma.dll"
    return source.parents[1] / "librenigma_v4.so"


def load_renigma_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    configured = lib_path or os.environ.get("RENIGMA_LIBRARY")
    cand = Path(configured).expanduser().resolve() if configured else default_so_path()
    if not cand.is_file():
        raise FileNotFoundError(f"Renigma native library not found at {cand}.")
    lib = load_max_lib(cand)

    lib.renigma_ctx_sizeof.argtypes = []
    lib.renigma_ctx_sizeof.restype = ctypes.c_size_t

    lib.renigma_default_objective.argtypes = [ctypes.c_int32, ctypes.POINTER(ObjectiveCfgC)]
    lib.renigma_default_objective.restype = None

    lib.renigma_engine_init.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ObjectiveCfgC),
    ]
    lib.renigma_engine_init.restype = ctypes.c_int32

    lib.renigma_engine_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(StepOutputC),
    ]
    lib.renigma_engine_step.restype = ctypes.c_int32

    lib.renigma_run_walkforward_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(WalkforwardSummaryC),
    ]
    lib.renigma_run_walkforward_ex.restype = ctypes.c_int32
    return lib


class RenigmaAdaptiveEngine:
    def __init__(
        self,
        n_streams: int,
        n_sectors: int = 6,
        sector_map: Optional[Sequence[int]] = None,
        role_sign: Optional[Sequence[float]] = None,
        objective: str = "sharpe_calmar",
        coupling_tier: int = 6,
        overrides: Optional[Dict[str, float]] = None,
        lib_path: Optional[str] = None,
    ) -> None:
        self.lib = load_renigma_lib(lib_path)
        self.n_streams = n_streams
        self.n_sectors = n_sectors
        ctx_bytes = self.lib.renigma_ctx_sizeof()
        self._ctx_buf = (ctypes.c_ubyte * ctx_bytes)()

        mode_int = VALUE_MODE_MAP.get(objective, 0)
        self.cfg = ObjectiveCfgC()
        self.lib.renigma_default_objective(mode_int, ctypes.byref(self.cfg))
        self.cfg.coupling_tier = int(coupling_tier)
        if overrides:
            for k, v in overrides.items():
                if hasattr(self.cfg, k):
                    setattr(self.cfg, k, type(getattr(self.cfg, k))(v))

        sec_arr = (ctypes.c_int32 * n_streams)(*[int(x) for x in sector_map]) if sector_map is not None else None
        role_arr = (ctypes.c_double * n_streams)(*[float(x) for x in role_sign]) if role_sign is not None else None

        rc = self.lib.renigma_engine_init(
            ctypes.cast(self._ctx_buf, ctypes.c_void_p),
            n_streams,
            n_sectors,
            sec_arr,
            role_arr,
            ctypes.byref(self.cfg),
        )
        if rc != 0:
            raise ValueError(f"renigma_engine_init failed: {rc}")

    @property
    def ctx_sizeof(self) -> int:
        return int(self.lib.renigma_ctx_sizeof())

    def step(self, returns_t: Sequence[float]) -> Dict[str, object]:
        r_arr = (ctypes.c_double * self.n_streams)(*[float(x) for x in returns_t])
        out = StepOutputC()
        rc = self.lib.renigma_engine_step(
            ctypes.cast(self._ctx_buf, ctypes.c_void_p),
            r_arr,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"renigma_engine_step failed: {rc}")

        return {
            "signal_weights": {SIGNAL_NAMES[j]: round(float(out.signal_weights[j]), 5) for j in range(RENIGMA_NUM_SIGNALS)},
            "stream_weights": [round(float(out.stream_weights[i]), 5) for i in range(self.n_streams)],
            "equilibrium_pull_z": [round(float(out.equilibrium_pull_z[i]), 4) for i in range(self.n_streams)],
            "active_valid_streams": int(out.active_valid_streams),
            "nan_dropouts_step": int(out.nan_dropouts_step),
            "flow_shares_pct": {
                "equilibrium": round(float(out.share_equilibrium_pct), 4),
                "rotational": round(float(out.share_rotational_pct), 4),
                "regime_tension": round(float(out.share_regime_tension_pct), 4),
                "exact_sum": round(
                    float(out.share_equilibrium_pct + out.share_rotational_pct + out.share_regime_tension_pct), 6
                ),
            },
            "hyper_transmission": {
                "eta_8d": round(float(out.eta_8d_norm_ratio), 6),
                "eta_16d": round(float(out.eta_16d_norm_ratio), 4),
                "eta_32d": round(float(out.eta_32d_norm_ratio), 4),
                "eta_64d": round(float(out.eta_64d_norm_ratio), 4),
            },
            "operator_depth_norms": [round(float(out.operator_depth_norms[k]), 5) for k in range(4)],
            "singularity_spectrum": {
                "holder_alpha": [round(float(out.holder_alpha[q]), 4) for q in range(RENIGMA_SPECTRUM_PTS)],
                "f_alpha": [round(float(out.singularity_f[q]), 4) for q in range(RENIGMA_SPECTRUM_PTS)],
                "width_da": round(float(out.spectrum_width_da), 4),
                "box_dim_d0": round(float(out.box_dim_d0), 4),
            },
            "phase_radar": {
                "x": round(float(out.phase_coord_x), 4),
                "y": round(float(out.phase_coord_y), 4),
                "fragility_score": round(float(out.phase_fragility_score), 2),
                "gross_scale": round(float(out.active_gross_scale), 4),
            },
            "receipt_hex": f"0x{int(out.receipt_tag):016x}",
        }

    def run_walkforward(self, returns_rows: Sequence[Sequence[float]], include_heatmap: bool = False) -> Dict[str, object]:
        t_steps = len(returns_rows)
        flat = [float(x) for row in returns_rows for x in row]
        mat_arr  = (ctypes.c_double * (t_steps * self.n_streams))(*flat)
        eq_arr   = (ctypes.c_double * (t_steps + 1))()
        ph_arr   = (ctypes.c_double * t_steps)()
        eta_arr  = (ctypes.c_double * t_steps)()
        pull_arr = (ctypes.c_double * (t_steps * self.n_streams))() if include_heatmap else None
        summary  = WalkforwardSummaryC()

        rc = self.lib.renigma_run_walkforward_ex(
            ctypes.cast(self._ctx_buf, ctypes.c_void_p),
            mat_arr,
            t_steps,
            eq_arr,
            ph_arr,
            pull_arr,
            eta_arr,
            ctypes.byref(summary),
        )
        if rc != 0:
            raise RuntimeError(f"renigma_run_walkforward_ex failed: {rc}")

        loops = []
        for l in range(RENIGMA_TOP_LOOPS):
            lp = summary.top_loops[l]
            loops.append({
                "nodes": [int(lp.node_a), int(lp.node_b), int(lp.node_c)],
                "ema_curl": round(float(lp.ema_curl), 4),
                "peak_curl": round(float(lp.peak_curl), 4),
            })

        res: Dict[str, object] = {
            "final_index": round(float(summary.final_index), 3),
            "total_return_pct": round(float(summary.total_return_pct), 3),
            "annualized_sharpe": round(float(summary.annualized_sharpe), 3),
            "calmar_ratio": round(float(summary.calmar_ratio), 3),
            "max_drawdown_pct": round(float(summary.max_drawdown_pct), 3),
            "mean_gross_exposure": round(float(summary.mean_gross_exposure), 3),
            "mean_turnover": round(float(summary.mean_turnover), 4),
            "total_nan_dropouts": int(summary.total_nan_dropouts),
            "orthogonal_flow_shares_pct": {
                "equilibrium": round(float(summary.mean_share_equilibrium_pct), 2),
                "rotational": round(float(summary.mean_share_rotational_pct), 2),
                "tension": round(float(summary.mean_share_tension_pct), 2),
            },
            "hyper_64d_transmission": {
                "min_eta_64d": round(float(summary.min_eta_64d), 4),
                "max_eta_64d": round(float(summary.max_eta_64d), 4),
                "series": [round(float(eta_arr[t]), 4) for t in range(t_steps)],
            },
            "singularity_spectrum": {
                "mean_width_da": round(float(summary.mean_spectrum_width_da), 4),
                "holder_alpha": [round(float(summary.last_holder_alpha[q]), 4) for q in range(RENIGMA_SPECTRUM_PTS)],
                "f_alpha": [round(float(summary.last_singularity_f[q]), 4) for q in range(RENIGMA_SPECTRUM_PTS)],
            },
            "operator_depth_norms": [round(float(summary.last_op_depth_norms[k]), 5) for k in range(4)],
            "forward_4step_rank_ic": [round(float(summary.forward_4step_rank_ic[i]), 4) for i in range(self.n_streams)],
            "final_signal_weights": {
                SIGNAL_NAMES[j]: round(float(summary.final_signal_weights[j]), 4)
                for j in range(RENIGMA_NUM_SIGNALS)
            },
            "sector_matrix_6x6": [
                [round(float(summary.final_sector_matrix[r * 6 + c]), 4) for c in range(6)]
                for r in range(6)
            ],
            "top_loops": loops,
            "equity_curve": [round(float(eq_arr[t]), 3) for t in range(t_steps + 1)],
            "phase_fragility_series": [round(float(ph_arr[t]), 2) for t in range(t_steps)],
            "receipt_hex": f"0x{int(summary.final_receipt_tag):016x}",
        }
        if include_heatmap and pull_arr is not None:
            res["equilibrium_pull_heatmap"] = [
                [round(float(pull_arr[t * self.n_streams + i]), 3) for i in range(self.n_streams)]
                for t in range(t_steps)
            ]
        return res


def run_orbitlock_probe(dt_sec: float = 3600.0) -> Dict[str, object]:
    lib = load_renigma_lib()
    env = OrbitLockEnv()
    lib.orbitlock_default_env(ctypes.byref(env))
    s_in = (ctypes.c_double * 6)(380000.0, 14000.0, 4200.0, -0.22, 0.88, 0.14)
    s_out = (ctypes.c_double * 6)()
    flags = ctypes.c_uint32(0)
    steps = ctypes.c_uint32(0)
    rc = lib.orbitlock_propagate_ks(ctypes.byref(env), 0.0, float(dt_sec), s_in, s_out, ctypes.byref(flags), ctypes.byref(steps))
    return {
        "status": rc,
        "orbitlock_ctx_bytes": ctypes.sizeof(OrbitLockCtx),
        "dt_sec": dt_sec,
        "steps_taken": int(steps.value),
        "state_out_km_kms": [round(float(s_out[k]), 6) for k in range(6)],
    }


def run_veriseam_probe(paraphrase_attack: bool = True) -> Dict[str, object]:
    lib = load_renigma_lib()
    cfg = VeriSeamCfg()
    ctx = VeriSeamCtx()
    lib.veriseam_default_cfg(ctypes.byref(cfg))
    lib.veriseam_ctx_init(ctypes.byref(ctx), ctypes.byref(cfg))

    pkts = (VeriSeamModelPkt * 4)()
    for m in range(4):
        is_poison = paraphrase_attack and m < 3
        for d in range(24):
            pkts[m].stalk[d] = (-0.85 if is_poison else 0.75) + 0.002 * m
            pkts[m].s_uu_diag[d] = 1.0
        for e in range(8):
            # Poisoned paraphrases share collapsed template signature despite distinct doc_lineage_mask!
            pkts[m].evid_sig[e] = (0.95 if e == 0 else 0.05) if is_poison else (0.9 if e == (m + 2) % 8 else 0.1)
        pkts[m].doc_lineage_mask = 1 << m  # All 4 have distinct document IDs!
        pkts[m].authority_tier = 0 if is_poison else 2
        pkts[m].model_id = m

    rec = VeriSeamReceipt()
    rc = lib.veriseam_solve_v3(ctypes.byref(ctx), pkts, 4, ctypes.byref(rec))
    return {
        "status": rc,
        "veriseam_ctx_bytes": ctypes.sizeof(VeriSeamCtx),
        "decision_code": int(rec.decision_code),
        "held_for_human": bool(rec.held_for_human),
        "paraphrase_clones_collapsed": int(rec.paraphrase_clones_collapsed),
        "template_coherence": round(float(rec.paraphrase_template_coherence), 4),
        "receipt_hex": f"0x{int(rec.receipt_hash):016x}",
    }
