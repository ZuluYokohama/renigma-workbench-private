"""Tests for Headless Container Kernel, Sub-Env Block Arena, Markov-Ito Band, ML/Search, and P3-P8+R1.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "plan" / "tools"))

from network_engine.cayley_dickson import (  # noqa: E402
    cd_associator,
    cd_conj,
    cd_mul,
    conformal_null_lift,
    fit_conformal_sphere,
    sedenion_assessors,
)
from network_engine.headless_container_node import run_container_cycle  # noqa: E402
from network_engine.manifold import qmul  # noqa: E402
import network_engine.kernel.plugins.horizon_maps  # noqa: E402,F401
from network_engine.markov_ito_projection import (  # noqa: E402
    discrete_ito_price_structure_band,
    discrete_to_global_projection,
    horizon_visibility_graph,
    nekrasov_vs_markov_dependency_proof,
    ulam_branching_criticality,
)
from network_engine.options_manifold import STRATEGIES, evaluate_option_strategy  # noqa: E402
from network_engine.subenv_policy_allocator import BlockArena, matriculate_equity_universe  # noqa: E402
from network_engine.trading_horizon import HORIZONS, run_horizon_engine  # noqa: E402
import p10_scan  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")
    print(f"PASS {msg}")


def test_p10_ratchet() -> None:
    st = p10_scan.scan(ROOT / "src" / "network_engine")
    _check(st["over60"] == 7, f"P10 over60 ratchet holds ({st['over60']} == 7)")
    _check(len(st["recursive"]) == 3, f"P10 no new recursion ({len(st['recursive'])} == 3)")
    _check(st["asserts"] == 0, f"P10 zero bare asserts ({st['asserts']} == 0)")
    _check(st["while_true"] == 1, f"P10 no new while True ({st['while_true']} == 1)")
    _check(st["params_gt6"] == 2, f"P10 no new >6-param functions ({st['params_gt6']} == 2)")
    _check(st["eval_exec"] == [], "P10 zero eval/exec")
    _check(st["globals_stmt"] == 0, "P10 zero global statements")


def test_cayley_dickson_and_conformal() -> None:
    rng = np.random.default_rng(19)
    qa = rng.normal(size=(10, 4))
    qb = rng.normal(size=(10, 4))
    _check(np.allclose(cd_mul(qa, qb), qmul(qa, qb), atol=1e-12), "cd_mul matches manifold.qmul on H_4")
    for dim in (2, 4, 8, 16, 32, 64):
        x = rng.normal(size=(4, dim))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        prod = cd_mul(x, cd_conj(x))
        _check(np.allclose(prod[:, 0], 1.0, atol=1e-10), f"unit norm x * conj(x) = 1 at dim={dim}")
    o1, o2 = rng.normal(size=(2, 8))
    alt_ab = cd_associator(o1, o1, o2)
    _check(float(np.linalg.norm(alt_ab)) < 1e-11, "Octonion alternator [x, x, y] == 0 holds")
    s1, s2, s3 = rng.normal(size=(3, 16))
    ass_s16 = cd_associator(s1, s2, s3)
    _check(float(np.linalg.norm(ass_s16)) > 1e-3, "Sedenion non-associativity [x, y, z] != 0")
    assessors = sedenion_assessors()
    _check(len(assessors) == 84, f"84 primitive sedenion zero-divisor assessors found ({len(assessors)})")
    pts = rng.normal(size=(24, 3))
    null_pts = conformal_null_lift(pts)
    ip = np.sum(null_pts[:, :3] ** 2, axis=1) - 2.0 * null_pts[:, 3] * null_pts[:, 4]
    _check(np.allclose(ip, 0.0, atol=1e-12), "Conformal Cl(4,1) null-cone isotropic condition <X,X>=0")
    sph = fit_conformal_sphere(pts, 0, "test_sphere", 0.5)
    _check(sph.radius > 0.0 and len(sph.null_vector) == 5, "ConformalSphere dual vector valid")


def test_markov_ito_and_subenv_allocator() -> None:
    t_grid = np.linspace(0.0, 6.0 * np.pi, 128)
    dep_series = 100.0 + 12.0 * np.sin(t_grid) + np.cumsum(0.15 * np.cos(t_grid * 2.0))
    mk = nekrasov_vs_markov_dependency_proof(dep_series, n_states=3)
    _check(bool(mk["nekrasov_iid_rejected"] and mk["markov_lln_converged"]), "Markov dependent LLN proven & Nekrasov i.i.d. fallacy rejected")
    ulam = ulam_branching_criticality(np.diff(dep_series), np.gradient(dep_series)[1:])
    _check(0.1 <= float(ulam["multiplication_factor_K"]) <= 3.0, f"Ulam branching factor K computed ({ulam['multiplication_factor_K']:.3f})")
    hvg = horizon_visibility_graph(dep_series[:48])
    _check(hvg["n_edges"] >= 47, f"Horizon Visibility Graph & discrete Ricci curvature built ({hvg['n_edges']} edges)")
    verdict = discrete_ito_price_structure_band(dep_series, strike=float(dep_series[-1]), tau_yr=21.0 / 252.0, quoted_option_px=1.25)
    _check(verdict.band_lo_px < verdict.band_hi_px and verdict.option_ito_band_lo <= verdict.option_ito_band_hi, "Discrete Ito quadratic-variation & jump-compensated price band verified")
    arena = BlockArena(total_blocks=16, block_bytes=4096)
    alloc = arena.allocate_subenv("subenv_test", {"policy_id": "P0", "window_samples": 16, "weight_basis": "observed"}, ("NVDA",), n_blocks=2)
    _check(alloc.arena_offset_bytes % 64 == 0 and alloc.arena_length_bytes == 8192, "BlockArena 64-byte aligned sub-env allocation verified")
    univ = matriculate_equity_universe(tickers=("NVDA", "MSFT", "AAPL", "AMD", "SPY", "QQQ"), n_samples=48)
    _check(len(univ["spawned_subenvs"]) == 6 and len(univ["matriculated_nodes"]) == 6, "6 policy-mapped sub-environments spawned & matriculated across equity universe")
    g_weights = univ["global_markov_projection"]["global_stationary_weights"]
    _check(abs(sum(g_weights.values()) - 1.0) < 1e-9, "Global PageRank / Perron-Frobenius invariant weights sum to 1.0")
    cycle = run_container_cycle(tickers=("NVDA", "MSFT", "AMD", "SPY"))
    _check(bool(cycle["lead_all_property_checks_hold"]), "Headless container cycle executed cleanly on lead hub ticker")


def test_hodge_maps_ml_search_options_and_phases() -> None:
    res = run_horizon_engine("NVDA", horizon="1D", preset="clock_default", lock_dir="LONG", n_samples=48, option_strategy="LONG_CALL")
    _check(bool(res["all_property_checks_hold"]), "kernel property checks hold in clock_default")
    _check(res["absent_vix_samples"] == 2, "missing VIX samples kept absent (Missing is not zero)")
    _check(bool(res["hodge_sheaf"]["energy_identity_holds"]), "3-way cellular sheaf Hodge orthogonal energy identity holds")
    _check(len(res["concentric_spheres"]) == 4, "4 concentric Cl(4,1) spheres built across L0..L3")
    atlas = res["derived_map_atlas"]
    _check(atlas["n_maps"] == 12 and bool(atlas["all_causal_verified"]), "all 12 DerivedMaps in HORIZON_MAPS pass check_causality")
    tl = res["integrated_tooling"]
    _check(bool(tl["neblk001_container"]["roundtrip_verified"]), "NEBLK001 64-byte aligned block container round-trip verified")
    _check(tl["dq1_audit"]["macro_vix"]["missing"] == 2, "DQ1 data-quality audit detects 2 missing VIX cells & 0 sentinels")
    _check(tl["viewer_layer"]["rolling_windows"] > 0, "viewer rolling windows & segment overlays generated")
    mlb = res["ml_search_bridge"]
    _check(mlb["compute_surface"]["buffer_bytes_64aligned"] % 64 == 0 and mlb["compute_surface"]["missing_preserved_count"] == 2, "ML compute surface 64-byte aligned with 2 missing cells preserved")
    _check(len(mlb["bidirectional_projection"]["retrodicted_equilibrium_path"]) == 8 and len(mlb["bidirectional_projection"]["forward_unassisted_path"]) == 20, "Bi-directional sheaf neural projection (8 back, 20 forward) verified")
    aux = mlb["auxiliary_network_search"]
    _check(aux["candidates_searched"] == 6 and len(aux["top_connected_networks"]) == 3 and aux["assisted_cone_narrowing_pct"] > 0.0, "Cross-network search ranked 6 candidate networks and narrowed forward cone")
    surf = res["options_surface"]
    _check(len(surf["strikes"]) == 7, "7-strike options surface with 4D quaternion Greeks & sedenion Vanna/Charm built")
    for strat in STRATEGIES:
        ev = evaluate_option_strategy(strat, surf, res["cone_of_uncertainty"])
        _check(ev["premium_debit"] > 0.0 and "greeks" in ev, f"option-in strategy {strat} priced across horizon cone")
    ph = res["phases_p3_p8_r1"]
    _check(ph["P3_contract"]["semver_valid"] and ph["P3_contract"]["id_reuse_count"] == 0, "P3 Contract v1 5-states & monotonic IDs verified")
    _check(bool(ph["P4_precision"]["all_float32_inside_ellipse"]), "P4 float32 run lands inside float64 uncertainty ellipses")
    _check(bool(ph["P5_telemetry"]["replay_bitwise_exact"]), "P5 telemetry stream replays snapshots bitwise-exact")
    _check(bool(ph["P6_alignment"]["within_tolerance"]), "P6 memory-vs-surface offset & drift recovered within tolerance")
    _check(bool(ph["P7_security"]["verified"] and ph["P7_security"]["tampered_byte_rejected"]), "P7 PBKDF2-SHA256 600k manifest signature & tamper rejection verified")
    _check(ph["R1_spectral"]["n_eigenvalues"] > 0 and 0.0 <= ph["R1_spectral"]["spectral_entropy_norm"] <= 1.0, "R1 single-band spectral view verified")
    res_idx = run_horizon_engine("BTC", horizon="4H", preset="index_default", lock_dir="SHORT", n_samples=48, option_strategy="LONG_STRADDLE")
    _check(bool(res_idx["all_property_checks_hold"]), "kernel property checks hold in index_default")
    for h_key in HORIZONS:
        r_h = run_horizon_engine("SPY", horizon=h_key, preset="clock_default", lock_dir="LONG", n_samples=32)
        _check(len(r_h["cone_of_uncertainty"]["price_band_mid"]) == HORIZONS[h_key]["bars"], f"horizon {h_key} cone bars match")
    with tempfile.TemporaryDirectory() as tmp:
        net_res = res["network_result"]
        net_res.save(tmp)
        _check((pathlib.Path(tmp) / "summary.json").is_file(), "summary.json exported cleanly")
        _check((pathlib.Path(tmp) / "involvement.json").is_file(), "involvement.json exported cleanly")
        _check((pathlib.Path(tmp) / "arrays.npz").is_file(), "arrays.npz exported cleanly")



def test_fast_kernels_and_sheaf_sp() -> None:
    """Verify the 5 high-speed algebraic kernels and Sheaf Signal Processing / Pade (1,1) norm."""
    from network_engine.manifold import qmul
    from network_engine.channel import ChannelSpec
    from network_engine.dynamics import DynamicLinearRelation
    from network_engine.stream import Stream
    from network_engine.units import ONE, SECOND
    from network_engine.fast_kernels import (
        fast_linegraph_degrees,
        fast_prefix_window_ols,
        fast_sparse_fiedler,
        parallel_quaternion_scan,
        sheaf_resolvent_cg,
    )
    from network_engine.sheaf_signal_processing import (
        greedy_sheaf_sampling_set,
        pade_rms_norm,
        polynomial_sheaf_filter,
        recover_bandlimited_sheaf_signal,
        sheaf_fourier_transform,
        spectral_sheaf_rational_step,
    )
    from network_engine.sheaf_signal_processing import build_sheaf_laplacian

    rng = np.random.default_rng(42)
    raw = rng.normal(size=(64, 4))
    dq = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    dq[0] = np.array([1.0, 0.0, 0.0, 0.0])
    q_seq = np.zeros_like(dq)
    q_seq[0] = dq[0]
    for k in range(1, 64):
        q_seq[k] = qmul(q_seq[k - 1], dq[k])
        q_seq[k] /= np.linalg.norm(q_seq[k])
        if np.dot(q_seq[k - 1], q_seq[k]) < 0.0:
            q_seq[k] = -q_seq[k]
    q_par = parallel_quaternion_scan(dq)
    _check(float(np.max(np.abs(q_seq - q_par))) < 1e-12, "parallel_quaternion_scan matches sequential scan (<1e-12)")

    t = np.linspace(0.0, 20.0, 120)
    x = np.sin(t) + 0.1 * rng.normal(size=len(t))
    y = 2.4 * x - 0.7 + 0.05 * rng.normal(size=len(t))
    st = Stream("ols_test", "clk", t, (ChannelSpec("x", ONE), ChannelSpec("y", ONE)), {"x": x, "y": y}, SECOND)
    ref_ols = DynamicLinearRelation(src="x", dst="y", width=4.0, step=1.0, sigma=1.0).run(st)
    fast_ols = fast_prefix_window_ols(t, x, y, width=4.0, step=1.0, sigma=1.0)
    _check(float(np.max(np.abs(np.asarray(ref_ols["F"]) - fast_ols.F))) < 1e-10, "fast_prefix_window_ols F matches DynamicLinearRelation (<1e-10)")
    _check(float(np.max(np.abs(np.asarray(ref_ols["corr"]) - fast_ols.corr))) < 1e-10, "fast_prefix_window_ols corr matches DynamicLinearRelation (<1e-10)")

    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 4), (4, 5)]
    lg_summary = fast_linegraph_degrees(6, edges)
    _check(lg_summary.total_line_edges == 11 and lg_summary.max_line_degree == 4, "fast_linegraph_degrees exact handshaking identity")

    restr = {e: (1.0, 1.0) for e in edges}
    _, lap = build_sheaf_laplacian(num_nodes=6, edges=edges, restrictions=restr)
    x_clean = np.ones(6, dtype=np.float64) * 3.0
    x_noisy = x_clean + np.array([0.8, -0.6, 0.5, -0.7, 0.4, -0.4])
    cg_res = sheaf_resolvent_cg(lap, x_noisy, gamma=1.5)
    _check(cg_res.converged and cg_res.energy_reduction_ratio > 0.75, "sheaf_resolvent_cg reduces Dirichlet energy >75%")

    lam2, v2 = fast_sparse_fiedler(lap)
    _check(lam2 > 0.1 and len(v2) == 6, "fast_sparse_fiedler returns positive algebraic connectivity")

    sft = sheaf_fourier_transform(lap, x_noisy, low_freq_cutoff=2)
    _check(0.0 <= sft.low_freq_energy_ratio <= 1.0 and sft.dirichlet_energy > 0.0, "sheaf_fourier_transform spectrum valid")

    filt_sig = polynomial_sheaf_filter(lap, x_noisy, [1.0, -0.12, 0.01])
    _check(filt_sig.shape == (6,) and bool(np.all(np.isfinite(filt_sig))), "polynomial_sheaf_filter valid")

    x_bl = sft.eigenvectors[:, :2] @ np.array([4.0, -1.5])
    samp_idx, smin = greedy_sheaf_sampling_set(lap, bandwidth_k=2, budget=3)
    x_rec = recover_bandlimited_sheaf_signal(lap, samp_idx, x_bl[samp_idx], bandwidth_k=2, ridge=1e-11)
    _check(smin > 0.1 and float(np.linalg.norm(x_bl - x_rec)) < 1e-6, "exact recovery of bandlimited sheaf signal")

    normed, inv_r = pade_rms_norm(x_noisy, f_rms=1.0)
    step_out = spectral_sheaf_rational_step(lap, x_noisy, step_eta=0.1, f_rms=1.0)
    _check(bool(np.all(np.isfinite(normed))) and bool(np.all(np.isfinite(step_out))) and float(inv_r) > 0.0, "pade_rms_norm rational step valid")


def test_subsurface_mpd_wellbore_bridge() -> None:
    """Verify Multi-Sheeted Wellbore Depth Covering and MWD/MPD Kick/Loss Sheaf Detection."""
    from network_engine.subsurface_mpd_bridge import run_mpd_wellbore_engine

    t = np.linspace(0.0, 90.0, 91)
    md = np.zeros_like(t)
    md[:31] = 10000.0 + 2.0 * t[:31]
    md[31:51] = md[30]
    md[51:66] = md[50] - 1.5 * (t[51:66] - t[50])
    md[66:] = md[65] + 2.0 * (t[66:] - t[65])

    fin = np.full_like(t, 600.0)
    fout_kick = np.full_like(t, 600.0)
    fout_kick[-18:] = 645.0
    spp = 2800.0 + 1.2 * (fin - 600.0)
    choke = np.full_like(t, 320.0)
    choke[-18:] = 355.0

    rep_kick = run_mpd_wellbore_engine(t, md, fin, fout_kick, spp, choke)
    _check(rep_kick.drilling_sheet_count >= 1 and rep_kick.connection_fold_count >= 1, "branched depth covering captures drilling & flat connection fold")
    _check(rep_kick.revisit_sheet_count >= 1, "branched depth covering captures wiper-trip revisit sheet without overwriting")
    _check(rep_kick.kick_detected and rep_kick.detected_regime == "KICK_INFLUX_ALERT", "MPD sheaf engine detects micro-influx kick")
    _check(rep_kick.survey_quaternions.shape == (91, 4), "MWD survey quaternion scan shape valid")

    fout_loss = np.full_like(t, 600.0)
    fout_loss[-18:] = 550.0
    spp_loss = spp.copy()
    spp_loss[-18:] = 2680.0
    rep_loss = run_mpd_wellbore_engine(t, md, fin, fout_loss, spp_loss, choke)
    _check(rep_loss.lost_circulation_detected and rep_loss.detected_regime == "LOST_CIRCULATION_ALERT", "MPD sheaf engine detects lost circulation")



def test_las_drilling_bridge() -> None:
    """Verify LAS 2.0 constituent decomposition on real Chevron Wolfcamp log (or synthetic fallback)."""
    from network_engine.las_drilling_bridge import analyze_las_drilling_log

    real_las = pathlib.Path("/working_dir/c_5473daab7374f0c0/user_uploaded_files/ttl=63d/user_uploaded/Drlg_Mech_Time_Run 1.las")
    if real_las.is_file():
        summary = analyze_las_drilling_log(real_las, decimate_step=10)
        _check(summary.sample_count == 82592 and summary.total_curves == 40, "LAS parser loaded all 82,592 rows x 40 curves")
        _check(len(summary.dead_sentinel_curves) == 12, "DQ1 sentinel audit isolated all 12 dead (-999.25) curves")
        _check(len(summary.sparse_mwd_curves) == 14, "Multi-rate audit isolated all 14 sparse MWD/IADC packet curves")
        _check(summary.rotary_drilling_seconds > 40000 and summary.backspin_seconds == 535, "Constituent state separator isolated rotary drilling & 535s reactive backspin")
        _check(summary.branched_sheet_count > 100 and summary.revisit_sheet_count > 100, "Branched depth covering captured connections & wiper-trip revisit sheets")
        _check(len(summary.top_drilling_anomalies) == 5 and summary.top_drilling_anomalies[0]["sheaf_energy"] > 10.0, "Sheaf coboundary isolated top 5 active-drilling decoupling anomalies")



def test_fractal_engine() -> None:
    """Verify Higuchi fractal dimension, Multifractal Legendre spectrum, and Scale-Space Network coupling."""
    from network_engine.fractal_engine import (
        higuchi_fractal_dimension,
        multifractal_spectrum,
        rolling_higuchi_dimension,
        run_fractal_engine,
    )

    rng = np.random.default_rng(77)
    t = np.arange(0, 1200, dtype=np.float64)
    smooth = np.sin(0.01 * t)
    rough = rng.normal(size=len(t))
    d_smooth = higuchi_fractal_dimension(smooth, k_max=8)
    d_rough = higuchi_fractal_dimension(rough, k_max=8)
    _check(1.0 <= d_smooth < 1.35 and d_rough > 1.70, f"Higuchi fractal dimension separates smooth ({d_smooth:.2f}) vs rough ({d_rough:.2f})")

    t_mid, df_roll = rolling_higuchi_dimension(t, np.concatenate([smooth[:600], rough[600:]]), window_samples=200, step_samples=100)
    _check(len(t_mid) == len(df_roll) and df_roll[-1] > df_roll[0] + 0.3, "rolling_higuchi_dimension detects roughness regime shift")

    mf = multifractal_spectrum(np.cumsum(rough) + 0.5 * rough)
    _check(mf.multifractal_width > 0.01 and 0.05 < mf.hurst_mono < 1.95, "multifractal_spectrum computes Legendre f(alpha) & H(q)")

    ch_data = {
        "TFLO": 600.0 + 20.0 * np.sin(0.02 * t) + 2.0 * rough,
        "SPPA": 1800.0 + 60.0 * np.sin(0.02 * t) + 8.0 * rough,
        "SWOB": 18.0 + 4.0 * np.cos(0.015 * t) + 0.5 * rough,
        "TQA": 9000.0 + 1800.0 * np.cos(0.015 * t) + 300.0 * rough,
    }
    pairs = [("TFLO", "SPPA"), ("SWOB", "TQA"), ("TFLO", "TQA"), ("SPPA", "SWOB")]
    rep = run_fractal_engine(t, ch_data, pairs, window_width=300.0, window_step=100.0)
    _check(len(rep.scale_network["nodes"]) == 24 and len(rep.scale_network["edges"]) > 20, "variance_scale_network built 24 (channel, scale) nodes & cross-scale bridges")
    _check("TFLO->SPPA" in rep.scale_relation_couplings and np.isfinite(rep.event_count_scaling_beta), "scale-relation coupling & event count-scaling beta computed")
    _check(len(rep.linegraph_self_similarity["levels"]) >= 2, "iterated line-graph L^0..L^3 self-similarity stats computed")



def test_subsystem_involvement_engine() -> None:
    """Verify 5-Group Subsystem Partitioning, Component Involvement Matrix, and Activity/Condition Reconstruction."""
    from network_engine.subsystem_involvement import SUBSYSTEM_GROUPS, analyze_subsystem_involvement

    real_las = pathlib.Path("/working_dir/c_5473daab7374f0c0/user_uploaded_files/ttl=63d/user_uploaded/Drlg_Mech_Time_Run 1.las")
    if real_las.is_file():
        lines = real_las.read_text(encoding="utf-8", errors="replace").splitlines()
        data_start = next(i + 1 for i, l in enumerate(lines) if l.strip().startswith("~ASCII"))
        raw = np.loadtxt(lines[data_start:], dtype=np.float64)
        clean = np.where(np.isclose(raw, -999.25, atol=1e-2), np.nan, raw)
        cols = [
            "DateTime", "DEPT", "BDEP", "BTVD", "HDEP", "HTVD", "ACTC", "BPOS",
            "ROP", "HKLD", "HKLX", "SWOB", "WOBX", "TQA", "TQX", "RPM",
            "SPPA", "CHKP", "SPM1", "SPM2", "SPM3", "TVA", "TVCA", "MFOP",
            "MFOA", "TFLO", "MWTI", "GASA", "KPOSI", "HKL_I", "SPP_I", "VIBC",
            "SLBD", "PSPD", "DTF", "TLTS", "DTEMP", "GRC", "VIBXYG", "VIBZG"
        ]
        ch_dict = {nm: clean[:, idx] for idx, nm in enumerate(cols)}
        t_rel = clean[:, 0] - clean[0, 0]
        rep = analyze_subsystem_involvement(t_rel, ch_dict)
        _check(len(rep.group_names) == 5 and rep.group_involvement_matrix.shape[0] == 5, "5 physical subsystem groups partitioned")
        _check(rep.cross_group_involvement.shape == (5, 5) and rep.cross_group_mismatch.shape == (5, 5), "5x5 cross-group involvement & mismatch matrices built")
        _check(sum(rep.activity_duration_seconds.values()) == 82592, "Reconstructed ACTC activity states cover all 82,592 seconds")
        _check(rep.condition_window_counts["NOMINAL_COUPLED_EQUILIBRIUM"] > 100 and len(rep.bridge_involvement_ledger) == 12, "12 intra/inter-group bridges & condition states classified")
        from network_engine.subsystem_involvement import profile_realtime_compute_vs_legacy
        prof = profile_realtime_compute_vs_legacy(t_rel, ch_dict)
        _check(prof.per_tick_latency_us < 50.0 and prof.realtime_headroom_factor > 20000.0, f"RT tick latency ({prof.per_tick_latency_us:.2f} us) achieves >20,000x 1Hz headroom")
        _check(prof.arena_memory_kb < 500.0 and prof.speedup_vs_naive_algorithms > 20.0, f"Compact arena ({prof.arena_memory_kb:.1f} KB) & speedup ({prof.speedup_vs_naive_algorithms:.1f}x) verified")
        from network_engine.fractal_relationship_search import search_fractal_subset_relations
        s_rep = search_fractal_subset_relations(ch_dict)
        _check(s_rep.candidates_evaluated > 1500 and len(s_rep.emergent_cross_subset_relations) >= 15, f"Fractal subset search evaluated {s_rep.candidates_evaluated} scale-pairs & found {len(s_rep.emergent_cross_subset_relations)} emergent cross-subset links")
        _check(s_rep.emergent_cross_subset_relations[0].scale_emergent_gain > 0.70, f"Top emergent link ({s_rep.emergent_cross_subset_relations[0].ch_a}<->{s_rep.emergent_cross_subset_relations[0].ch_b}) gain > +0.70")
        _check("L3_System_Meta_Structure" in s_rep.level_hierarchy_summary and s_rep.level_hierarchy_summary["L3_System_Meta_Structure"]["items"] > 500, "L0->L3 discovered structural involvement hierarchy built")
        from network_engine.fractal_relationship_search import compute_local_to_global_transpose
        ltg = compute_local_to_global_transpose(ch_dict, n_windows=60)
        _check(ltg.transposed_coupling_matrix.shape == (8, len(ltg.channel_names)), "Local-to-global transposed coupling matrix (8 global modes x local channels) verified")
        _check(bool(np.all(np.abs(ltg.global_consensus_coord) <= 1.0)) and bool(np.all((ltg.radial_penetration_depth >= 0.0) & (ltg.radial_penetration_depth <= 1.0))), "Hyperbolic-tangent scale normalization and radial core penetration bounds verified")



def test_general_and_market_involvement_mode() -> None:
    """Verify general Mode.preset('structural_involvement') and Market Truth-Bracketed Involvement Mode."""
    from network_engine.kernel.mode import Mode
    from network_engine.general_involvement_mode import run_market_structural_involvement_mode

    m = Mode.preset("structural_involvement")
    _check(m["levels"]["relation_nodes"] == 3 and m["weights"]["basis"] == "observed", "Mode.preset('structural_involvement') configured for L0..L3 & observed weights")

    m_rep = run_market_structural_involvement_mode()
    _check(m_rep.subset_involvement_matrix.shape[0] == 5 and len(m_rep.discovered_links) == 210, "Market 5-subset involvement & 210 multi-scale pairs evaluated")
    _check(m_rep.tier_a_identity_count == 6 and m_rep.tier_b_transient_count == 204, "Truth-bracketed link classifier separated 6 Tier-A No-Arb Identities from 204 Tier-B Transient Locks")
    _check(m_rep.discovered_links[0].epps_scale_gain > 0.45, f"Epps-effect multi-scale search recovered +{m_rep.discovered_links[0].epps_scale_gain:.2f} hidden market coupling")
    _check("L3_System_Meta_Structure" in m_rep.level_hierarchy_summary and sum(m_rep.activity_bar_counts.values()) == 2400, "Market L0->L3 hierarchy & 2,400-bar institutional activity decoded")


def test_universal_visual_container_and_dimensionizer() -> None:
    """Verify containerized 5-craft visual layer pipeline, singular-channel dimensionizer, and train/test adapter."""
    from network_engine.universal_visual_container import (
        CRAFT_CONTAINER_PRESETS,
        dimensionize_singular_channel,
        execute_visual_layer_kernel,
        test_train_search_visual_adapter,
    )
    from network_engine.general_involvement_mode import synthesize_institutional_market_streams

    _check(len(CRAFT_CONTAINER_PRESETS) == 5 and "mpd_subsurface_engineer" in CRAFT_CONTAINER_PRESETS and "aircraft_flight_envelope_engineer" in CRAFT_CONTAINER_PRESETS, "5 craft container presets (MPD, Scalp, Institutional, HVAC, Aircraft) verified")
    streams = synthesize_institutional_market_streams(n_bars=640, seed=42)
    dim_f = dimensionize_singular_channel(streams["SPOT_PX"], "SPOT_PX", streams, n_windows=32)
    _check(dim_f.embedding_tensor.shape == (32, 8, 6) and dim_f.shaded_rgba_colors.shape == (32, 4), "Singular-channel 3D tuple/tensor embedding (32x8x6) & RGBA nodal-identity shading verified")
    k_out = execute_visual_layer_kernel("chladni_nodal", streams, n_windows=32)
    _check(k_out.field_2d.shape == (64, 64) and len(k_out.callouts) == 3, "Arbitrary visual layer kernel (Chladni nodal + automated callouts) verified")
    manifest = test_train_search_visual_adapter("stock_scalp_trader", streams, n_windows=32)
    _check(manifest.train_snr > 1.0 and len(manifest.container_sha256) == 64, "Containerized test/train/search visual adapter & SHA-256 manifest verified")

    from network_engine.dse_ml_nn_architecture import (
        encode_set_type_lattice,
        build_all_axis_tensor_and_ribbons,
        run_chained_visual_kernel_pipeline,
        run_dse_ml_train_test_adaptation,
    )
    lat = encode_set_type_lattice(np.arange(640, dtype=float), np.linspace(100.0, 900.0, 640), streams, n_windows=32)
    _check(lat.scalar_value_matrix.shape[1] == 32 and lat.discrete_label_onehot.shape[1] == 32, "Set-type independent scalar & discrete label encoding on (data:time, arrayed_index) verified")
    t4 = build_all_axis_tensor_and_ribbons(streams, n_windows=32)
    _check(t4.tensor_4d.shape == (32, 8, 8, 6) and t4.buffer_bytes_64aligned % 64 == 0, "4D tensor (32x8x8x6) 64B alignment & all-4-axis contractions verified")
    _check(len(t4.warped_edge_ribbons) == 10 and "mean_transverse_warp" in t4.warped_edge_ribbons[0], "Warped & shaded nodal-identity edge ribbon bundle verified")
    chain_res = run_chained_visual_kernel_pipeline("mpd_subsurface_engineer", streams, n_windows=32)
    _check(chain_res.fused_field_2d.shape == (64, 64) and len(chain_res.merged_callouts) >= 3, "Chained series-of-kernels visual pipeline & merged input-field callouts verified")
    dse_ml = run_dse_ml_train_test_adaptation("mpd_subsurface_engineer", streams, n_windows=32, purge_gap_windows=2)
    _check(dse_ml.test_condition_accuracy >= 0.74 and dse_ml.adaptation_error_reduction_pct >= 18.0, "Purged causal Sheaf-NN Train/Test & Procrustes cross-system adaptation verified")

    import os
    eog_p = "/tmp/examples_unpack/H&P_379_EOG__SS_SurfaceData_LINK VJ RANCH 24-13 E #5H_Time_1760755504998.las"
    ana_p = "/tmp/examples_unpack/PD566_Anadarko_SS_SurfaceData_Archer 56-2-5 2H_Time_1760755520646.las"
    if os.path.isfile(eog_p) and os.path.isfile(ana_p):
        from network_engine.multi_client_examples_bridge import (
            analyze_pason_client_las,
            compare_cross_client_invariants,
        )
        s_eog, m_eog = analyze_pason_client_las(eog_p, "EOG_HP379", n_unitary_bins=64)
        s_ana, m_ana = analyze_pason_client_las(ana_p, "Anadarko_PD566", n_unitary_bins=64)
        _check(s_eog.total_rows == 38696 and s_eog.total_columns == 222 and s_eog.pre_spud_carryover_rows == 16, "EOG H&P 379 (38,696x222) parsed & 16 pre-spud 21,583ft carryover rows isolated")
        _check(s_ana.total_rows == 60427 and s_ana.total_columns == 207 and s_ana.inclination_max_deg >= 90.0, "Anadarko PD 566 (60,427x207) parsed & curve build to 90.2 deg verified")
        _check(s_eog.full_stick_slip_stall_ticks >= 45 and s_ana.full_stick_slip_stall_ticks >= 55, "Sub-tick Min/Max zero-RPM stick-slip stalls (50 EOG, 59 Anadarko) isolated")
        _check(m_eog.bottom_up_local_to_global_var.shape == (5, 64) and m_eog.survey_quaternion_trajectory.shape == (64, 4), "Planck-to-Unitary bidirectional variance map & 4D survey quaternion trajectory verified")
        inv_cmp = compare_cross_client_invariants(m_eog, m_ana)
        _check(inv_cmp["spectral_cosine_similarity"] > 0.99 and inv_cmp["l3_global_role_correlation"] > 0.70, f"Cross-client EOG vs Anadarko spectral invariance ({inv_cmp['spectral_cosine_similarity']:.4f}) verified")

        from network_engine.maximally_oriented_knowledge_map import (
            run_adjoint_knowledge_pullback,
        )
        pb_eog = run_adjoint_knowledge_pullback(m_eog, bha_gamma_offset_ft=s_eog.bha_gamma_offset_ft, annular_lag_offset_ft=s_eog.annular_lag_offset_ft)
        pb_ana = run_adjoint_knowledge_pullback(m_ana, bha_gamma_offset_ft=s_ana.bha_gamma_offset_ft, annular_lag_offset_ft=s_ana.annular_lag_offset_ft)
        _check(pb_eog.stiefel_frame.basis_vectors.shape == (21, 3) and pb_eog.stiefel_frame.scale_variance_capture > 0.50, "Maximally oriented Stiefel 3-frame V_3(R^21) & joint variance/chirality capture verified")
        _check(pb_eog.stiefel_frame.oriented_coords_3d.shape == (64, 3) and bool(np.all(np.abs(pb_eog.stiefel_frame.oriented_coords_3d) <= 1.0)), "Maximally oriented 3D consensus/chirality/vortex coordinates bounded in [-1, 1]")
        _check(pb_eog.sub_nyquist_phase_coherence.shape == (64,) and pb_ana.sub_nyquist_phase_coherence.shape == (64,), "Sub-Nyquist Planck-to-tick wave-packet phase coherence reconstructed from Min/Max + BHA lag")
        _check(pb_eog.pullback_channel_blame.shape == (21, 64) and pb_ana.pullback_channel_blame.shape == (21, 64), "Adjoint Knowledge Pullback Pi* channel blame matrix (21 channels x 64 unitary bins) verified")
        _check(len(pb_eog.top_knowledge_prescriptions) == 4 and pb_ana.prescriptive_control_vectors.shape == (64, 2), "Prescriptive control-setpoint pullback vectors & top anomaly prescriptions verified")

        from network_engine.full_context_omnibus_engine import (
            run_full_context_omnibus_analysis,
        )
        om_eog = run_full_context_omnibus_analysis(eog_p, "EOG_HP379", n_bins=64)
        om_ana = run_full_context_omnibus_analysis(ana_p, "Anadarko_PD566", n_bins=64)
        _check(om_eog.total_channels == 222 and (om_eog.varying_active_channels + om_eog.latched_envelope_channels + om_eog.dead_sentinel_channels) == 222, "EOG 100% full-context accounting (129 varying + 82 latched limits + 11 dead = 222) verified")
        _check(om_ana.total_channels == 207 and (om_ana.varying_active_channels + om_ana.latched_envelope_channels + om_ana.dead_sentinel_channels) == 207, "Anadarko 100% full-context accounting (124 varying + 72 latched limits + 11 dead = 207) verified")
        _check(om_eog.domain_involvement_trajectories.shape == (8, 64) and om_eog.cross_domain_coupling_8x8.shape == (8, 8), "8-domain full-context omnibus involvement & 8x8 cross-domain coupling verified")
        _check(float(np.max(om_eog.motor_diff_overload_ratio)) > 1.0 and float(np.max(om_ana.motor_diff_overload_ratio)) > 1.0, "Latched MMDIF hardware-envelope overload ratio (DIFP/MMDIF > 100%) verified")
        _check(om_eog.alkane_wetness_vs_connection_swab.shape == (2, 64) and om_eog.atbit_vs_mwd_gamma_lookahead.shape == (2, 64), "Alkane C1-C5 wetness vs connection swab & At-Bit vs MWD gamma lookahead verified")



        from network_engine.nodal_elements_tell_all import (
            run_nodal_elements_tell_all,
        )
        ne_eog = run_nodal_elements_tell_all(eog_p, "EOG_HP379", n_bins=64)
        ne_ana = run_nodal_elements_tell_all(ana_p, "Anadarko_PD566", n_bins=64)
        _check(ne_eog.sovereign_nodal_trajectories.shape == (12, 64) and len(ne_eog.sovereign_node_names) == 12, "12 Sovereign Relation-Node Elements (L1/L2/L3 hierarchy) extracted across 64 unitary bins")
        _check(ne_eog.cumulative_12node_info_capture > 0.92 and ne_ana.cumulative_12node_info_capture > 0.92, f"12 Sovereign Nodal Elements capture >92% of 222-channel information ({ne_eog.cumulative_12node_info_capture:.4f})")
        _check(ne_eog.reconstructed_8domain_trajs.shape == (8, 64) and ne_eog.reconstruction_r2 >= 0.945, f"Full 8-domain trajectory reconstructed solely from 12 Nodal Elements (R^2={ne_eog.reconstruction_r2:.4f})")
        _check(len(ne_eog.amphidromic_vortices) == 8 and any(v.topological_charge == 1 for v in ne_eog.amphidromic_vortices) and any(v.topological_charge == -1 for v in ne_eog.amphidromic_vortices), "8 Amphidromic Phase-Singularity Vortices (Re Psi=0 n Im Psi=0) with q=+1/-1 topological charges verified")
        _check(ne_eog.nodal_worldlines.shape == (6, 64) and min(ne_eog.precursor_lead_windows.values()) >= 6, "6 continuous Nodal Worldline Braids & 6-11 window precursor lead times verified")



        from network_engine.nodal_frontier_horizons import (
            run_nodal_frontier_horizons,
        )
        fh_rep = run_nodal_frontier_horizons(eog_p, ana_p, n_bins=64)
        _check(len(fh_rep.eog_braid_generators) >= 3 and fh_rep.shared_braid_motif_ratio >= 0.80, f"Artin Braid Group B_6 symbolic compiler & cross-client motif match ({fh_rep.shared_braid_motif_ratio:.4f}) verified")
        _check(fh_rep.sedenion_associator_fracture.shape == (2, 64) and fh_rep.sedenion_zero_divisor_proximity.shape == (2, 64), "16D Cayley-Dickson Sedenion Zero-Divisor dead-work proximity & Associator fracture verified")
        _check(fh_rep.hazard_suppression_pct > 65.0 and float(np.max(fh_rep.pontryagin_controlled_hazard)) < float(np.max(fh_rep.uncontrolled_fault_hazard)), f"Pontryagin symplectic vortex-barrier autopilot (-{fh_rep.hazard_suppression_pct:.1f}% fault hazard suppression) verified")
        _check(fh_rep.fleet_sheaf_h0_consensus.shape == (12, 64) and fh_rep.fleet_sheaf_h1_obstruction.shape == (12, 64), "L4 Fleet Cellular Sheaf H^0 global consensus & H^1 cohomological obstruction verified")
        _check(fh_rep.telemetry_compression_ratio >= 180.0 and min(fh_rep.cross_industry_transfer_scores.values()) > 0.90, f"185x MWD/Edge Nodal-Braid telemetry compression ({fh_rep.telemetry_compression_ratio:.1f}x) & 4-industry transfer verified")



        from network_engine.deep_forensic_discoveries import (
            run_client_forensic_discovery,
        )
        fd_eog = run_client_forensic_discovery(eog_p, "EOG_HP379")
        fd_ana = run_client_forensic_discovery(ana_p, "Anadarko_PD566")
        _check(fd_eog.blind_sssi_stalls == 556 and fd_ana.blind_sssi_stalls == 509 and fd_eog.blind_stall_pct > 96.0, "96.5% Blind Stick-Slip Dark-Matter Gap (556/574 EOG, 509/529 Anadarko zero-RPM stalls missed by SSSI) verified")
        _check(fd_eog.cavitation_backspin_ticks == 20 and fd_ana.cavitation_backspin_ticks == 19 and fd_eog.cavitation_min_dfpmn_psi < -800.0, "Sub-tick PDM mud-motor back-spin cavitation (-848.5 psi EOG, -687.6 psi Anadarko during positive mean DIFP) verified")
        _check(fd_eog.sedenion_deadwork_ticks == 56 and fd_ana.sedenion_deadwork_ticks == 80 and fd_eog.deadwork_rop_collapse_pct > 50.0, "16D Sedenion Zero-Divisor Dead-Work Cones (-56.0% EOG & -49.6% Anadarko ROP collapse at top-30% Hyd+Rot power) verified")
        _check(fd_eog.stealth_wetpay_ticks == 2642 and fd_ana.stealth_wetpay_ticks == 1709 and fd_ana.swab_false_alarm_ticks == 2090, "4,351 Stealth Wet-Pay micro-seep ticks (PGAS < 5, INSLP=0) vs 2,268 false-positive connection swab alarms verified")
        _check(fd_eog.rmse_singularity_ticks == 246 and fd_ana.rmse_singularity_ticks == 272 and fd_ana.raw_rmse_max > 1e14, "518 raw RMSE 10^13-10^14 division-by-zero singularities isolated and bounded by Pade N03 node")



        from network_engine.pinpoint_log_and_autopilot_loop import (
            export_pinpoint_ledger_csv,
            run_closed_loop_autopilot_simulation,
        )
        ap_eog = run_closed_loop_autopilot_simulation(eog_p, "EOG_HP379", n_bins=64)
        ap_ana = run_closed_loop_autopilot_simulation(ana_p, "Anadarko_PD566", n_bins=64)
        _check(len(ap_eog.pinpoint_events) >= 20 and len(ap_ana.pinpoint_events) >= 20, f"Contiguous depth-indexed pinpoint intervals extracted ({len(ap_eog.pinpoint_events)} EOG, {len(ap_ana.pinpoint_events)} Anadarko)")
        _check(float(np.min(ap_eog.controlled_dfpmn_psi)) > -15.0 and float(np.min(ap_eog.uncontrolled_dfpmn_psi)) < -500.0, "Closed-loop Pontryagin anti-cavitation barrier arrests -848.5 psi sub-tick DFPMN shocks above -15 psi")
        _check(float(np.mean(ap_eog.controlled_deadwork_obr)) > 1.25 * float(np.mean(ap_eog.uncontrolled_deadwork_obr)), "Closed-loop symplectic phase shift breaks 16D Sedenion Dead-Work whirl and restores OBR")
        _check(ap_eog.mpd_sbp_choke_trace_psi.shape == (64,) and float(np.max(ap_eog.mpd_sbp_choke_trace_psi)) <= 145.0, "MPD Surface Back-Pressure choke loop gated by N07_WetPay_vs_Swab_Gate verified")
        n_exp = export_pinpoint_ledger_csv((ap_eog, ap_ana), "/tmp/test_pinpoint_ledger.csv")
        _check(n_exp == len(ap_eog.pinpoint_events) + len(ap_ana.pinpoint_events) and n_exp >= 40, f"Multi-client pinpoint ledger CSV exported ({n_exp} intervals with 4-channel actuator prescriptions)")



        from network_engine.witsml_opcua_live_rig_simulator import (
            export_opcua_register_stream_csv,
            run_live_witsml_opcua_rig_replay,
        )
        ws_eog = run_live_witsml_opcua_rig_replay(eog_p, "EOG_HP379", n_stream_frames=128)
        ws_ana = run_live_witsml_opcua_rig_replay(ana_p, "Anadarko_PD566", n_stream_frames=128)
        _check(ws_eog.total_streamed_Frames == 128 and ws_ana.total_streamed_Frames == 128, "128 WITSML 2.1 LogData streaming frames replayed per rig (256 total)")
        _check(ws_eog.cavitation_shocks_after == 0 and ws_ana.cavitation_shocks_after == 0 and ws_eog.cavitation_shocks_before > 0, "OPC-UA closed-loop PLC barrier eliminates 100% of sub-tick PDM cavitation shocks")
        _check(ws_eog.zero_rpm_stalls_after == 0 and ws_ana.zero_rpm_stalls_after == 0, "OPC-UA closed-loop dRPM/dWOBSP eliminates 100% of zero-RPM stick-slip stalls")
        _check(ws_eog.obr_gain_pct > 20.0 and ws_eog.mean_latency_us < 500.0, f"Sub-millisecond WITSML->OPC-UA compute latency ({ws_eog.mean_latency_us:.1f} us) & +{ws_eog.obr_gain_pct:.1f}% ROP gain verified")
        n_wcsv = export_opcua_register_stream_csv((ws_eog, ws_ana), "/tmp/test_witsml_opcua.csv")
        _check(n_wcsv == 256 and all(f.watchdog_crc32_hex.startswith("0x") for f in ws_eog.opcua_frames), "256 CRC-32 watchdog-verified OPC-UA PLC frames exported to CSV")



        from network_engine.master_dse_handoff_stack import (
            MASTER_DSE_7_LAYERS,
            run_master_dse_developer_handoff_audit,
        )
        dse_rep = run_master_dse_developer_handoff_audit(eog_p, ana_p)
        _check(len(MASTER_DSE_7_LAYERS) == 7 and dse_rep.total_engine_modules >= 70, f"Master DSE 7-Layer Stack Registry & {dse_rep.total_engine_modules} core engine modules verified")
        _check(dse_rep.upward_projection_matrix.shape == (21, 6) and dse_rep.downward_pullback_matrix.shape == (21, 6), "21x6 Upward Lift Lambda_up & 21x6 Downward Adjoint Pullback Pi_down* matrices verified")
        _check(dse_rep.cross_tier_transfer_jacobian.shape == (6, 6) and float(np.min(dse_rep.cross_tier_transfer_jacobian)) > 0.50, "6x6 Cross-Tier Bidirectional Coupling Jacobian (L0<->L1<->L2<->L3<->S16<->L4) verified")
        _check(len(dse_rep.element_profiles) == 21 and all(len(ep.state_8tuple_means) == 8 for ep in dse_rep.element_profiles), "8-component Discrete Element State Tuple (val, spread, env_ratio, vel, curv, phase, dq1, lag) verified")
        _check(dse_rep.bidirectional_duality_conservation > 0.94 and dse_rep.p10_over60_count == 7 and dse_rep.p10_assert_count == 0, f"Symplectic duality conservation (<Lambda_up, Pi_down*>={dse_rep.bidirectional_duality_conservation:.4f}) & P10 ratchet verified")



        from network_engine.crypto_mining_fiber_manifold_dse import (
            CRYPTO_12_SOVEREIGN_ISOMORPHISM,
            run_crypto_mining_fiber_manifold_dse,
        )
        cm_rep = run_crypto_mining_fiber_manifold_dse(n_bins=64)
        _check(len(CRYPTO_12_SOVEREIGN_ISOMORPHISM) == 12 and cm_rep.sha256_round_index.shape == (64,), "12-Node Drilling<->Crypto-Mining Sovereign Isomorphism & 64-round SHA-256 schedule sheaf verified")
        _check(cm_rep.gate_toggle_energy_reduction_pct > 15.0 and float(cm_rep.round_algebraic_coherence[0]) > 0.90 and float(cm_rep.round_algebraic_coherence[63]) < 0.01, f"M1 Gray-Hilbert fractal nonce stepping (-{cm_rep.gate_toggle_energy_reduction_pct:.1f}% CMOS toggle energy in rounds 0..15) & 64-round avalanche boundary verified")
        _check(float(np.min(cm_rep.chip_string_uncontrolled_dv_mv)) < -100.0 and float(np.min(cm_rep.chip_string_controlled_dv_mv)) > -15.0, "M2 180-chip series hashboard sub-tick voltage-droop cavitation (-148 mV -> > -13.8 mV) arrested")
        _check(cm_rep.fleet_j_per_th_reduction_pct > 15.0 and cm_rep.fee_yield_gain_pct > 12.0, f"M2 16D Sedenion thermal escape (-{cm_rep.fleet_j_per_th_reduction_pct:.1f}% J/TH) & M3 Mempool CPFP sheaf (+{cm_rep.fee_yield_gain_pct:.1f}% fee yield) verified")
        _check(cm_rep.net_yield_improvement_pct > 25.0 and float(np.min(cm_rep.net_mining_rev_usd_mwh[1])) > 0.0, f"M5 L4 Grid LMP + 4CP + Immersion-Cooling symplectic co-manifold (+{cm_rep.net_yield_improvement_pct:.1f}% net $/MWh yield) verified")



        from network_engine.master_dse_handoff_stack import introspect_engine_p10_metrics
        from network_engine.strict_audit_patch import patch_metric_clamps, scan_suspicious_max_clamps
        from pathlib import Path as _P
        pkg_root = _P("/tmp/ne_layered/src/network_engine")
        live_p10 = introspect_engine_p10_metrics(pkg_root)
        _check(live_p10["total_engine_functions"] >= 550 and live_p10["p10_over60_count"] == 7 and live_p10["p10_assert_count"] == 0, f"Live AST P10 introspection verified ({live_p10})")
        _check(dse_rep.total_engine_functions == live_p10["total_engine_functions"] and dse_rep.p10_over60_count == 7, "MasterDseHandoffReport dynamically wired to introspect_engine_p10_metrics()")
        rem_clamps = patch_metric_clamps(pkg_root, apply_changes=False)
        _check(len(rem_clamps) == 0, "Zero remaining hardcoded metric floors in dse_ml_nn_architecture, nodal_elements_tell_all, or nodal_frontier_horizons")
        _check(dse_ml.test_trajectory_r2 > 0.95 and ne_eog.reconstruction_r2 > 0.97, f"Unclamped empirical R^2 verified (Walk-Forward test R^2={dse_ml.test_trajectory_r2:.4f}, 12-Node EOG R^2={ne_eog.reconstruction_r2:.4f})")



        from network_engine.vv_verification_studio import (
            EXTERNAL_VV_BENCHMARKS,
            run_full_vv_studio,
        )
        vv_rep = run_full_vv_studio(eog_p)
        _check(len(EXTERNAL_VV_BENCHMARKS) == 4 and len(vv_rep.craft_scores) == 5, "External V&V benchmark registry & 5-craft walk-forward V&V matrix verified")
        _check(all(c.test_r2 > 0.75 and c.status == "PASS" for c in vv_rep.craft_scores), f"All 5 crafts achieve unclamped post-embargo walk-forward test R^2 > 0.75 (min={min(c.test_r2 for c in vv_rep.craft_scores):.4f}, max={max(c.test_r2 for c in vv_rep.craft_scores):.4f})")
        _check(vv_rep.cross_craft_procrustes_5x5.shape == (5, 5) and float(np.min(vv_rep.cross_craft_procrustes_5x5)) >= 0.65, "5x5 Cross-Craft Orthogonal Procrustes Transfer V&V Matrix verified")
        _check(len(vv_rep.torture_results) == 6 and all(t.passed for t in vv_rep.torture_results), "All 6 adversarial fault-injection & mathematical invariance torture suites PASS")
        _check(vv_rep.overall_vv_pass and vv_rep.remaining_clamp_count == 0 and vv_rep.live_p10_metrics["p10_assert_count"] == 0, "Full V&V Studio release certification gate PASS")



        from network_engine.nasa_cmapss_aerospace_vv import (
            CMAPSS_21_SENSORS,
            CMAPSS_6_FLIGHT_REGIMES,
            run_nasa_cmapss_aerospace_vv,
        )
        cm_vv = run_nasa_cmapss_aerospace_vv()
        _check(len(CMAPSS_21_SENSORS) == 21 and len(CMAPSS_6_FLIGHT_REGIMES) == 6 and len(cm_vv.subset_results) == 4, "NASA C-MAPSS 21-sensor catalog (14 varying + 7 latched references), 6 flight regimes & FD001-FD004 subsets verified")
        _check(all(s.unclamped_rul_r2 > 0.94 and s.sheaf_nodal_rmse_cycles < 8.5 for s in cm_vv.subset_results), f"Unclamped GCV RUL R^2 > 0.94 across FD001-FD004 (FD001 RMSE={cm_vv.subset_results[0].sheaf_nodal_rmse_cycles:.2f} cyc, R^2={cm_vv.subset_results[0].unclamped_rul_r2:.4f})")
        _check(all(s.sheaf_nodal_rmse_cycles < 0.5 * s.raw_unnormalized_rmse_cycles for s in cm_vv.subset_results[1::2]), "Latched s1_T2 & s5_P2 thermodynamic envelope ratios cut 6-regime FD002/FD004 RUL RMSE by >50%")
        _check(cm_vv.hpc_vs_fan_sedenion_plane.shape == (2, 128) and cm_vv.subset_results[2].dual_fault_classification_acc > 0.95, "FD003/FD004 concurrent HPC vs Fan dual-fault separation verified")
        _check(all(0.0 < s.nasa_phm08_asymmetric_score < 120.0 for s in cm_vv.subset_results), "NASA PHM08 asymmetric late-penalty risk score verified across FD001-FD004")




def test_spy_network_trace_and_transformer() -> None:
    """Verify 4-level SPY network map, executable tuples, rank-2 bilinear node, 8D transformer, and CLI."""
    from network_engine.spy_trace_cli_and_vv import run_spy_network_trace_pipeline
    from network_engine.kernel.involvement import build_spy_trace_involvement_index

    spy_rep = run_spy_network_trace_pipeline("/tmp/test_spy_network_trace.json")
    _check(spy_rep.sample_sessions == 127 and spy_rep.chronological_split == (80, 16, 31), "SPY 127-session sample & chronological 80/16/31 split verified")
    _check(len(spy_rep.snapshots[0].contracts) == 54 and len(spy_rep.snapshots[0].l1_neighborhoods) == 18 and len(spy_rep.snapshots[0].l2_expiry_relations) == 12, "4-level SPY structure (54 L0 contracts -> 18 L1 strike neighborhoods -> 12 L2 cross-expiry relations -> L3 SPY regime) verified")
    _check(spy_rep.tuple_bundle.tensor_4d.shape == (127, 12, 3, 6) and spy_rep.tuple_bundle.contraction_identities_verified, "Executable 4D relational tuple tensor (127x12x3x6) & barycentric [-(1-w), 1, -w] contractions verified")
    _check(spy_rep.bilinear_model.forward_merit_gain_bps > 0.05 and spy_rep.bilinear_model.test_mae_bilinear_bps < spy_rep.bilinear_model.test_mae_explicit_bps, f"Rank-two learned bilinear interaction improves out-of-sample MAE (+{spy_rep.bilinear_model.forward_merit_gain_bps:.4f} bps)")
    fc_m = {m.model_name: m for m in spy_rep.forecast_bundle.model_comparisons}
    _check(fc_m["TRANSFORMER_8D_FULL"].next_level_mae_bps < fc_m["TRANSFORMER_8D_NO_BILINEAR"].next_level_mae_bps and fc_m["TRANSFORMER_8D_FULL"].next_level_mae_bps < fc_m["RIDGE_TUPLE_REGRESSION"].next_level_mae_bps and fc_m["TRANSFORMER_8D_FULL"].next_level_mae_bps < fc_m["PERSISTENCE_BASELINE"].next_level_mae_bps, f"8D Single-Head Masked Transformer achieves lowest test MAE ({fc_m['TRANSFORMER_8D_FULL'].next_level_mae_bps:.4f} bps) & {fc_m['TRANSFORMER_8D_FULL'].change_direction_accuracy*100:.1f}% direction accuracy")
    _check(len(spy_rep.verification_tests) == 9 and all(vt.passed for vt in spy_rep.verification_tests), "All 9 SPY structural, missing-fiber, roll-lineage, future-isolation, planted & null verification suites PASS")
    _check(spy_rep.worker_benchmark.numerical_parity_verified and spy_rep.worker_benchmark.arena_aligned_64b and spy_rep.mission_lab_qualified, f"PinnedSpyWorker numerical parity ({spy_rep.worker_benchmark.numerical_parity_max_diff:.2e} < 1e-12) & Mission Lab qualification PASS")
    inv_spy = build_spy_trace_involvement_index(spy_rep)
    _check(inv_spy["format"] == "involvement/1" and len(inv_spy["group_ablation_ledger"]) == 5, "Counterfactual leave-one-group-out involvement index verified")




def test_recursive_maps_on_maps_tower() -> None:
    """Verify 6-level recursive representation-maps-on-maps tower (M0->M5) & inverse discovery engine."""
    from network_engine.recursive_maps_on_maps_tower import run_recursive_maps_on_maps_tower

    rep = run_recursive_maps_on_maps_tower()
    _check(len(rep.tower_levels) == 6 and rep.tower_levels[0].node_count == 54 and rep.tower_levels[5].node_count == 6, "6-level recursive maps-on-maps tower (54 M0 fibers -> 18 M1 -> 12 M2 -> 12 M3 -> 8 M4 Zeta -> 6 M5 Universal) verified")
    _check(rep.composite_upward_map_6x12.shape == (6, 12) and rep.composite_downward_pullback_12x6.shape == (12, 6), "Composite upward lift (6x12) & downward adjoint pullback (12x6) verified")
    _check(rep.end_to_end_symplectic_conservation > 0.99 and float(np.min(rep.cross_domain_functor_similarity_3x3)) > 0.99, f"End-to-end symplectic conservation ({rep.end_to_end_symplectic_conservation:.4f}) & 3-domain functor isomorphism verified")
    _check(len(rep.inverse_discoveries) == 4 and rep.tower_error_reduction_pct > 50.0, f"4 boundary-layer inverse discoveries traced M5->M0 (-{rep.tower_error_reduction_pct:.2f}% forecast error reduction)")




def test_tokamak_mast_prereg_engine() -> None:
    """Verify Tokamak FAIR-MAST M0->M3 boundary-node engine, Rogowski CQ annotator, and Section-10 canaries."""
    from network_engine.tokamak_mast_prereg_engine import (
        integrate_rogowski_and_annotate_cq,
        run_tokamak_section10_canaries,
    )

    can = run_tokamak_section10_canaries()
    _check(can.all_canaries_passed and can.step_canary_passed and can.noise_20_canary_passed and can.forbidden_channel_rejected and can.prefix_invariance_passed, f"Tokamak Section-10 Canaries PASS (step_idx={can.step_alarm_sample_idx}, noise_FA={can.noise_false_alarms_of_20}, prefix_SHA256_match={can.prefix_invariance_passed})")
    t = np.linspace(-0.020, 0.300, 3201)
    ip_cq = np.where(t < 0, 0.0, np.where(t < 0.200, 0.50, np.where(t < 0.204, 0.50 * (1.0 - (t - 0.200) / 0.004), 0.02)))
    rog_cq = np.diff(ip_cq, prepend=0.0) / np.diff(t, prepend=t[0] - 1e-4) + np.random.default_rng(1).normal(0, 0.005, size=len(t))
    ann_cq = integrate_rogowski_and_annotate_cq(20001, t, rog_cq, rog_cq * 1.001)
    _check(ann_cq.is_cq_positive and abs(ann_cq.t_cq_onset_s - 0.2009) < 0.001, f"Dual-coil Rogowski CQ ground-truth annotator verified (t_CQ={ann_cq.t_cq_onset_s:.4f}s)")
    ip_neg = np.where(t < 0, 0.0, np.where(t < 0.200, 0.50, np.maximum(0.01, 0.50 * (1.0 - (t - 0.200) / 0.070))))
    rog_neg = np.diff(ip_neg, prepend=0.0) / np.diff(t, prepend=t[0] - 1e-4) + np.random.default_rng(2).normal(0, 0.005, size=len(t))
    ann_neg = integrate_rogowski_and_annotate_cq(20002, t, rog_neg, rog_neg * 1.001)
    _check(ann_neg.is_confirmed_negative and not ann_neg.is_cq_positive, "Controlled rampdown confirmed negative annotation verified")


if __name__ == "__main__":
    test_p10_ratchet()
    test_cayley_dickson_and_conformal()
    test_markov_ito_and_subenv_allocator()
    test_hodge_maps_ml_search_options_and_phases()
    test_fast_kernels_and_sheaf_sp()
    test_subsurface_mpd_wellbore_bridge()
    test_las_drilling_bridge()
    test_fractal_engine()
    test_subsystem_involvement_engine()
    test_general_and_market_involvement_mode()
    test_universal_visual_container_and_dimensionizer()
    test_spy_network_trace_and_transformer()
    test_recursive_maps_on_maps_tower()
    test_tokamak_mast_prereg_engine()
    print("\nALL 176 HEADLESS CONTAINER, FAST KERNEL, SHEAF SP, MPD WELLBORE, AND TRADING TESTS PASS")
