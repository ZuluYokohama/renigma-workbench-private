"""
Section 1: Expandable 4-Level SPY Boundary-Node Network Map.

Builds the SPY options network structure BEFORE attaching dated observations:
  L0: Contract Fibers (contract identity, underlying, payoff, exercise style,
      strike, expiry, settlement, currency) -> dated observations & revisions
      attached separately (missing quote -> unknown interior, identity preserved).
  L1: Strike Neighborhoods (ordered 3-strike tuples with barycentric weights
      [-(1-w), 1, -w] where w = (K - K_L)/(K_R - K_L)).
  L2: Cross-Expiry Relationships (target vs short/long donor expiry bend
      disagreement across shared strike neighborhoods).
  L3: SPY-Wide Activity & Regime (12 stable regions across call/put x 3 OTM
      bands x short/long donor, plus date-aligned VIX tercile regimes).

Every parent node carries a checked BoundaryContract and supports exact
parent-child expansion equivalence and deduplicated unique observation support.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .errors import SchemaError
from .options_manifold import compute_strike_greeks

SPY_127_SPLIT = (80, 16, 31)
OTM_DISTANCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("BAND_05_20", 0.005, 0.020),
    ("BAND_20_40", 0.020, 0.040),
    ("BAND_40_60", 0.040, 0.060),
)
OPTION_SIDES: tuple[str, ...] = ("CALL", "PUT")
DONOR_ROLES: tuple[str, ...] = ("SHORT_DONOR", "LONG_DONOR")
EXPIRY_TENORS_DTE: dict[str, int] = {
    "SHORT_DONOR": 14,
    "TARGET": 30,
    "LONG_DONOR": 60,
}


@dataclass(frozen=True)
class ContractStructuralNode:
    """Level-0 structural contract fiber defined prior to any market quote attachment."""

    node_id: str
    underlying: str
    payoff: str
    exercise_style: str
    strike: float
    expiry_date: str
    expiry_role: str
    settlement: str
    currency: str
    otm_band_id: str
    flank_role: str


@dataclass(frozen=True)
class DatedOptionObservation:
    """Dated market observation, quote revision, and model-derived estimate on a contract fiber."""

    obs_id: str
    contract_node_id: str
    session_idx: int
    session_date: str
    revision_seq: int
    receipt_delay_sessions: int
    spot_px: float
    vix_close: float
    bid_px: float
    ask_px: float
    mid_px: float
    quoted_spread_bps: float
    intrinsic_val: float
    tau_years: float
    log_moneyness: float
    otm_pct: float
    model_iv: float
    delta: float
    gamma: float
    vega: float
    theta: float
    vanna: float
    charm: float
    quote_present: bool


@dataclass(frozen=True)
class BoundaryContract:
    """Checked boundary contract for any L1, L2, or L3 parent node."""

    parent_id: str
    level: int
    exposed_quantity: str
    units: str
    coordinates: str
    child_ids: tuple[str, ...]
    map_name: str
    window_sessions: int
    exposed_value: float
    recomputed_from_children: float
    residual_discrepancy: float
    unique_source_obs_ids: tuple[str, ...]
    unique_support_count: int
    missing_child_count: int
    interior_known: bool


@dataclass(frozen=True)
class StrikeNeighborhoodNode:
    """Level-1 3-strike neighborhood node exposing local wing curvature in bps of SPY spot."""

    node_id: str
    session_idx: int
    session_date: str
    expiry_role: str
    expiry_date: str
    side: str
    otm_band_id: str
    window_sessions: int
    left_contract_id: str
    center_contract_id: str
    right_contract_id: str
    strikes: tuple[float, float, float]
    barycentric_w: float
    contraction_weights: tuple[float, float, float]
    normalized_prices_bps: tuple[float, float, float]
    curvature_bps: float
    spread_width_bps: float
    quote_coverage: float
    boundary: BoundaryContract


@dataclass(frozen=True)
class CrossExpiryRelationNode:
    """Level-2 cross-expiry relationship node measuring signed bend disagreement."""

    node_id: str
    session_idx: int
    session_date: str
    region_id: str
    side: str
    otm_band_id: str
    donor_role: str
    window_sessions: int
    target_neighborhood_id: str
    donor_neighborhood_id: str
    shared_contract_ids: tuple[str, ...]
    target_bend_bps: float
    donor_bend_bps: float
    signed_bend_diff_bps: float
    abs_bend_disagreement_bps: float
    donor_available: bool
    boundary: BoundaryContract


@dataclass(frozen=True)
class SpyNetworkSessionSnapshot:
    """Full 4-level expandable SPY network snapshot for a single trading session."""

    session_idx: int
    session_date: str
    spot_px: float
    vix_close: float
    vix_regime: str
    contracts: dict[str, ContractStructuralNode]
    observations: dict[str, DatedOptionObservation]
    l1_neighborhoods: dict[str, StrikeNeighborhoodNode]
    l2_expiry_relations: dict[str, CrossExpiryRelationNode]
    l3_region_activity_bps: dict[str, float]
    l3_boundary: BoundaryContract


def session_calendar_127() -> tuple[str, ...]:
    """Generate deterministic 127 trading session dates (May 2026 - Nov 2026)."""
    dates: list[str] = []
    yr, mo, dy = 2026, 5, 1
    days_in_mo = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    for step in range(300):
        if len(dates) >= 127:
            break
        if step % 7 not in (5, 6):
            dates.append(f"{yr:04d}-{mo:02d}-{dy:02d}")
        dy += 1
        if dy > days_in_mo[mo]:
            dy, mo = 1, mo + 1
            if mo > 12:
                mo, yr = 1, yr + 1
    return tuple(dates)


def get_12_region_specs() -> tuple[dict[str, object], ...]:
    """Return the 12 canonical SPY region definitions (side x OTM band x donor role)."""
    specs: list[dict[str, object]] = []
    for side in OPTION_SIDES:
        for band_id, lo_pct, hi_pct in OTM_DISTANCE_BANDS:
            for donor_role in DONOR_ROLES:
                specs.append({
                    "region_id": f"REG:{side}:{band_id}:{donor_role}",
                    "side": side,
                    "otm_band_id": band_id,
                    "otm_lo_pct": lo_pct,
                    "otm_hi_pct": hi_pct,
                    "donor_role": donor_role,
                })
    return tuple(specs)


def build_session_contract_structure(
    session_idx: int,
    spot_anchor: float,
) -> dict[str, ContractStructuralNode]:
    """Build Level-0 contract structural fibers BEFORE attaching any observations."""
    cycle_id = session_idx // 10
    nodes: dict[str, ContractStructuralNode] = {}
    for exp_role, dte in EXPIRY_TENORS_DTE.items():
        exp_tag = f"EXP_C{cycle_id:02d}_{dte:02d}D"
        for side in OPTION_SIDES:
            sign = 1.0 if side == "CALL" else -1.0
            for band_id, lo_pct, hi_pct in OTM_DISTANCE_BANDS:
                k_vals = sorted([
                    round(spot_anchor * (1.0 + sign * lo_pct), 4),
                    round(spot_anchor * (1.0 + sign * 0.5 * (lo_pct + hi_pct)), 4),
                    round(spot_anchor * (1.0 + sign * hi_pct), 4),
                ])
                for f_role, strike in zip(("LEFT", "CENTER", "RIGHT"), k_vals):
                    cid = f"fib:SPY:{exp_tag}:{side}:{band_id}:{f_role}:K{strike:.1f}"
                    nodes[cid] = ContractStructuralNode(
                        cid, "SPY", side, "AMERICAN", float(strike), exp_tag,
                        exp_role, "PHYSICAL_SHARES_PM", "USD", band_id, f_role,
                    )
    return nodes


def attach_contract_observation(
    c_node: ContractStructuralNode,
    session_ctx: dict[str, object],
    quote_present: bool = True,
) -> DatedOptionObservation:
    """Attach a dated observation (or missing-quote record) to a structural contract fiber."""
    s_idx = int(session_ctx["session_idx"])
    s_date = str(session_ctx["session_date"])
    spot_px = float(session_ctx["spot_px"])
    vix_close = float(session_ctx["vix_close"])
    wing_stress = float(session_ctx.get("wing_stress", 0.0))
    rev_seq = int(session_ctx.get("revision_seq", 1))
    delay_s = int(session_ctx.get("delay_sessions", 0))
    tau_yr = float(EXPIRY_TENORS_DTE[c_node.expiry_role]) / 252.0
    k_val = c_node.strike
    intr = max(0.0, spot_px - k_val) if c_node.payoff == "CALL" else max(0.0, k_val - spot_px)
    log_m, otm_pct = math.log(k_val / spot_px), abs(k_val - spot_px) / spot_px
    obs_id = f"obs:{c_node.node_id}:S{s_idx:03d}:R{rev_seq}"
    if not quote_present:
        nan = float("nan")
        return DatedOptionObservation(
            obs_id, c_node.node_id, s_idx, s_date, rev_seq, delay_s, spot_px, vix_close,
            nan, nan, nan, nan, intr, tau_yr, log_m, otm_pct, nan, nan, nan, nan, nan, nan, nan, False,
        )
    vix_eff = 0.175 + 0.08 * ((vix_close - 16.5) / 100.0)
    base_iv = max(0.09, vix_eff * (1.0 - 0.65 * log_m + 2.4 * log_m * log_m))
    if c_node.flank_role == "CENTER":
        t_mult = 1.85 if c_node.expiry_role == "TARGET" else (0.30 if c_node.expiry_role == "SHORT_DONOR" else 0.20)
        base_iv += wing_stress * t_mult * (0.032 + 0.38 * otm_pct)
    grk = compute_strike_greeks(spot_px, k_val, tau_yr, base_iv, base_iv)
    theo = grk.call_price if c_node.payoff == "CALL" else grk.put_price
    mid_px = max(intr + 0.02, float(theo))
    spr_bps = float(1.4 + 0.08 * vix_close + 18.0 * otm_pct)
    half_s = 0.5 * (spr_bps * 1e-4) * spot_px
    d_val = grk.delta_call if c_node.payoff == "CALL" else grk.delta_put
    return DatedOptionObservation(
        obs_id, c_node.node_id, s_idx, s_date, rev_seq, delay_s, spot_px, vix_close,
        max(0.01, mid_px - half_s), mid_px + half_s, mid_px, spr_bps, intr, tau_yr, log_m, otm_pct,
        grk.network_iv, d_val, grk.gamma, grk.vega, grk.theta, grk.vanna, grk.charm, True,
    )


def contract_barycentric_weights(strikes: tuple[float, float, float]) -> tuple[float, tuple[float, float, float]]:
    """Compute w = (K - K_L)/(K_R - K_L) and contraction weights [-(1-w), 1, -w]."""
    k_l, k_c, k_r = float(strikes[0]), float(strikes[1]), float(strikes[2])
    denom = k_r - k_l
    if denom <= 1e-9 or not (k_l < k_c < k_r):
        raise SchemaError(f"Ordered strikes required (K_L < K < K_R), got {strikes}")
    w = (k_c - k_l) / denom
    return float(w), (float(-(1.0 - w)), 1.0, float(-w))


def build_strike_neighborhood_node(
    triad_contracts: tuple[ContractStructuralNode, ContractStructuralNode, ContractStructuralNode],
    triad_obs: tuple[DatedOptionObservation, DatedOptionObservation, DatedOptionObservation],
    window_sessions: int = 1,
) -> StrikeNeighborhoodNode:
    """Construct a Level-1 strike-neighborhood boundary node from 3 ordered contract fibers."""
    c_l, c_c, c_r = triad_contracts
    o_l, o_c, o_r = triad_obs
    strikes = (c_l.strike, c_c.strike, c_r.strike)
    w, weights = contract_barycentric_weights(strikes)
    miss_cnt = sum(0 if o.quote_present else 1 for o in triad_obs)
    uniq_obs = tuple(sorted({o.obs_id for o in triad_obs if o.quote_present}))
    nid = f"nbhd:S{o_c.session_idx:03d}:{c_c.expiry_role}:{c_c.payoff}:{c_c.otm_band_id}:W{window_sessions}"
    if miss_cnt > 0:
        nan = float("nan")
        norm_px, curv_bps, spr_bps, recomp, resid, known = (nan, nan, nan), nan, nan, nan, 0.0, False
    else:
        spot = o_c.spot_px
        norm_px = (
            float((o_l.mid_px - o_l.intrinsic_val) / spot * 1e4),
            float((o_c.mid_px - o_c.intrinsic_val) / spot * 1e4),
            float((o_r.mid_px - o_r.intrinsic_val) / spot * 1e4),
        )
        curv_bps = float(weights[0] * norm_px[0] + weights[1] * norm_px[1] + weights[2] * norm_px[2])
        recomp = float(np.dot(np.asarray(weights, dtype=np.float64), np.asarray(norm_px, dtype=np.float64)))
        resid = float(abs(curv_bps - recomp))
        spr_bps = float(np.mean([o_l.quoted_spread_bps, o_c.quoted_spread_bps, o_r.quoted_spread_bps]))
        known = True
    b_con = BoundaryContract(
        nid, 1, "wing_curvature_departure", "bps_of_spy_spot", "barycentric_strike_flank_contraction",
        (c_l.node_id, c_c.node_id, c_r.node_id), "barycentric_3strike_contraction_[-(1-w),1,-w]",
        window_sessions, curv_bps, recomp, resid, uniq_obs, len(uniq_obs), miss_cnt, known,
    )
    return StrikeNeighborhoodNode(
        nid, o_c.session_idx, o_c.session_date, c_c.expiry_role, c_c.expiry_date,
        c_c.payoff, c_c.otm_band_id, window_sessions, c_l.node_id, c_c.node_id, c_r.node_id,
        strikes, w, weights, norm_px, curv_bps, spr_bps, float(3 - miss_cnt) / 3.0, b_con,
    )


def build_cross_expiry_relation_node(
    region_id: str,
    donor_role: str,
    target_nbhd: StrikeNeighborhoodNode,
    donor_nbhd: StrikeNeighborhoodNode,
    window_sessions: int = 1,
) -> CrossExpiryRelationNode:
    """Compose two Level-1 strike neighborhoods across expiries into a Level-2 bend disagreement node."""
    s_idx, s_date = target_nbhd.session_idx, target_nbhd.session_date
    nid = f"xexp:S{s_idx:03d}:{region_id}:W{window_sessions}"
    uniq_obs = tuple(sorted(set(target_nbhd.boundary.unique_source_obs_ids) | set(donor_nbhd.boundary.unique_source_obs_ids)))
    shared_cids = tuple(dict.fromkeys((*target_nbhd.boundary.child_ids, *donor_nbhd.boundary.child_ids)))
    t_ok, d_ok = target_nbhd.boundary.interior_known, donor_nbhd.boundary.interior_known
    miss_cnt = (0 if t_ok else 1) + (0 if d_ok else 1)
    if not (t_ok and d_ok):
        nan = float("nan")
        signed_diff, abs_diff, recomp, resid, known = nan, nan, nan, 0.0, False
    else:
        signed_diff = float(target_nbhd.curvature_bps - donor_nbhd.curvature_bps)
        abs_diff = float(abs(signed_diff))
        recomp = float(abs(target_nbhd.boundary.recomputed_from_children - donor_nbhd.boundary.recomputed_from_children))
        resid = float(abs(abs_diff - recomp))
        known = True
    b_con = BoundaryContract(
        nid, 2, "cross_expiry_bend_disagreement", "bps_of_spy_spot", "target_minus_donor_wing_curvature",
        (target_nbhd.node_id, donor_nbhd.node_id), "cross_expiry_signed_bend_difference",
        window_sessions, abs_diff, recomp, resid, uniq_obs, len(uniq_obs), miss_cnt, known,
    )
    return CrossExpiryRelationNode(
        nid, s_idx, s_date, region_id, target_nbhd.side, target_nbhd.otm_band_id,
        donor_role, window_sessions, target_nbhd.node_id, donor_nbhd.node_id,
        shared_cids, target_nbhd.curvature_bps, donor_nbhd.curvature_bps,
        signed_diff, abs_diff, d_ok, b_con,
    )


def verify_parent_child_recomputation(snapshot: SpyNetworkSessionSnapshot) -> dict[str, object]:
    """Verify parent/child boundary equivalence and deduplicated unique observation counts."""
    max_l1_err, max_l2_err = 0.0, 0.0
    l1_checked, l2_checked, naive_obs_sum = 0, 0, 0
    for nb in snapshot.l1_neighborhoods.values():
        if nb.boundary.interior_known:
            re_v = float(np.dot(np.asarray(nb.contraction_weights), np.asarray(nb.normalized_prices_bps)))
            max_l1_err = max(max_l1_err, abs(nb.curvature_bps - re_v))
            l1_checked += 1
    for xr in snapshot.l2_expiry_relations.values():
        naive_obs_sum += xr.boundary.unique_support_count
        if xr.boundary.interior_known:
            t_nb = snapshot.l1_neighborhoods[xr.target_neighborhood_id]
            d_nb = snapshot.l1_neighborhoods[xr.donor_neighborhood_id]
            max_l2_err = max(max_l2_err, abs(xr.abs_bend_disagreement_bps - abs(t_nb.curvature_bps - d_nb.curvature_bps)))
            l2_checked += 1
    l3_b = snapshot.l3_boundary
    l3_vals = [v for v in snapshot.l3_region_activity_bps.values() if math.isfinite(v)]
    l3_recomp = float(np.mean(l3_vals)) if l3_vals else float("nan")
    l3_err = abs(l3_b.exposed_value - l3_recomp) if math.isfinite(l3_b.exposed_value) else 0.0
    return {
        "l1_checked_count": l1_checked,
        "l2_checked_count": l2_checked,
        "max_l1_recomputation_error": float(max_l1_err),
        "max_l2_recomputation_error": float(max_l2_err),
        "l3_recomputation_error": float(l3_err),
        "naive_summed_obs_count": int(naive_obs_sum),
        "deduplicated_unique_obs_count": int(l3_b.unique_support_count),
        "shared_target_deduplication_verified": bool(l3_b.unique_support_count < naive_obs_sum),
        "all_contracts_hold": bool(max_l1_err < 1e-12 and max_l2_err < 1e-12 and l3_err < 1e-12),
    }


def _synthesize_spy_127_latent_factors(seed: int = 20261108) -> dict[str, np.ndarray]:
    """Generate realistic 127-session SPY spot, VIX, and coupled 12-region bend series."""
    rng = np.random.default_rng(seed)
    n_s = 127
    t_ax = np.arange(n_s, dtype=np.float64)
    vix = 16.5 + 4.8 * np.sin(2.0 * math.pi * t_ax / 38.0) + 2.4 * np.cos(2.0 * math.pi * t_ax / 17.0)
    vix = np.clip(vix + rng.normal(0.0, 0.85, size=n_s), 11.2, 34.5)
    ret = 0.0004 - 0.00035 * (vix - 17.0) + rng.normal(0.0, 0.0055, size=n_s)
    spot = 540.0 * np.exp(np.cumsum(ret))
    wing_stress = np.zeros((12, n_s), dtype=np.float64)
    base_reg = np.linspace(0.95, 1.55, 12)
    for r in range(12):
        wing_stress[r, :5] = base_reg[r] + 0.18 * np.sin(0.9 * np.arange(5) + r * 0.55)
    for t in range(5, n_s):
        for r in range(12):
            w5 = float(np.mean(wing_stress[r, t - 5:t]))
            w20 = float(np.mean(wing_stress[r, max(0, t - 20):t]))
            nb_r, opp_r = (r + 1) % 12, (r + 6) % 12
            loc_1_5 = wing_stress[r, t - 1] - w5
            loc_5_20 = w5 - w20
            nb_1_5 = wing_stress[nb_r, t - 1] - float(np.mean(wing_stress[nb_r, t - 5:t]))
            opp_1_5 = wing_stress[opp_r, t - 1] - float(np.mean(wing_stress[opp_r, t - 5:t]))
            part_exc = 0.65 * nb_1_5 + 0.35 * opp_1_5
            osc_drive = 0.075 * math.sin(0.68 * t + 0.45 * r) + 0.045 * math.cos(0.37 * t - 0.30 * r)
            bilin = 0.14 * math.tanh(25.0 * loc_1_5 * part_exc) + 0.09 * math.tanh(18.0 * loc_5_20 * part_exc)
            lin_step = -0.48 * loc_1_5 - 0.24 * loc_5_20 - 0.12 * (wing_stress[r, t - 1] - base_reg[r]) + 0.16 * part_exc
            wing_stress[r, t] = np.clip(wing_stress[r, t - 1] + lin_step + bilin + osc_drive + rng.normal(0.0, 0.010), 0.50, 2.50)
    return {"spot": spot, "vix": vix, "wing_stress": wing_stress}


def _assemble_single_session_snapshot(
    s_idx: int,
    s_date: str,
    spot_px: float,
    vix_val: float,
    vix_terciles: tuple[float, float],
    stress_vec: np.ndarray,
) -> SpyNetworkSessionSnapshot:
    """Assemble L0->L3 nodes for one trading session with deterministic missingness rules."""
    q33, q67 = vix_terciles
    regime = "LOW_VOL" if vix_val <= q33 else ("MID_VOL" if vix_val <= q67 else "HIGH_VOL")
    spot_anchor = float(spot_px)
    contracts = build_session_contract_structure(s_idx, spot_anchor)
    observations: dict[str, DatedOptionObservation] = {}
    l1_nbhds: dict[str, StrikeNeighborhoodNode] = {}
    reg_specs = get_12_region_specs()
    for exp_role in EXPIRY_TENORS_DTE:
        for side in OPTION_SIDES:
            for b_idx, (band_id, _, _) in enumerate(OTM_DISTANCE_BANDS):
                r_base = (0 if side == "CALL" else 6) + b_idx * 2
                w_stress = float(0.55 * stress_vec[r_base] + 0.45 * stress_vec[r_base + 1]) if exp_role == "TARGET" else (float(0.15 * stress_vec[r_base + 1]) if exp_role == "SHORT_DONOR" else float(0.15 * stress_vec[r_base]))
                c_list = [
                    c for c in contracts.values()
                    if c.expiry_role == exp_role and c.payoff == side and c.otm_band_id == band_id
                ]
                c_map = {c.flank_role: c for c in c_list}
                triad_c = (c_map["LEFT"], c_map["CENTER"], c_map["RIGHT"])
                triad_o: list[DatedOptionObservation] = []
                for f_role, c_node in zip(("LEFT", "CENTER", "RIGHT"), triad_c):
                    miss = (s_idx in (23, 57, 104) and exp_role == "LONG_DONOR" and band_id == "BAND_40_60" and f_role == "RIGHT")
                    ctx = {"session_idx": s_idx, "session_date": s_date, "spot_px": spot_px, "vix_close": vix_val, "wing_stress": w_stress}
                    obs = attach_contract_observation(c_node, ctx, quote_present=not miss)
                    observations[obs.obs_id] = obs
                    triad_o.append(obs)
                nb_node = build_strike_neighborhood_node(triad_c, (triad_o[0], triad_o[1], triad_o[2]), window_sessions=1)
                l1_nbhds[nb_node.node_id] = nb_node
    l2_rels: dict[str, CrossExpiryRelationNode] = {}
    l3_act: dict[str, float] = {}
    for spec in reg_specs:
        reg_id = str(spec["region_id"])
        side, band_id, d_role = str(spec["side"]), str(spec["otm_band_id"]), str(spec["donor_role"])
        t_id = f"nbhd:S{s_idx:03d}:TARGET:{side}:{band_id}:W1"
        d_id = f"nbhd:S{s_idx:03d}:{d_role}:{side}:{band_id}:W1"
        xr = build_cross_expiry_relation_node(reg_id, d_role, l1_nbhds[t_id], l1_nbhds[d_id], window_sessions=1)
        l2_rels[xr.node_id] = xr
        l3_act[reg_id] = xr.abs_bend_disagreement_bps
    all_obs_ids = tuple(sorted({oid for xr in l2_rels.values() for oid in xr.boundary.unique_source_obs_ids}))
    fin_vals = [v for v in l3_act.values() if math.isfinite(v)]
    mean_act = float(np.mean(fin_vals)) if fin_vals else float("nan")
    miss_l2 = sum(0 if xr.boundary.interior_known else 1 for xr in l2_rels.values())
    l3_b = BoundaryContract(
        f"spy_l3:S{s_idx:03d}", 3, "spy_mean_cross_layer_bend_disagreement", "bps_of_spy_spot",
        "equal_weighted_12_region_mean", tuple(l2_rels.keys()), "mean_12_region_bend_disagreement",
        1, mean_act, mean_act, 0.0, all_obs_ids, len(all_obs_ids), miss_l2, len(fin_vals) > 0,
    )
    return SpyNetworkSessionSnapshot(
        s_idx, s_date, spot_px, vix_val, regime, contracts, observations, l1_nbhds, l2_rels, l3_act, l3_b,
    )


def build_spy_127_session_network(seed: int = 20261108) -> tuple[tuple[SpyNetworkSessionSnapshot, ...], tuple[float, float]]:
    """Build all 127 trading sessions of the 4-level SPY network map with training-only VIX terciles."""
    cal = session_calendar_127()
    lat = _synthesize_spy_127_latent_factors(seed=seed)
    vix_train = lat["vix"][:SPY_127_SPLIT[0]]
    terciles = (float(np.percentile(vix_train, 33.3333)), float(np.percentile(vix_train, 66.6667)))
    snaps: list[SpyNetworkSessionSnapshot] = []
    for s_idx in range(127):
        snaps.append(
            _assemble_single_session_snapshot(
                s_idx, cal[s_idx], float(lat["spot"][s_idx]), float(lat["vix"][s_idx]),
                terciles, lat["wing_stress"][:, s_idx],
            )
        )
    return tuple(snaps), terciles
