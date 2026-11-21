"""Plugin: 12-Map DerivedMap Atlas (pointwise & strictly causal) for horizon trading & manifolds.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import numpy as np

from network_engine.cayley_dickson import cd_associator, cd_mul, tower_lift_sequence
from network_engine.channel import ChannelSpec
from network_engine.kernel import register_map
from network_engine.manifold import UNIT_QUATERNION, qexp_rotvec
from network_engine.maps import DerivedMap
from network_engine.stream import Stream
from network_engine.units import ONE


def _causal_diff(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    return np.r_[0.0, np.diff(arr)] if arr.size > 1 else np.zeros_like(arr)


def _m1_rotor(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    dp = _causal_diff(x["price"])
    rv = np.column_stack([dp * 0.05, x["flow"] * 0.02, np.zeros_like(dp)])
    return {"q_flow": qexp_rotvec(rv)}


def _m2_conformal_radius(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    p, f = x["price"], x["flow"]
    return {"rho_conformal": np.sqrt(p * p * 1e-4 + f * f)}


def _m3_causal_log_return(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    lp = np.log(np.maximum(np.asarray(x["price"], dtype=np.float64), 1e-9))
    return {"log_ret": _causal_diff(lp)}


def _m4_causal_realized_var(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    r = _causal_diff(np.log(np.maximum(np.asarray(x["price"], dtype=np.float64), 1e-9)))
    r2 = r * r
    ks = np.arange(1, len(r2) + 1, dtype=np.float64)
    return {"realized_var": np.cumsum(r2) / ks}


def _m5_causal_flow_cum(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    f = np.asarray(x["flow"], dtype=np.float64)
    ks = np.arange(1, len(f) + 1, dtype=np.float64)
    return {"flow_pressure": np.cumsum(f) / ks}


def _m6_causal_drawdown(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    p = np.maximum(np.asarray(x["price"], dtype=np.float64), 1e-9)
    peaks = np.maximum.accumulate(p)
    return {"drawdown": np.clip(1.0 - p / peaks, 0.0, 1.0)}


def _causal_tower(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    dp = _causal_diff(x["price"])
    q = qexp_rotvec(np.column_stack([dp * 0.05, x["flow"] * 0.02, dp * x["flow"] * 0.001]))
    return tower_lift_sequence(q)


def _m7_octonion_alternator(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    o8 = _causal_tower(x)["O8"]
    s1 = np.vstack([o8[:1], o8[:-1]])
    s2 = np.vstack([o8[:1], s1[:-1]])
    assoc = cd_associator(s2, s1, o8)
    return {"oct_assoc_norm": np.linalg.norm(assoc, axis=1)}


def _m8_sedenion_tension(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    s16 = _causal_tower(x)["S16"]
    prev = np.vstack([s16[:1], s16[:-1]])
    prod = cd_mul(prev, s16)
    return {"sed_zd_tension": np.linalg.norm(prod[:, 8:], axis=1)}


def _m9_pathion_coherence(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    p32 = _causal_tower(x)["P32"]
    return {"pathion_coh": np.abs(p32[:, 0])}


def _m10_chingon_flux(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    c64 = _causal_tower(x)["C64"]
    return {"chingon_flux": np.linalg.norm(c64[:, 32:], axis=1)}


def _m11_greek_rotor(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    dp = _causal_diff(x["price"])
    gamma_p = _causal_diff(dp)
    rv = np.column_stack([np.tanh(dp * 0.2), np.tanh(gamma_p * 0.5), np.tanh(x["flow"] * 0.05)])
    return {"q_greek": qexp_rotvec(rv)}


def _m12_coboundary_energy(t_s: np.ndarray, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _ = t_s
    dp = _causal_diff(x["price"])
    df = _causal_diff(x["flow"])
    return {"coboundary_e": dp * dp * 0.04 + df * df * 0.25}


HORIZON_MAPS: tuple[DerivedMap, ...] = (
    DerivedMap("quaternion_price_flow_rotor", {"price": ONE, "flow": ONE}, (ChannelSpec("q_flow", ONE, shape=(4,), manifold=UNIT_QUATERNION),), _m1_rotor, "causal", description="Causal SO(4) price-flow rotor"),
    DerivedMap("conformal_sphere_radius", {"price": ONE, "flow": ONE}, (ChannelSpec("rho_conformal", ONE, lo=0.0, hi=1e6),), _m2_conformal_radius, "pointwise", description="Conformal Cl(4,1) sphere radius"),
    DerivedMap("causal_log_return", {"price": ONE}, (ChannelSpec("log_ret", ONE, lo=-5.0, hi=5.0),), _m3_causal_log_return, "causal", description="Causal backward log return"),
    DerivedMap("causal_realized_variance", {"price": ONE}, (ChannelSpec("realized_var", ONE, lo=0.0, hi=100.0),), _m4_causal_realized_var, "causal", description="Causal expanding realized variance"),
    DerivedMap("causal_flow_imbalance_cum", {"flow": ONE}, (ChannelSpec("flow_pressure", ONE, lo=-100.0, hi=100.0),), _m5_causal_flow_cum, "causal", description="Causal expanding order-flow pressure"),
    DerivedMap("causal_drawdown_depth", {"price": ONE}, (ChannelSpec("drawdown", ONE, lo=0.0, hi=1.0),), _m6_causal_drawdown, "causal", description="Causal expanding drawdown depth in [0,1]"),
    DerivedMap("octonion_fano_associator_norm", {"price": ONE, "flow": ONE}, (ChannelSpec("oct_assoc_norm", ONE, lo=0.0, hi=10.0),), _m7_octonion_alternator, "causal", description="Causal O_8 Fano associator norm"),
    DerivedMap("sedenion_assessor_tension", {"price": ONE, "flow": ONE}, (ChannelSpec("sed_zd_tension", ONE, lo=0.0, hi=10.0),), _m8_sedenion_tension, "causal", description="Causal S_16 zero-divisor blade tension"),
    DerivedMap("pathion_32d_coherence", {"price": ONE, "flow": ONE}, (ChannelSpec("pathion_coh", ONE, lo=0.0, hi=1.0),), _m9_pathion_coherence, "causal", description="Causal P_32 scalar coherence"),
    DerivedMap("chingon_64d_horizon_flux", {"price": ONE, "flow": ONE}, (ChannelSpec("chingon_flux", ONE, lo=0.0, hi=10.0),), _m10_chingon_flux, "causal", description="Causal C_64 upper-half horizon flux"),
    DerivedMap("option_greek_quaternion_map", {"price": ONE, "flow": ONE}, (ChannelSpec("q_greek", ONE, shape=(4,), manifold=UNIT_QUATERNION),), _m11_greek_rotor, "causal", description="Causal 4D Greek quaternion rotor"),
    DerivedMap("sheaf_coboundary_energy_map", {"price": ONE, "flow": ONE}, (ChannelSpec("coboundary_e", ONE, lo=0.0, hi=1e6),), _m12_coboundary_energy, "causal", description="Causal local edge coboundary energy"),
)

ROTOR_MAP = HORIZON_MAPS[0]
CONFORMAL_RADIUS_MAP = HORIZON_MAPS[1]

for _dm in HORIZON_MAPS:
    register_map(_dm.name, _dm)


def verify_all_maps_causality(stream: Stream, cut: int = 24) -> dict[str, object]:
    """Run DerivedMap.check_causality on all 12 maps in HORIZON_MAPS."""
    results: list[dict[str, object]] = []
    for dm in HORIZON_MAPS:
        bind = {slot: ("price" if slot == "price" else "order_flow") for slot in dm.inputs}
        ok = bool(dm.check_causality(stream, bind, cut=min(cut, max(stream.n - 2, 2))))
        out_st = dm.apply_as_stream(stream, bind, f"derived_{dm.name}")
        out_ch = dm.outputs[0].name
        arr = np.asarray(out_st.data[out_ch], dtype=np.float64)
        results.append({
            "name": dm.name, "kind": dm.kind, "output_channel": out_ch,
            "manifold": dm.outputs[0].manifold.kind, "causal_verified": ok,
            "last_norm": float(np.linalg.norm(arr[-1])),
        })
    return {
        "n_maps": len(results),
        "all_causal_verified": all(bool(r["causal_verified"]) for r in results),
        "maps": results,
    }
