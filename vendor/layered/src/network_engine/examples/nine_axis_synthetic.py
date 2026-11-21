"""SYNTHETIC example 2 (fixed seed, no real data): a bounded nine-channel set fused into one derived stream.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from network_engine import (ChannelSpec, Stream, DerivedMap, RelationGraph, UNIT_QUATERNION, parse,  # noqa: E402
                  qmul, qconj, qexp_rotvec, qrotate, qangle, quat_from_matrix, sample_events, crossing_events,
                  saturation_events, EventGraph, isi_stats)
from network_engine.schema_export import map_decl  # noqa: E402

G = 9.80665
ACC_HI = 16 * G                 # +/- 16 g
RATE_HI = np.deg2rad(2000.0)    # +/- 2000 deg/s
FIELD_HI = 4900e-6              # +/- 4900 uT, stored in T
M_WORLD = np.array([20e-6, 0.0, -45e-6])   # synthetic ambient field, T
UP = np.array([0.0, 0.0, 1.0])


def omega_true(t):
    w = np.stack([1.2 * np.sin(0.7 * t), 0.8 * np.sin(1.1 * t + 0.5), 0.5 * np.cos(0.4 * t)], axis=-1)
    burst = 40.0 * np.exp(-((t - 2.0) / 0.015) ** 2)     # short angular-rate burst above range
    w[..., 2] += burst
    return w


def lin_acc_world(t, rng_vals):
    a = 0.3 * rng_vals
    a[..., 0] += 300.0 * np.exp(-((t - 3.0) / 0.015) ** 2)   # short linear burst above range
    return a


def make(seed: int = 11, T: float = 20.0, rate_in_deg: bool = False, field_in_uT: bool = False):
    rng = np.random.default_rng(seed)
    dt = 0.01 * rng.uniform(0.9, 1.1, size=int(T / 0.01))
    t = np.r_[0.0, np.cumsum(dt)]
    t = t[t <= T]
    n = len(t)
    # truth: integrate q' = 1/2 q (x) w with 20 exact sub-steps per sample interval
    q = np.empty((n, 4)); q[0] = [1, 0, 0, 0]
    for k in range(1, n):
        qq = q[k - 1]
        h = (t[k] - t[k - 1]) / 20
        for j in range(20):
            qq = qmul(qq, qexp_rotvec(omega_true(t[k - 1] + (j + 0.5) * h) * h))
        q[k] = qq / np.linalg.norm(qq)
    w_true = omega_true(t)
    f_true = qrotate(qconj(q), lin_acc_world(t, rng.normal(size=(n, 3))) + G * UP)
    m_true = qrotate(qconj(q), np.repeat(M_WORLD[None], n, 0))
    bias = np.array([0.02, -0.015, 0.01])
    w_meas = w_true + bias + 0.01 * rng.normal(size=(n, 3))
    f_meas = f_true + 0.05 * rng.normal(size=(n, 3))
    m_meas = m_true + 0.5e-6 * rng.normal(size=(n, 3))
    truth_over = {"a": np.abs(f_meas) > ACC_HI, "w": np.abs(w_meas) > RATE_HI, "b": np.abs(m_meas) > FIELD_HI}
    f_meas = np.clip(f_meas, -ACC_HI, ACC_HI)
    w_meas = np.clip(w_meas, -RATE_HI, RATE_HI)
    m_meas = np.clip(m_meas, -FIELD_HI, FIELD_HI)
    ru, rs = (parse("deg s^-1"), np.rad2deg(1.0)) if rate_in_deg else (parse("rad s^-1"), 1.0)
    fu, fs = (parse("uT"), 1e6) if field_in_uT else (parse("T"), 1.0)
    st = Stream("unit0", "clock0", t, (
        ChannelSpec("a", parse("m s^-2"), shape=(3,), lo=-ACC_HI, hi=ACC_HI),
        ChannelSpec("w", ru, shape=(3,), lo=-RATE_HI * rs, hi=RATE_HI * rs),
        ChannelSpec("b", fu, shape=(3,), lo=-FIELD_HI * fs, hi=FIELD_HI * fs)),
        {"a": f_meas, "w": w_meas * rs, "b": m_meas * fs}, meta={"SYNTHETIC": True, "seed": seed})
    return st, {"q": q, "over": truth_over, "bias": bias}


# ------------------------------------------------------------- fusion maps
def _triad(f, m):
    """Orientation (frame-to-reference) from two non-parallel vector readings."""
    def frame(u, v):
        t1 = u / np.linalg.norm(u, axis=-1, keepdims=True)
        t2 = np.cross(t1, v); t2 /= np.linalg.norm(t2, axis=-1, keepdims=True)
        return np.stack([t1, t2, np.cross(t1, t2)], axis=-1)
    W = frame(UP, M_WORLD)
    B = frame(f, m)
    return quat_from_matrix(W[None] @ np.swapaxes(B, -1, -2))


def complementary(t, x, alpha=0.98, gate=0.1, gyro_only=False):
    f, w, m = x["f"], x["w"], x["m"]
    q_ref = _triad(f, m)
    n = len(t)
    q = np.empty((n, 4)); q[0] = q_ref[0]
    for k in range(1, n):
        p = qmul(q[k - 1], qexp_rotvec(w[k - 1] * (t[k] - t[k - 1])))
        if not gyro_only:
            ok = abs(np.linalg.norm(f[k]) - G) < gate * G
            r = q_ref[k] if np.dot(q_ref[k], p) >= 0 else -q_ref[k]
            kk = (1 - alpha) if ok else 0.0
            p = (1 - kk) * p + kk * r
        q[k] = p / np.linalg.norm(p)
    return {"q": q}


QSPEC = ChannelSpec("q", parse("1"), shape=(4,), manifold=UNIT_QUATERNION, description="orientation")
SLOTS = {"f": parse("m s^-2"), "w": parse("s^-1"), "m": parse("kg s^-2 A^-1")}
FUSE = DerivedMap("complementary_fusion", SLOTS, (QSPEC,), complementary, kind="causal",
                  params={"alpha": 0.98, "gate": 0.1}, description="SYNTHETIC-example complementary filter")
GYRO_ONLY = DerivedMap("rate_integration", SLOTS, (QSPEC,), complementary, kind="causal", params={"gyro_only": True})
REF_ONLY = DerivedMap("two_vector_reference", {"f": SLOTS["f"], "m": SLOTS["m"]}, (QSPEC,),
                      lambda t, x: {"q": _triad(x["f"], x["m"])}, kind="pointwise")
BIND = {"f": "a", "w": "w", "m": "b"}


def main():
    st, truth = make()
    fused = FUSE.apply_as_stream(st, BIND, "fused")
    gyro = GYRO_ONLY.apply_as_stream(st, BIND, "rate_path")
    ref = REF_ONLY.apply_as_stream(st, {"f": "a", "m": "b"}, "reference_path")
    n0 = int(0.2 * st.n)
    rms = lambda q: float(np.rad2deg(np.sqrt(np.mean(qangle(q[n0:], truth["q"][n0:]) ** 2))))
    print(f"SYNTHETIC 9-axis: n={st.n}, fused RMS={rms(fused.data['q']):.3f} deg, rate-only RMS={rms(gyro.data['q']):.3f} deg, "
          f"reference-only RMS={rms(ref.data['q']):.3f} deg")
    g = RelationGraph({s.name: s for s in (st, fused, gyro, ref)})
    g.derived("unit0", "fused", FUSE, BIND, sigma={"q": np.deg2rad(1.0)})
    g.time_adjacency("fused", ["q"], sigma={"q": np.deg2rad(1.0)})
    g.equal_time("rate_path", "reference_path", [("q", "q")], sigma={"q": np.deg2rad(5.0)})
    rep = g.report()
    for k, v in rep["relations"].items():
        print(f"  relation {k}: energy={v['energy']:.4g} radius={v['radius']:.4g} nonzero={v['edges_nonzero']}/{v['edges']}")
    print("  saturated samples:", rep["values"]["unit0"]["saturated_samples"])
    # interval view: samples, saturation entries, and up-crossings of one rate component
    E = [sample_events(st, ["w"]), saturation_events(st, "w"), crossing_events(st, "w", 0.0, "up", component=0)]
    eg = EventGraph(E)
    eg.relate(0, 0, 0.05, "causal"); eg.relate(2, 2, 10.0, "causal"); eg.relate(1, 0, 0.05, "symmetric")
    er = eg.report()
    print(f"  event graph: events={er['n_events']} edges={er['n_edges']} tau={er['tau_s']:.4g}s components={er['n_components']}")
    print("  ISI (samples): cv=%.4f B=%.4f LV=%.4f" % (er["isi"][0]["cv"], er["isi"][0]["burstiness"], er["isi"][0]["lv"]))
    out = os.path.join(os.path.dirname(__file__), "nine_axis_instance.json")
    with open(out, "w") as fh:
        json.dump({"streams": [st.slice(0, 200).to_json(), fused.slice(0, 200).to_json()],
                   "maps": [map_decl(FUSE, BIND)]}, fh)
    print("  wrote", out, "(first 200 samples)")
    return st, truth, fused, gyro, ref, rep


if __name__ == "__main__":
    main()
