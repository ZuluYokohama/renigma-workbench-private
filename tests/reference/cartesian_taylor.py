#!/usr/bin/env python3
"""Multiprecision direct Cartesian Newtonian reference for the archived fixture."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import mpmath as mp

PAIRS = ((0, 1), (0, 2), (1, 2))
ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "reference"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, record):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    pending.replace(path)


def sha256(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def lift(value):
    """Convert a hexadecimal binary64 input without decimal interpolation."""
    numerator, denominator = float.fromhex(value).as_integer_ratio()
    return mp.mpf(numerator) / denominator


def serialize(values, digits=None):
    return [[mp.nstr(x, digits or mp.mp.dps) for x in row] for row in values]


def initial_state(fixture):
    g = lift(fixture["G"])
    mass = list(map(lift, fixture["mass"]))
    q = [list(map(lift, row)) for row in fixture["q"]]
    v = [[lift(p) / mass[i] for p in row] for i, row in enumerate(fixture["p"])]
    return g, mass, q, v


def jet(g, mass, q, v, degree):
    """Build coefficients by Taylor algebra in physical time, in Cartesian coordinates.

    For body separation d and squared separation s, let w = s**(-3/2).
    s*w' = -3*s'*w/2 yields the recurrence for w.
    """
    zero = mp.mpf(0)
    coordinates = [[[q[i][d], v[i][d]] + [zero] * (degree - 1)
                    for d in range(3)] for i in range(3)]
    dx = [[[zero] * (degree - 1) for _ in range(3)] for _ in PAIRS]
    squared = [[zero] * (degree - 1) for _ in PAIRS]
    inverse_cube = [[zero] * (degree - 1) for _ in PAIRS]

    for k in range(degree - 1):
        acc = [[zero] * 3 for _ in range(3)]
        for pair_index, (i, j) in enumerate(PAIRS):
            difference = dx[pair_index]
            s = squared[pair_index]
            w = inverse_cube[pair_index]
            for d, lane in enumerate(difference):
                lane[k] = coordinates[j][d][k] - coordinates[i][d][k]
            s[k] = mp.fsum(mp.fdot(lane[:k + 1], lane[k::-1]) for lane in difference)
            if k:
                w[k] = -mp.fdot(
                    [(2 * k + l) * s[l] for l in range(1, k + 1)], w[k - 1::-1]
                ) / (2 * k * s[0])
            else:
                w[0] = 1 / (s[0] * mp.sqrt(s[0]))
            for d, lane in enumerate(difference):
                weighted_difference = g * mp.fdot(lane[:k + 1], w[k::-1])
                acc[i][d] += mass[j] * weighted_difference
                acc[j][d] -= mass[i] * weighted_difference
        denominator = (k + 1) * (k + 2)
        for i, body in enumerate(acc):
            for d, val in enumerate(body):
                coordinates[i][d][k + 2] = val / denominator

    return coordinates


def evaluate(coordinates, h):
    q = [[None] * 3 for _ in range(3)]
    v = [[None] * 3 for _ in range(3)]
    if not h:
        return ([[lane[0] for lane in body] for body in coordinates],
                [[lane[1] for lane in body] for body in coordinates])
    for i, body in enumerate(coordinates):
        for d, lane in enumerate(body):
            degree = len(lane) - 1
            position = lane[-1]
            velocity = degree * position
            for k in range(degree - 1, 0, -1):
                position = position * h + lane[k]
                velocity = velocity * h + k * lane[k]
            q[i][d] = position * h + lane[0]
            v[i][d] = velocity
    return q, v


def choose_step(coordinates, degree, target, remaining):
    """Use the last two coefficient norms to limit the local Taylor tail."""
    scale = max(
        (mp.fsum(abs(lane[k]) for lane in body) / target) ** (mp.mpf(1) / k)
        for k in (degree - 1, degree) for body in coordinates
    )
    return min(remaining, mp.mpf("0.9") / scale if scale else remaining)


def conserved(g, mass, q, v):
    kinetic = mp.fsum(mass[i] * mp.fdot(v[i], v[i]) / 2 for i in range(3))
    potential = -mp.fsum(g * mass[i] * mass[j] / mp.sqrt(
        mp.fsum((q[i][d] - q[j][d]) ** 2 for d in range(3))
    ) for i, j in PAIRS)
    angular = [
        mp.fsum(mass[i] * (q[i][(d + 1) % 3] * v[i][(d + 2) % 3]
                           - q[i][(d + 2) % 3] * v[i][(d + 1) % 3])
                for i in range(3))
        for d in range(3)
    ]
    return kinetic + potential, angular


def body_difference(a, b):
    return max(mp.sqrt(mp.fsum((x - y) ** 2 for x, y in zip(aa, bb, strict=True)))
               for aa, bb in zip(a, b, strict=True))


def trajectory(fixture, calendar, degree, target):
    g, mass, q, v = initial_state(fixture)
    start = time.perf_counter()
    energy0, angular0 = conserved(g, mass, q, v)
    now = mp.mpf(0)
    index = 0
    steps = 0
    minimum = None
    greatest_energy = mp.mpf(0)
    greatest_angular = mp.mpf(0)
    rows = []

    def record(q_at, v_at):
        nonlocal greatest_energy, greatest_angular
        energy, angular = conserved(g, mass, q_at, v_at)
        greatest_energy = max(greatest_energy, abs((energy - energy0) / energy0)
                              if energy0 else abs(energy - energy0))
        greatest_angular = max(
            greatest_angular, mp.sqrt(mp.fsum((x - y) ** 2
                                             for x, y in zip(angular, angular0)))
        )
        rows.append({"t": mp.nstr(calendar[index], mp.mp.dps),
                     "q": serialize(q_at), "v": serialize(v_at)})

    if calendar[0] == 0:
        record(q, v)
        index += 1
    while now < calendar[-1]:
        coefficients = jet(g, mass, q, v, degree)
        remaining = calendar[-1] - now
        h = choose_step(coefficients, degree, target, remaining)
        end = calendar[-1] if h == remaining else now + h
        if end <= now:
            raise ArithmeticError("Taylor step failed to progress")
        while index < len(calendar) and calendar[index] <= end:
            record(*evaluate(coefficients, calendar[index] - now))
            index += 1
        q, v = evaluate(coefficients, h)
        now = end
        steps += 1
        minimum = h if minimum is None else min(h, minimum)
        if steps % 50 == 0:
            print(f"degree {degree}: steps={steps} t={mp.nstr(now, 10)}", file=sys.stderr, flush=True)
    if index != len(calendar):
        raise RuntimeError("Reference calendar was not fully evaluated")

    return rows, {
        "working_dps": mp.mp.dps,
        "taylor_degree": degree,
        "local_coefficient_target": str(target),
        "taylor_steps": steps,
        "min_taylor_step": mp.nstr(minimum, 16),
        "wall_seconds": time.perf_counter() - start,
        "max_relative_energy_drift": mp.nstr(greatest_energy, 20),
        "max_angular_momentum_drift": mp.nstr(greatest_angular, 20),
    }


def decimal_grid():
    return [mp.mpf(i) / 100 for i in range(4501)]


def run_kozai(dps):
    mp.mp.dps = dps
    degree, target = {106: (66, "1e-102"), 122: (74, "1e-118")}[dps]
    initial_path = EVIDENCE / "initial.json"
    checkpoints, metadata = trajectory(load(initial_path), decimal_grid(), degree, mp.mpf(target))
    result = {
        "evidence": {
            "initial_sha256": sha256(initial_path),
            "freeze_executable_sha256": sha256(EVIDENCE / "freeze_initial"),
            "freeze_source_sha256": sha256(ROOT / "reference" / "freeze_initial.c"),
            "archived_source_sha256": sha256(ROOT / "stock" / "src_c" / "nodal_symplectic_3body.c"),
            "oracle_source_sha256": sha256(Path(__file__)),
            "python_version": sys.version.split()[0],
            "mpmath_version": mp.__version__,
            "mpmath_backend": mp.libmp.BACKEND,
        },
        "metadata": metadata,
        "checkpoints": checkpoints,
    }
    write(EVIDENCE / f"reference_{dps}.json", result)
    print(json.dumps(metadata, indent=2))


def configure_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dps", type=int, choices=(106, 122))
    return parser


if __name__ == "__main__":
    run_kozai(configure_parser().parse_args().dps)
