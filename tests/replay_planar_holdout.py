"""Run a new planar binary against the frozen benchmark cohort and oracle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "planar"
FROZEN = VENDOR / "evidence" / "holdout"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from backend.gpu import get_device
from holdout import cardinal, exact_rows, key, weighted
import study as core


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_inputs():
    files = ["cohort.csv", "protocol.json", "scoring_centers.csv", "strict_gpu_predictions.csv",
             "oracle/labels.csv", "oracle/manifest.json", "summary.json"]
    files.extend(f"grid_{grid}/outcome_grids.npz" for grid in (1, 2, 3))
    manifest = dict(line.split(maxsplit=1)[::-1] for line in (VENDOR / "SHA256SUMS").read_text().splitlines())
    hashes = {}
    for name in files:
        digest = core.digest(FROZEN / name)
        if digest != manifest[f"evidence/holdout/{name}"]:
            raise ValueError(f"frozen evidence hash mismatch: {name}")
        hashes[name] = digest

    protocol = _json(FROZEN / "protocol.json")
    for name in ("cuda/solver.cu", "cuda/levi_civita.hpp", "study.py", "holdout.py"):
        if core.digest(VENDOR / name) != protocol["source_sha256"][name]:
            raise ValueError(f"frozen protocol source hash mismatch: {name}")
    for name, expected in protocol["cohort_sha256"].items():
        if hashes[name] != expected:
            raise ValueError(f"frozen cohort hash mismatch: {name}")
    oracle = _json(FROZEN / "oracle" / "manifest.json")
    if oracle["cohort_sha256"] != hashes["cohort.csv"] or oracle["points"] != protocol["oracle_unique_points"]:
        raise ValueError("frozen oracle manifest and cohort disagree")

    cohort = {key(row): (float(row["x"]), float(row["y"])) for row in core.read_csv(FROZEN / "cohort.csv")}
    if len(cohort) != protocol["oracle_unique_points"]:
        raise ValueError("incorrect number of oracle coordinates")
    centers = core.read_csv(FROZEN / "scoring_centers.csv")
    points = {key(row): (float(row["x"]), float(row["y"])) for row in centers}
    if len(points) != protocol["centers"] or any(cohort.get(coord) != point for coord, point in points.items()):
        raise ValueError("scoring coordinates must preserve the frozen cohort exactly")
    oracle_rows = exact_rows(FROZEN / "oracle" / "labels.csv", cohort)
    old_labels = exact_rows(FROZEN / "strict_gpu_predictions.csv", points)
    return protocol, hashes, centers, points, oracle_rows, old_labels


def run_strict(protocol, points, binaries, device, output):
    engine = core.Study(output / "native", binaries, device, protocol["base"], protocol["horizon"],
                        protocol["gpu"]["coordinates"])
    results, timings = {}, []
    for grid in (1, 2, 3):
        grid_points = {coord: point for coord, point in points.items() if coord[0] == grid}
        tiers = []
        for name, settings in protocol["gpu"]["strict"]:
            result, seconds = engine.solve(f"grid_{grid}_{name}", grid_points, settings)
            tiers.append(result)
            timings.append({"grid": grid, "tier": name, "seconds": seconds, "force_evaluations": core.work(result)})
        for coord, first in tiers[0].items():
            second = tiers[1][coord]
            limit = protocol["gpu"]["energy_drift_limit"]
            flags = [result.label == 5 or not math.isfinite(result.energy_error) or result.energy_error > limit
                     for result in (first, second)]
            label = first.label if first.label == second.label and not any(flags) else 5
            results[coord] = (label, first, second)

    columns = ("grid", "i", "j", "x", "y", "label", "p13_label", "p14_label", "p13_evals", "p14_evals",
               "p13_time", "p14_time", "p13_energy", "p14_energy")
    core.write_csv(output / "strict_gpu_predictions.csv", columns, (
        (*coord, *points[coord], label, first.label, second.label, first.evals, second.evals,
         first.time, second.time, first.energy_error, second.energy_error)
        for coord, (label, first, second) in results.items()
    ))
    return results, timings


def score(centers, oracle_rows, old_labels, actual, output):
    maps = {}
    for grid in (1, 2, 3):
        with np.load(FROZEN / f"grid_{grid}" / "outcome_grids.npz", allow_pickle=False) as arrays:
            maps[grid] = arrays["adaptive"], arrays["uniform"]
    resolved = {coord: int(row["label"]) for coord, row in oracle_rows.items() if int(row["label"]) in range(5)}
    rows = []
    for row in centers:
        grid, i, j = coord = key(row)
        expected = resolved.get(coord, 5)
        neighbors = [resolved.get((grid, a, b), 5) for a, b in cardinal(i, j)]
        boundary = expected != 5 and any(label != expected and label != 5 for label in neighbors)
        adaptive, uniform = (int(grid_data[j, i]) for grid_data in maps[grid])
        old, live = int(old_labels[coord]["label"]), actual[coord][0]
        rows.append({"grid": grid, "i": i, "j": j, "stratum": row["stratum"],
                     "weight": int(row["population"]) / int(row["sampled"]),
                     "stable": int(expected != 5), "boundary": int(boundary), "reference_label": expected,
                     "frozen_adaptive_label": adaptive, "frozen_uniform_label": uniform,
                     "archived_strict_label": old, "live_strict_label": live,
                     "frozen_adaptive_match": int(adaptive == expected), "frozen_uniform_match": int(uniform == expected),
                     "archived_strict_match": int(old == expected), "live_strict_match": int(live == expected)})
    columns = list(rows[0])
    core.write_csv(output / "scored_centers.csv", columns, ([row[name] for name in columns] for row in rows))

    def accuracy(data):
        return {"frozen_adaptive_boundary": weighted(data, "frozen_adaptive_match", "boundary"),
                "frozen_uniform_boundary": weighted(data, "frozen_uniform_match", "boundary"),
                "archived_strict_agreement": weighted(data, "archived_strict_match", "stable"),
                "live_strict_agreement": weighted(data, "live_strict_match", "stable"),
                "live_vs_archived_label_changes": sum(row["live_strict_label"] != row["archived_strict_label"] for row in data)}

    pooled = accuracy(rows)
    original = _json(FROZEN / "summary.json")["pooled"]
    for live_field, old_field in (("frozen_adaptive_boundary", "adaptive_boundary"),
                                  ("frozen_uniform_boundary", "uniform_boundary"),
                                  ("archived_strict_agreement", "cpu_agreement")):
        if pooled[live_field] != original[old_field]:
            raise ValueError(f"frozen score failed to reproduce: {live_field}")
    per_grid = [{"grid": grid, **accuracy([row for row in rows if row["grid"] == grid])} for grid in (1, 2, 3)]
    return pooled, per_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "native" / "build")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "evidence" / "planar-fatbin-replay")
    args = parser.parse_args()
    binaries = args.bin.resolve(strict=True)
    decoder = get_device(args.device)
    binary = core.digest(binaries / "solver.exe")
    if args.out.exists():
        parser.error("replay output directory must be new")
    protocol, inputs, centers, points, oracle, old_labels = frozen_inputs()
    actual, timings = run_strict(protocol, points, binaries, args.device, args.out)
    pooled, per_grid = score(centers, oracle, old_labels, actual, args.out)
    rules = protocol["rules"]
    gates = {
        "live_strict_gpu_agreement": all(g["live_strict_agreement"]["cases"] >= rules["minimum_stable_per_grid"]
                                         for g in per_grid) and pooled["live_strict_agreement"]["agreement"] >= rules["cpu"],
        "frozen_adaptive_boundary_rescore": all(g["frozen_adaptive_boundary"]["cases"] >= rules["minimum_boundaries_per_grid"]
                                                for g in per_grid) and pooled["frozen_adaptive_boundary"]["agreement"] >= rules["boundary"],
    }
    evidence = {
        "purpose": "Fresh packaged CUDA strict validation against frozen independent binary128 labels. Adaptive and uniform maps are rescored from the archive.",
        "horizon": protocol["horizon"], "close_separation": protocol["close_separation"],
        "device": decoder.describe("planar-levi-civita-strict"), "binary_sha256": binary,
        "archived_binary_sha256": protocol["binary_sha256"]["solver.exe"], "input_sha256": inputs,
        "source_sha256": protocol["source_sha256"]["cuda/solver.cu"],
        "strict_predictions_sha256": core.digest(args.out / "strict_gpu_predictions.csv"),
        "scored_centers_sha256": core.digest(args.out / "scored_centers.csv"),
        "strict_timing_by_grid_and_tier": timings, "pooled": pooled, "grids": per_grid, "gates": gates,
    }
    path = args.out / "replay.json"
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "pooled": pooled, "evidence": str(path)}), flush=True)
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
