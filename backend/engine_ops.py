"""Adapters shared by the isolated workbench workers."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from . import gpu


ROOT = Path(os.environ.get("RENIGMA_WORKBENCH_ROOT", Path(__file__).resolve().parents[1])).resolve()
NATIVE = ROOT / "native" / "build"
VENDOR = {
    "layered": ROOT / "vendor" / "layered" / "src",
    "analysis": ROOT / "vendor" / "analysis",
    "renigma": ROOT / "vendor" / "renigma" / "python",
    "planar": ROOT / "vendor" / "planar",
}


def json_ready(value):
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if is_dataclass(value):
        return json_ready(asdict(value))
    return value


def write_json(path: Path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(json_ready(value), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return path


def _input(inputs: dict, *names: str, required: bool = False) -> Path | None:
    for name in names:
        if name in inputs and inputs[name] not in (None, ""):
            value = inputs[name]
            if not isinstance(value, str):
                raise ValueError(f"input {name!r} must be a path string")
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"input {name!r} was not found: {path}")
            return path
    if required:
        raise ValueError(f"an input path is required for {names[0]!r}")
    return None


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def _finite(value, name, minimum=None, maximum=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value) or (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        raise ValueError(f"{name} is outside its supported range")
    return value


def _flag(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def layered(operation, inputs, params, out):
    from network_engine.kernel import Mode, run
    from network_engine.kernel.io import load_npz, load_spec, save_npz, save_spec
    from network_engine.viewer import build_html
    from network_engine.viewer.demo import example_gaps_and_switch, example_guide, example_nine_axis
    from network_engine.kernel.pipeline import data_from_streams, spec_from_streams

    spec_path = _input(inputs, "spec")
    data_path = _input(inputs, "data", "file")
    if bool(spec_path) != bool(data_path):
        raise ValueError("Layered analysis needs both spec.json and data.npz, or a synthetic example")
    synthetic = spec_path is None
    if synthetic:
        demo = params.get("example", "gaps")
        choices = {"gaps": example_gaps_and_switch, "guide": example_guide, "nine_axis": example_nine_axis}
        if demo not in choices:
            raise ValueError("example must be gaps, guide, or nine_axis")
        label, data, spec, mode = choices[demo]()[0]
        spec = dict(spec)
        if isinstance(data, (list, tuple)):
            spec.setdefault("streams", spec_from_streams(data))
            data = data_from_streams(data)
        if isinstance(mode, dict):
            spec["mode"] = mode
        spec_path, data_path = out / "spec.json", out / "data.npz"
        save_npz(str(data_path), data)
        save_spec(str(spec_path), spec)
    else:
        label = str(params.get("label", data_path.stem))
        spec, data = load_spec(str(spec_path)), load_npz(str(data_path))
        mode = None

    mode_path = _input(inputs, "mode")
    overrides = params.get("mode")
    if mode_path:
        if overrides is not None:
            raise ValueError("use either a mode file or mode parameters")
        overrides = json.loads(mode_path.read_text(encoding="utf-8-sig"))
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("mode overrides must be a JSON object")
    if params.get("preset"):
        overrides = dict(overrides or {})
        overrides.pop("preset", None)
        mode = Mode.preset(params["preset"], **overrides)
    elif overrides is not None:
        mode = Mode.from_dict(overrides)

    result = run(data, spec, mode)
    result.save(str(out))
    result.save_involvement(str(out), label)
    viewer = out / "viewer.html"
    build_html([str(out)], str(viewer), [label])
    artifacts = {name: out / filename for name, filename in {
        "summary": "summary.json", "mode": "mode.json", "arrays": "arrays.npz",
        "involvement": "involvement.json", "viewer": "viewer.html",
    }.items()}
    if synthetic:
        artifacts.update({"spec": spec_path, "data": data_path})
    summary = dict(result.summary)
    summary.update({"synthetic": synthetic, "label": label})
    return summary, artifacts


def _analysis_sources(inputs, params):
    from network_engine.inbound import RawSpec
    from network_engine.synthetic import coupled_subsystems

    data_path = _input(inputs, "data", "file", "dataset")
    if not data_path:
        rows = _integer(params.get("rows", 180), "rows", 64, 200_000)
        seed = _integer(params.get("seed", 20261110), "seed", 0, 2**32 - 1)
        return coupled_subsystems(n=rows, seed=seed), {"label": "Synthetic coupled subsystems", "synthetic": True}

    info = {"label": data_path.name, "synthetic": False, "quarantined_channels": []}
    if data_path.suffix.lower() == ".npz":
        sources = {}
        with np.load(data_path, allow_pickle=False) as data:
            axes = {n[:-2]: n for n in data.files if n.endswith("/t")}
            axis = next((key for key in ("t", "time", "timestamp") if key in data.files), None)
            for name in data.files:
                if name == axis or name in axes.values() or name.endswith("__present"):
                    continue
                values = np.asarray(data[name], dtype=np.float64)
                if values.ndim != 1:
                    raise ValueError(f"analysis channel {name!r} must be a scalar series")
                local_axis = axes.get(name.rpartition("/")[0], axis)
                index = data[local_axis] if local_axis else np.arange(len(values), dtype=np.float64)
                sources[name] = (index, values, data[f"{name}__present"] if f"{name}__present" in data.files else None)
    elif data_path.suffix.lower() in {".csv", ".las", ".wits", ".rec", ".txt"}:
        from network_gui.controllers.loader import DatasetLoader

        loaded = DatasetLoader.load(data_path)
        info["quarantined_channels"] = [_check_dict(item) for item in loaded.quarantined]
        sources = {name: (loaded.timestamps, values, None) for name, values in loaded.active_channels.items()}
    else:
        raise ValueError("analysis input must be a CSV, LAS, WITS, or NPZ file")

    selected = params.get("channels", list(sources))
    if not isinstance(selected, list) or not all(isinstance(name, str) and name in sources for name in selected):
        raise ValueError("channels must be a list of existing channel names")
    if len(selected) != len(set(selected)):
        raise ValueError("channel names may appear only once")
    expected = {}
    excluded = {}
    for name in selected:
        index, values, present = sources[name]
        if np.shape(index) != np.shape(values):
            raise ValueError(f"timestamp count differs from values on {name!r}")
        if np.any(np.isinf(values)):
            raise ValueError(f"infinite readings in {name!r}")
        if present is not None:
            if np.shape(present) != np.shape(values) or present.dtype.kind != "b":
                raise ValueError(f"presence mask for {name!r} must be a boolean series matching its values")
            if np.any(present & ~np.isfinite(values)):
                raise ValueError(f"presence mask for {name!r} marks missing values as observed")
        else:
            present = np.isfinite(values)
        expected[name] = RawSpec(values=values[present], index=np.asarray(index)[present])
        excluded[name] = int(len(values) - np.count_nonzero(present))
    info["missing_by_channel"] = excluded
    return expected, info


def _check_dict(check):
    return check.as_dict() if hasattr(check, "as_dict") else check


def _finite_diffusion_checks(affinity, metrics, seed):
    degrees = affinity.sum(axis=1)
    transitions, full = metrics["transition"], metrics["full_coordinates"]
    worst = 0.0
    for i, j in np.random.default_rng(seed).integers(0, len(affinity), size=(8, 2)):
        lhs = float(np.sum((full[i] - full[j]) ** 2))
        rhs = float(np.sum((transitions[i] - transitions[j]) ** 2 / degrees))
        worst = max(worst, abs(lhs - rhs) / max(rhs, 1e-12))
    checks = {
        "eigenvalues_bounded_prop_20_1": bool(np.max(np.abs(metrics["eigenvalues"])) <= 1.0 + 1e-9),
        "first_eigenvector_constant": metrics["stationary_spread"] < 1e-6,
        "diffusion_distance_identity_prop_20_2": worst < 1e-6,
        "normalized_eigen_residual": metrics["eigen_residual"] < 1e-10,
    }
    return [{"name": name, "passed": passed} for name, passed in checks.items()], worst


def _analysis_sheaf(inputs, out):
    from network_engine.sheaf import ProcessGraph, build_toy_bead_chain_sheaf, verify_loop_closure

    source = _input(inputs, "data", "file", "dataset")
    if source:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        graph = ProcessGraph()
        for name, structure in payload["states"].items():
            graph.add_state(name, structure)
        for edge in payload["operations"]:
            graph.add_operation(
                edge["id"], edge["source"], edge["target"], edge["label"],
                edge["mapping"], barrier_cost=_finite(edge.get("barrier_cost", 0), "barrier_cost", 0),
            )
        path_a, path_b, negative_path = payload["path_a"], payload["path_b"], payload.get("negative_path")
    else:
        graph, path_a, path_b, negative_path = build_toy_bead_chain_sheaf()
    result = {"synthetic": not source, "label": source.name if source else "Synthetic process paths",
              "path_a": path_a, "path_b": path_b, "closure": verify_loop_closure(graph, path_a, path_b).to_dict()}
    if negative_path is not None:
        result["negative_control"] = verify_loop_closure(graph, path_a, negative_path).to_dict()
    return result, {"analysis": write_json(out / "analysis.json", result)}


def analysis(operation, inputs, params, out, cuda):
    from network_engine import affinity as aff, spectral
    from network_engine.inbound import configure

    if operation == "sheaf":
        return _analysis_sheaf(inputs, out)

    sources, origin = _analysis_sources(inputs, params)
    alignment = params.get("alignment", "hold" if origin["synthetic"] else "intersect")
    ensemble = configure(sources, alignment=alignment,
                         calibration_frac=_finite(params.get("calibration_frac", 0.70), "calibration_frac", 0.4, 0.9))
    summary = {**origin, "channels": list(ensemble.ids), "rows": ensemble.n_rows,
               "calibration_rows": ensemble.n_calibration, "alignment": alignment, "checks": {"inbound": [
                   check.as_dict() for check in ensemble.all_checks]}, "ensemble": ensemble.summary()}

    modes = {n.id: n.mode for n in ensemble.nodes}
    arrays = {"time": ensemble.frame_index, "calibration": ensemble.calibration,
              "modes": np.column_stack(list(modes.values()))}
    if operation == "multiscale":
        from network_engine.multiscale import exhaustive_scale_search

        scales = params.get("scales", [1, 2, 4, 8, 16, 32])
        if not isinstance(scales, list) or not scales or len(set(scales)) != len(scales):
            raise ValueError("scales must be a non-empty list of distinct integers")
        scales = [_integer(scale, "scale", 1, ensemble.n_rows) for scale in scales]
        results = exhaustive_scale_search(modes, scales=scales)
        peaks = [
            {"pair": list(peak.pair), "scale_samples": peak.scale_seconds, "r_raw": peak.r_raw,
             "r_scale": peak.r_scale, "gain": peak.gain, "is_locked": peak.is_locked}
            for peak in results.peak_results.values()
        ]
        summary["multiscale"] = {"scales": sorted(scales), "scale_unit": "samples", "evaluations": results.evaluations_count,
                                 "channels": list(results.channel_index), "peaks": peaks}
        arrays.update({f"correlation_{scale}": matrix for scale, matrix in results.correlation_matrices.items()})
    elif operation == "involvement":
        from network_engine.involvement import compute_involvement_trajectories

        subsets = params.get("subsets")
        if subsets is None and origin["synthetic"]:
            from network_engine.involvement.trajectories import SUBSET_NAMES

            subsets = dict(zip(SUBSET_NAMES, [list(ensemble.ids[i::5]) for i in range(5)], strict=True))
        trajectory = compute_involvement_trajectories(
            modes, ensemble.frame_index, subsets=subsets,
            window_size=_integer(params.get("window", 32), "window", 1, ensemble.n_rows),
        )
        summary["involvement"] = {"channels_by_subset": subsets, "mean_weights": {
            name: float(weights.mean()) if len(weights) else 0.0 for name, weights in trajectory.weights.items()
        }}
        arrays.update({f"involvement_{name}": weights for name, weights in trajectory.weights.items()})
    else:
        ridge = _finite(params.get("ridge", params.get("lam", 0.1)), "ridge", 1e-15)
        family = "precision" if operation == "precision" else params.get("affinity", "precision")
        if family not in {"precision", "mi", "geometry", "homology"}:
            raise ValueError("affinity must be precision, mi, geometry, or homology")
        if family == "precision" and cuda:
            affinity, residual, min_eigenvalue = gpu.precision(arrays["modes"][ensemble.calibration], ridge, cuda)
            checks = spectral.check_symmetric_affinity(affinity, 1.0)
            checks = [_check_dict(check) for check in checks] + [
                {"name": "precision_inversion_residual", "passed": residual < 1e-8, "value": residual},
                {"name": "positive_definite_precision", "passed": min_eigenvalue > 0, "value": min_eigenvalue},
            ]
        else:
            functions = {"precision": lambda: aff.precision_partial(ensemble, lam=ridge),
                         "mi": lambda: aff.mi_affinity(ensemble), "geometry": lambda: aff.geometry_affinity(ensemble),
                         "homology": lambda: aff.homological_affinity(ensemble)}
            affinity, checks = functions[family]()
            checks = [_check_dict(check) for check in checks]
        summary.update({"affinity_family": family, "affinity": affinity})
        summary["checks"]["affinity"] = checks
        arrays["affinity"] = affinity

        if operation == "diffusion":
            dimensions = _integer(params.get("dimensions", 2), "dimensions", 1, ensemble.n_nodes - 1)
            time = _integer(params.get("diffusion_time", 1), "diffusion_time", 1, 128)
            if cuda:
                if spectral.count_components(affinity) != 1:
                    raise ValueError("CUDA diffusion requires a connected affinity")
                coordinates, metrics = gpu.diffusion(affinity, dimensions, time, cuda)
                checks, worst = _finite_diffusion_checks(affinity, metrics, int(params.get("seed", 0)))
                summary["diffusion_metrics"] = {"eigenvalues": metrics["eigenvalues"],
                                                 "eigen_residual": metrics["eigen_residual"],
                                                 "distance_identity_error": worst}
            else:
                transition, checks_transition = spectral.subsystem_transition(affinity)
                coordinates, checks_diffusion = spectral.subsystem_diffusion_map(affinity, transition, t=time, p=dimensions)
                checks = [_check_dict(check) for check in checks_transition + checks_diffusion]
            summary["checks"]["diffusion"] = checks
            summary["coordinates"] = arrays["coordinates"] = coordinates
        elif operation in {"analyze", "hierarchy"}:
            from network_engine.hierarchy import build_4level_hierarchy

            threshold = _finite(params.get("edge_threshold", 0.25), "edge_threshold", 0, 1)
            rows, cols = np.nonzero(np.triu((affinity >= threshold) & (affinity > 0), 1))
            ids = ensemble.ids
            edges = [(ids[i], ids[j]) for i, j in zip(rows, cols, strict=True)]
            hierarchy = build_4level_hierarchy(ids, edges)
            laplacian, checks = spectral.subsystem_laplacian(affinity)
            summary["hierarchy"] = [
                {"level": i, "nodes": level.elements_count, "edges": level.couplings_count, "degree_cv": level.degree_cv}
                for i, level in enumerate(hierarchy)
            ]
            summary["checks"]["laplacian"] = [_check_dict(check) for check in checks]
            summary["edges"] = edges
            arrays["laplacian"] = laplacian

    np.savez_compressed(out / "analysis.npz", **arrays)
    return summary, {"analysis": write_json(out / "analysis.json", summary), "arrays": out / "analysis.npz"}


def _renigma_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        headers = next(reader, [])
        if not headers or len(headers) != len(set(headers)):
            raise ValueError("Renigma CSV needs a header with distinct stream names")
        skip_index = headers[0].strip().lower() in {"step", "time", "date", "timestamp", "index"}
        names = headers[1:] if skip_index else headers
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"Renigma CSV row {reader.line_num} has the wrong field count")
            values = [float(cell) if cell.strip() else float("nan") for cell in row[int(skip_index):]]
            if any(math.isinf(value) for value in values):
                raise ValueError(f"Renigma CSV row {reader.line_num} contains an infinite reading")
            rows.append(values)
    if not 1 <= len(names) <= 32 or len(rows) < 2:
        raise ValueError("Renigma needs 1 to 32 streams and at least two data rows")
    return names, rows


def renigma(operation, inputs, params, out):
    from renigma_sdk import RenigmaAdaptiveEngine, VALUE_MODE_MAP, run_orbitlock_probe, run_veriseam_probe

    if operation in {"orbitlock", "veriseam"}:
        if inputs:
            raise ValueError(f"{operation} is an archived native fixture and does not accept an input file")
        if operation == "orbitlock":
            summary = run_orbitlock_probe(_finite(params.get("dt_sec", 3600.0), "dt_sec", 1e-6))
            if summary.get("status", 0) != 0:
                raise RuntimeError(f"native OrbitLock returned status {summary['status']}")
        else:
            summary = run_veriseam_probe(_flag(params.get("paraphrase_attack", True), "paraphrase_attack"))
        summary["synthetic"] = True
    else:
        path = _input(inputs, "data", "csv", "file")
        demo = path is None
        path = path or ROOT / "vendor" / "renigma" / "data" / "sample_26stream_regime.csv"
        names, rows = _renigma_rows(path)
        objective = params.get("objective", "sharpe_calmar")
        if objective not in VALUE_MODE_MAP:
            raise ValueError(f"unknown Renigma objective {objective!r}")
        engine = RenigmaAdaptiveEngine(
            n_streams=len(names), objective=objective,
            coupling_tier=_integer(params.get("coupling_tier", 6), "coupling_tier", 1, 6),
        )
        include_heatmap = _flag(params.get("include_heatmap", False), "include_heatmap")
        summary = engine.run_walkforward(rows, include_heatmap=include_heatmap)
        summary.update({"synthetic": demo, "label": "Synthetic Renigma sample" if demo else path.name,
                        "streams": names, "rows": len(rows), "objective": objective})
    return summary, {"renigma": write_json(out / "renigma.json", summary)}


def _native_program(name):
    executable = NATIVE / name
    if not executable.is_file():
        raise FileNotFoundError(f"native program {name} is missing. Run the corresponding build script.")
    return executable


def _child(command, *, stdin=None):
    return subprocess.run(list(map(str, command)), input=stdin, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=False)


SPATIAL_DEMO = {
    "G": 1.0, "mass": [1.125, 0.75, 1.875], "end_time": 0.6,
    "q": [[1.25, -0.625, 0.25], [0.625, -0.375, 0.5], [1.875, 0.625, -0.5]],
    "p": [[-0.125, 0.1875, 0.125], [0.25, 0.0625, -0.125], [0.0625, 0.25, -0.1875]],
}


def spatial(operation, inputs, params, out):
    path = _input(inputs, "data", "initial", "file")
    if path and "state" in params:
        raise ValueError("provide a spatial state file or inline state, not both")
    if path:
        state = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        state = params.get("state", SPATIAL_DEMO)
    if not isinstance(state, dict):
        raise ValueError("spatial state must be an object containing G, mass, end_time, q and p")
    mass = np.asarray(state.get("mass", state.get("masses")), dtype=np.float64)
    q, p = [np.asarray(state.get(key), dtype=np.float64) for key in ("q", "p")]
    if mass.shape != (3,) or not np.isfinite(mass).all() or not (mass > 0.0).all():
        raise ValueError("spatial mass must contain three finite positive masses")
    if q.shape != (3, 3) or p.shape != (3, 3) or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError("spatial q and p must contain three finite 3D vectors each")
    constant = _finite(state.get("G", 1.0), "G", np.finfo(np.float64).tiny)
    end = _finite(params.get("end_time", state.get("end_time", 0.6)), "end_time", np.finfo(np.float64).tiny)
    steps = _integer(params.get("steps", 120), "steps", 1, 1_000_000)
    trace = _flag(params.get("trace", True), "trace")
    if trace and steps > 20_000:
        raise ValueError("spatial trace is limited to 20,000 checkpoints; use summary mode for larger runs")
    selector = params.get("selector", "geometry")
    if selector not in {"full", "radius", "geometry", "conditional", "cartesian"}:
        raise ValueError("selector must be full, radius, geometry, conditional, or cartesian")
    start = {"G": constant, "mass": mass, "end_time": end, "q": q, "p": p}
    values = [constant, *mass, end, *q.ravel(), *p.ravel()]
    command = [_native_program("spatial-runner.exe"), "orbit", selector, steps, "trace" if trace else "summary"]
    finished = _child(command, stdin=" ".join(format(value, ".17g") for value in values) + "\n")
    try:
        summary = json.loads(finished.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"spatial native program failed: {finished.stderr.strip() or finished.returncode}") from exc
    if finished.returncode or not summary.get("ok"):
        raise RuntimeError(f"spatial step failed at {summary.get('failed_at')} (status {summary.get('status')})")
    summary.update({"synthetic": path is None and "state" not in params, "initial": start, "steps": steps,
                    "selector": selector})
    result_file = write_json(out / "trajectory.json", summary)
    return summary, {"trajectory": result_file}


PLANAR_DEMO = [(0.5, np.sqrt(3.0) / 2.0), (0.25, 0.9), (0.7, 0.5), (1.1, 1.25)]


def _planar_points(inputs, params):
    path = _input(inputs, "data", "csv", "file")
    if path and "points" in params:
        raise ValueError("provide a planar CSV or inline points, not both")
    if path:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != ["id", "x", "y"]:
                raise ValueError("planar CSV header must be id,x,y")
            points = []
            for row in reader:
                if len(row) != 3 or not row[0].isascii() or not row[0].isdecimal():
                    raise ValueError(f"invalid planar CSV row {reader.line_num}")
                points.append((int(row[0]), _finite(row[1], "x"), _finite(row[2], "y")))
    else:
        pairs = params.get("points", PLANAR_DEMO)
        if not isinstance(pairs, list) or any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise ValueError("planar points must be a list of [x,y] pairs")
        points = [(i, _finite(x, "x"), _finite(y, "y")) for i, (x, y) in enumerate(pairs)]
    if not points or any(i >= 2**64 for i, _, _ in points) or len({i for i, _, _ in points}) != len(points):
        raise ValueError("planar data requires at least one point, with distinct unsigned 64-bit ids")
    return points, path is None and "points" not in params


def _planar_gpu(points, output, cuda, *, horizon, rtol, atol, max_step, coordinates):
    path = output / "planar-input.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "x", "y"])
        writer.writerows(points)
    result = output / "planar.csv"
    process = _child([_native_program("solver.exe"), path, result, "--device", cuda.index,
                      "--horizon", horizon, "--rtol", rtol, "--atol", atol, "--hmax", max_step,
                      "--coordinates", coordinates])
    if process.returncode:
        raise RuntimeError(f"CUDA solver failed: {process.stderr.strip() or process.returncode}")
    with result.open(encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            rows.append({
                "id": int(row["id"]), "label": int(row["label"]), "time": float(row["time"]),
                "min_r": float(row["min_r"]), "force_evaluations": int(row["evals"]),
                "energy_error": float(row["energy_error"]), "chart_entries": int(row["chart_entries"]),
                "chart_exits": int(row["chart_exits"]), "max_lc_residual": float(row["max_lc_residual"]),
                "q": [[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(1, 4)],
                "v": [[float(row[f"vx{i}"]), float(row[f"vy{i}"])] for i in range(1, 4)],
            })
    if [row["id"] for row in rows] != [p[0] for p in points]:
        raise RuntimeError("CUDA solver output did not match the requested point IDs")
    return rows, {"planar_csv": result, "planar_input": path}


def _planar_cpu(points, *, horizon, rtol, atol, max_step):
    from reference import close_margin, initial_state, integrate

    rows = []
    for ident, x, y in points:
        start = initial_state(x, y)
        if close_margin(0.0, start) <= 0:
            label, time, state = 4, 0.0, start
        else:
            label, time, state = integrate((x, y), horizon=horizon, rtol=rtol, atol=atol, max_step=max_step)
        rows.append({"id": ident, "label": label, "time": time, "q": np.reshape(state[:6], (3, 2)),
                     "v": np.reshape(state[6:], (3, 2))})
    return rows


def planar(operation, inputs, params, out, cuda):
    if operation == "verify":
        if not cuda:
            raise gpu.BackendUnavailable("the isolated binary-close-pass CUDA fixture needs a CUDA device")
        process = _child([_native_program("solver.exe"), "--verify-lc", "--device", cuda.index])
        if process.returncode:
            raise RuntimeError(f"CUDA fixture failed: {process.stderr.strip() or process.stdout.strip()}")
        summary = json.loads(process.stdout)
        return summary, {"verification": write_json(out / "verification.json", summary)}

    points, demo = _planar_points(inputs, params)
    horizon = _finite(params.get("horizon", 4.0), "horizon", 1e-12)
    rtol = _finite(params.get("rtol", 1e-9), "rtol", 1e-15)
    atol = _finite(params.get("atol", 1e-11), "atol", 1e-15)
    max_step = _finite(params.get("hmax", 0.04), "hmax", 1e-12)
    coordinates = params.get("coordinates", "levi-civita")
    if coordinates not in {"edge", "levi-civita"}:
        raise ValueError("planar coordinates must be edge or levi-civita")
    settings = {"horizon": horizon, "rtol": rtol, "atol": atol, "max_step": max_step}
    if cuda:
        rows, artifacts = _planar_gpu(points, out, cuda, coordinates=coordinates, **settings)
    else:
        rows = _planar_cpu(points, **settings)
        artifacts = {}
    for row, (_, x, y) in zip(rows, points, strict=True):
        row["point"] = [x, y]
    summary = {"synthetic": demo, "sample_count": len(points), "label_counts": dict(Counter(row["label"] for row in rows)),
               "trajectories": rows, "coordinates": coordinates if cuda else "body", "coordinates_requested": coordinates,
               "model": "equal-mass planar free fall, G=1, initially at rest", **settings}
    artifacts["trajectory"] = write_json(out / "trajectories.json", summary)
    return summary, artifacts
