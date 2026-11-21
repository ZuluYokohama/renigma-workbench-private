"""Installed command-line entry point for the spatial relationship analysis."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .affinity import precision_partial
from .inbound import RawSpec, configure
from .synthetic import coupled_subsystems


def _sources(path):
    with np.load(path, allow_pickle=False) as archive:
        axis = next((name for name in ("t", "time", "timestamp") if name in archive.files), None)
        observed = {}
        for name in archive.files:
            if name == axis or name.endswith("__present"):
                continue
            values = np.asarray(archive[name], dtype=np.float64)
            if values.ndim != 1 or np.isinf(values).any():
                raise ValueError(f"{name!r} must be a scalar series without infinite readings")
            indices = np.asarray(archive[axis], dtype=np.float64) if axis else np.arange(len(values))
            mask_name = f"{name}__present"
            present = archive[mask_name] if mask_name in archive.files else np.isfinite(values)
            if indices.shape != values.shape or present.shape != values.shape or present.dtype.kind != "b":
                raise ValueError(f"axis or presence mask does not match {name!r}")
            if np.any(present & ~np.isfinite(values)):
                raise ValueError(f"presence mask marks missing readings on {name!r}")
            observed[name] = RawSpec(values=values[present], index=indices[present])
        return observed


def main(argv=None):
    cli = argparse.ArgumentParser(description="Compute regularized precision affinity between measured series.")
    cli.add_argument("data", type=Path, nargs="?", help="NPZ containing one named array per channel")
    cli.add_argument("-o", "--output", type=Path, help="Write JSON to this file instead of stdout")
    cli.add_argument("--ridge", type=float, default=0.1, help="Positive covariance regularization")
    args = cli.parse_args(argv)
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        cli.error("--ridge must be finite and positive")
    synthetic = args.data is None
    try:
        sources = coupled_subsystems() if synthetic else _sources(args.data)
        ensemble = configure(sources, alignment="hold" if synthetic else "intersect")
        affinity, checks = precision_partial(ensemble, lam=args.ridge)
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        cli.error(str(exc))
    result = {
        "synthetic": synthetic,
        "operation": "precision",
        "channels": list(ensemble.ids),
        "rows": ensemble.n_rows,
        "ridge": args.ridge,
        "affinity": affinity.tolist(),
        "checks": [check.as_dict() for check in checks],
    }
    document = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(document + "\n", encoding="utf-8")
    else:
        print(document)
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
