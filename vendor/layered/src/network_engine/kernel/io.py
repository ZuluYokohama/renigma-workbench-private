"""File input and output for the kernel (spec.json + data.npz in; summary.json, mode.json, arrays.npz out).
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import numpy as np


def load_spec(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_npz(path: str) -> dict:
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            if "/" not in k:
                raise ValueError(f"npz key {k!r}: expected '<stream>/<array>'")
            s, a = k.split("/", 1)
            out.setdefault(s, {})[a] = z[k]
    return out


def save_npz(path: str, data: dict) -> None:
    np.savez(path, **{f"{s}/{k}": np.asarray(v) for s, d in data.items() for k, v in d.items()})


def save_spec(path: str, spec: dict) -> None:
    from .pipeline import _jsonable
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(spec), fh, indent=1, sort_keys=True)
