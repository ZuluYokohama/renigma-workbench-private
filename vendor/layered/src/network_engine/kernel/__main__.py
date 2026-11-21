"""Command line: python -m network_engine.kernel run|presets|describe|view
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from network_engine.kernel import run, Mode, ModeError, OPERATORS, PRESETS  # noqa: E402
from network_engine.kernel.io import load_spec, load_npz  # noqa: E402


def _plugin(path):
    spec = importlib.util.spec_from_file_location(f"kernel_plugin_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m network_engine.kernel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("spec")
    r.add_argument("data")
    r.add_argument("-o", "--out", required=True)
    r.add_argument("--preset", help="preset mode; overrides spec['mode']")
    r.add_argument("--mode", help="mode JSON file; overrides spec['mode'] (combine with --preset as override)")
    r.add_argument("--plugin", action="append", default=[], help="python file that calls network_engine.kernel.register_map")
    v = sub.add_parser("view", help="build one offline HTML page to explore one or more result folders")
    v.add_argument("outs", nargs="+", help="result folder(s) written by 'run'")
    v.add_argument("-o", "--output", default="viewer.html")
    v.add_argument("--label", action="append", default=[], help="name shown for each folder (in order)")
    v.add_argument("--serve", action="store_true", help="also serve the page on this computer only (127.0.0.1)")
    v.add_argument("--port", type=int, default=8765)
    sub.add_parser("describe")
    sub.add_parser("presets")
    snt = sub.add_parser("spy-network-trace", help="run 127-session SPY network trace & 8D transformer evaluation")
    snt.add_argument("-o", "--out", default="spy_network_trace_summary.json")
    a = ap.parse_args(argv)
    if a.cmd == "describe":
        print(json.dumps([o.describe() for o in OPERATORS], indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "view":
        from network_engine.viewer import build_html, serve
        path = build_html(a.outs, a.output, labels=a.label)
        print(f"viewer -> {path}")
        if a.serve:
            serve(path, a.port)
        return 0
    if a.cmd == "spy-network-trace":
        from network_engine.spy_trace_cli_and_vv import run_spy_network_trace_pipeline
        rep = run_spy_network_trace_pipeline(out_json_path=a.out)
        print(f"spy-network-trace qualified={rep.mission_lab_qualified} -> {a.out}")
        return 0 if rep.mission_lab_qualified else 1
    if a.cmd == "presets":
        for p in sorted(PRESETS):
            print(p, Mode.preset(p).hash)
        return 0
    for p in a.plugin:
        _plugin(p)
    spec = load_spec(a.spec)
    mode = spec.get("mode")
    try:
        if a.preset or a.mode:
            over = {}
            if a.mode:
                with open(a.mode, encoding="utf-8") as fh:
                    over = json.load(fh)
                over.pop("preset", None) if a.preset else None
            mode = Mode.preset(a.preset, **over) if a.preset else Mode.from_dict(over)
        res = run(load_npz(a.data), spec, mode)
    except ModeError as e:
        print(f"ModeError: {e}", file=sys.stderr)
        return 2
    res.save(a.out)
    print(f"mode_hash={res.mode_hash} preset={res.summary['preset']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
