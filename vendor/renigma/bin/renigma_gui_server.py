#!/usr/bin/env python3
"""
Renigma v4.2 Local Workstation GUI Server
Serves `gui/renigma_command_studio.html` and exposes native C11 endpoints:
  GET  /api/v1/health
  POST /api/v1/walkforward
  POST /api/v1/orbitlock
  POST /api/v1/veriseam
"""

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from renigma_sdk import (  # noqa: E402
    RenigmaAdaptiveEngine,
    run_orbitlock_probe,
    run_veriseam_probe,
)


class RenigmaRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "gui"), **kwargs)

    def _send_json(self, obj: dict, code: int = 200) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.path = "/renigma_command_studio.html"
        elif self.path == "/api/v1/health":
            return self._send_json({
                "status": "ok",
                "engine": "librenigma_v4.so",
                "modules": ["ValueSearch_v4.2", "OrbitLock_v6.0", "VeriSeam_v3.0"],
                "zero_heap": True,
            })
        return super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/api/v1/walkforward":
            rows = body["returns"]
            n_streams = len(rows[0])
            eng = RenigmaAdaptiveEngine(
                n_streams=n_streams,
                n_sectors=int(body.get("n_sectors", min(6, n_streams))),
                sector_map=body.get("sector_map"),
                role_sign=body.get("role_sign"),
                objective=body.get("objective", "sharpe_calmar"),
                coupling_tier=int(body.get("coupling_tier", 6)),
                overrides=body.get("overrides"),
            )
            return self._send_json(eng.run_walkforward(rows, include_heatmap=bool(body.get("include_heatmap", True))))

        if self.path == "/api/v1/orbitlock":
            return self._send_json(run_orbitlock_probe(float(body.get("dt_sec", 3600.0))))

        if self.path == "/api/v1/veriseam":
            return self._send_json(run_veriseam_probe(bool(body.get("paraphrase_attack", True))))

        self.send_error(404, "Endpoint not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Renigma v4.2 Local Workstation Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), RenigmaRequestHandler)
    print(f"Renigma v4.2 Full Command Studio active at http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
