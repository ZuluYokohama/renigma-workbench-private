"""Offline results viewer: one self-contained HTML page, no internet, no tracking.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _read(*p):
    with open(os.path.join(HERE, *p), encoding="utf-8") as fh:
        return fh.read()


def _script_safe(s: str) -> str:
    return s.replace("</", "<\\/")


def load_out(out_dir: str, label: str | None = None) -> dict:
    """Read involvement.json from a result folder (written by run/save)."""
    p = os.path.join(out_dir, "involvement.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found - re-run the folder with the current version so it writes involvement.json")
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    d["label"] = label or d.get("label") or os.path.basename(os.path.normpath(out_dir))
    return d


def build_html(outs, output: str = "viewer.html", labels=None) -> str:
    labels = list(labels or [])
    runs = [load_out(o, labels[i] if i < len(labels) else None) for i, o in enumerate(outs)]
    html = _read("template.html")
    parts = {"/*CSS*/": _read("app.css"),
             "/*PLOTLY*/": _script_safe(_read("vendor", "plotly-cartesian.min.js")),
             "/*CYTOSCAPE*/": _script_safe(_read("vendor", "cytoscape.min.js")),
             "/*DATA*/": _script_safe(json.dumps(runs, allow_nan=False, separators=(",", ":"))),
             "/*APP*/": _read("app.js")}
    for k, v in parts.items():
        i = html.index(k)
        html = html[:i] + v + html[i + len(k):]
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(html)
    return output


def serve(path: str, port: int = 8765) -> None:
    """Serve the one page on 127.0.0.1 only (this computer). Ctrl+C to stop."""
    import http.server
    import functools
    d, name = os.path.split(os.path.abspath(path))

    class H(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/" + name):
                self.send_error(404)
                return
            self.path = "/" + name
            return super().do_GET()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=d))
    print(f"open http://127.0.0.1:{port}/  (this computer only; Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
