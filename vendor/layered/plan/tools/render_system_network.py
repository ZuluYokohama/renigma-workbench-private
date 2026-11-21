"""Render the system network (input -> output) as a hand-written SVG.

Graphviz is not installed on the box, so the layout is fixed by hand here.
The same NODES/EDGES table is written to system_network.json so the Page
draws the identical picture. Bounded loops only; no recursion; no eval.
"""
from __future__ import annotations

import json
import pathlib
from xml.sax.saxutils import escape

Node = tuple[str, int, int, int, int, str, bool, str, str, str, str]

OUT = pathlib.Path(__file__).resolve().parent.parent
W, H, BW, BH = 1580, 800, 170, 84
MAX_ITEMS = 64  # loop bound for every table below

TONE = {  # fill, stroke, label
    "BUILT": ("#e6f4ea", "#1e8e3e", "BUILT"),
    "DESIGNED": ("#e8f0fe", "#1a73e8", "DESIGNED"),
    "IDEA": ("#fef7e0", "#e37400", "IDEA"),
    "SOURCE": ("#f1f3f4", "#5f6368", "INPUT"),
}

# id, x, y, w, h, status, future(dashed), title, line1, line2, phases
NODES: list[Node] = [
    ("contract", 215, 40, 1340, 46, "DESIGNED", False, "Network contract bus (versioned, SemVer)",
     "one shared schema + the 5 states: ABSENT, GATED_OFF, ACTIVE, OUT_OF_RANGE, REFUSED", "", "P3"),
    ("prov", 215, 112, 1340, 46, "IDEA", False, "Precision & provenance lane",
     "float64 reference, error bounds, bit-depth and source hashes ride along every hop", "", "P4"),
    ("data", 20, 250, BW, BH, "SOURCE", False, "Data in", "files, logs, streams", "from any field", ""),
    ("intake", 215, 250, BW, BH, "BUILT", False, "Intake (M1)", "parse, units, gaps", "absent stays absent", "H2"),
    ("index", 410, 250, BW, BH, "BUILT", False, "Index & weights (M2)", "time / progress index", "value -> share of range", "H2"),
    ("relate", 605, 250, BW, BH, "BUILT", False, "Relations (M3)", "kernel: what moves", "together; 15/15 checks", "H1"),
    ("multi", 800, 250, BW, BH, "BUILT", False, "Multiscale (M4)", "short vs long stretches", "character of each signal", "H1"),
    ("dyn", 995, 250, BW, BH, "BUILT", False, "Dynamics & state (M5)", "links form, fade, break", "change finder untuned", "P1 P2"),
    ("tele", 1190, 250, BW, BH, "DESIGNED", False, "Telemetry out (M7)", "weights, states, events", "Arrow IPC / MCAP", "P5"),
    ("view", 1385, 250, BW, BH, "BUILT", False, "Viewer & listeners", "live readers of the", "telemetry stream", "H2"),
    ("align", 800, 410, BW, BH, "IDEA", False, "Two-view alignment", "memory vs surface", "network, drift", "P6"),
    ("sec", 995, 560, BW, BH, "IDEA", False, "Security", "sign, encrypt, rotate", "keys (NIST 800-57)", "P7"),
    ("export", 1190, 560, BW, BH, "BUILT", False, "Export & API (M8)", ".netpkg, API v0 built", "stable v1 designed", "P8"),
    ("model", 1385, 560, BW, BH, "IDEA", True, "Model handoff", "graph / language", "model reads the package", "L2"),
    ("ccore", 410, 560, BW, BH, "DESIGNED", True, "Future C core", "same contract,", "faster kernel", "L1"),
    ("spec", 605, 560, BW, BH, "IDEA", True, "Spectral view", "single-band picture", "(a representation)", "R1"),
]

# from, to, label, style: solid | dashed | feedback | bus
EDGES = [
    ("data", "intake", "", "solid"),
    ("intake", "index", "", "solid"),
    ("index", "relate", "", "solid"),
    ("relate", "multi", "", "solid"),
    ("multi", "dyn", "", "solid"),
    ("dyn", "tele", "", "solid"),
    ("tele", "view", "", "solid"),
    ("dyn", "sec", "run result", "solid"),
    ("sec", "export", "", "solid"),
    ("export", "model", "", "dashed"),
    ("tele", "align", "feedback", "feedback"),
    ("align", "relate", "", "feedback"),
    ("ccore", "relate", "swap in later", "dashed"),
    ("multi", "spec", "", "dashed"),
]


def _node(nid: str) -> Node:
    for n in NODES[:MAX_ITEMS]:
        if n[0] == nid:
            return n
    raise KeyError(nid)


def _anchor(n: Node, side: str) -> tuple[float, float]:
    x, y, w, h = n[1], n[2], n[3], n[4]
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y),
            "b": (x + w / 2, y + h)}[side]


def _edge_path(a: Node, b: Node, style: str) -> tuple[str, float, float]:
    if style == "feedback" and a[0] == "tele":
        (x1, y1), (x2, y2) = _anchor(a, "b"), _anchor(b, "r")
        return f"M{x1},{y1} C{x1},{y2} {x1 - 60},{y2} {x2},{y2}", (x1 + x2) / 2 + 60, y2 - 8
    if style == "feedback":
        (x1, y1), (x2, y2) = _anchor(a, "l"), _anchor(b, "b")
        return f"M{x1},{y1} C{x2},{y1} {x2},{y1} {x2},{y2}", x2, y1
    if a[2] == b[2]:
        (x1, y1), (x2, y2) = _anchor(a, "r"), _anchor(b, "l")
        return f"M{x1},{y1} L{x2},{y2}", (x1 + x2) / 2, y1 - 6
    if a[2] < b[2]:
        (x1, y1), (x2, y2) = _anchor(a, "b"), _anchor(b, "t")
    else:
        (x1, y1), (x2, y2) = _anchor(a, "t"), _anchor(b, "b")
    return f"M{x1},{y1} L{x2},{y2}", x1 + 8, (y1 + y2) / 2


def build_svg() -> str:
    assert_ok = len(NODES) <= MAX_ITEMS and len(EDGES) <= MAX_ITEMS
    if not assert_ok:
        raise ValueError("table larger than loop bound")
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="Helvetica, Arial, sans-serif">',
        '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#3c4043"/></marker></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="20" y="26" font-size="18" font-weight="700" fill="#202124">'
        'Network engine: how input becomes output</text>',
    ]
    for n in NODES[2:MAX_ITEMS]:  # dotted bus taps from each module up to the contract bar
        if n[0] in ("data", "model", "spec", "ccore", "align"):
            continue
        cx = n[1] + n[3] / 2
        if n[2] == 250:
            p.append(f'<line x1="{cx}" y1="158" x2="{cx}" y2="250" stroke="#9aa0a6" stroke-dasharray="2 4"/>')
    for e in EDGES[:MAX_ITEMS]:
        a, b = _node(e[0]), _node(e[1])
        d, lx, ly = _edge_path(a, b, e[3])
        color = "#c5221f" if e[3] == "feedback" else "#3c4043"
        dash = ' stroke-dasharray="7 5"' if e[3] in ("dashed", "feedback") else ""
        p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"{dash} marker-end="url(#ar)"/>')
        if e[2]:
            p.append(f'<text x="{lx}" y="{ly}" font-size="12" fill="{color}" text-anchor="middle">{escape(e[2])}</text>')
    for n in NODES[:MAX_ITEMS]:
        nid, x, y, w, h, st, fut, title, l1, l2, ph = n
        fill, stroke, lab = TONE[st]
        dash = ' stroke-dasharray="6 4"' if fut else ""
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        if h < 60:  # the two wide bars
            p.append(f'<text x="{x + 14}" y="{y + 19}" font-size="14" font-weight="700" fill="#202124">{escape(title)}</text>')
            p.append(f'<text x="{x + 14}" y="{y + 37}" font-size="12" fill="#3c4043">{escape(l1)}</text>')
            p.append(f'<text x="{x + w - 14}" y="{y + 19}" font-size="11" font-weight="700" fill="{stroke}" text-anchor="end">{lab} · {ph}</text>')
            continue
        p.append(f'<text x="{x + 10}" y="{y + 20}" font-size="14" font-weight="700" fill="#202124">{escape(title)}</text>')
        p.append(f'<text x="{x + 10}" y="{y + 39}" font-size="12" fill="#3c4043">{escape(l1)}</text>')
        p.append(f'<text x="{x + 10}" y="{y + 55}" font-size="12" fill="#3c4043">{escape(l2)}</text>')
        tag = lab + (f" · {ph}" if ph else "")
        p.append(f'<text x="{x + 10}" y="{y + 74}" font-size="11" font-weight="700" fill="{stroke}">{escape(tag)}</text>')
    ly = 700
    p.append(f'<text x="20" y="{ly}" font-size="13" font-weight="700" fill="#202124">Key</text>')
    keys = [("BUILT", "code + tests in network-engine/"), ("DESIGNED", "written down, not coded"),
            ("IDEA", "direction only")]
    for i, (k, txt) in enumerate(keys[:MAX_ITEMS]):
        fill, stroke, _ = TONE[k]
        x = 70 + i * 300
        p.append(f'<rect x="{x}" y="{ly - 14}" width="22" height="16" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        p.append(f'<text x="{x + 30}" y="{ly}" font-size="12" fill="#202124">{k}: {escape(txt)}</text>')
    p.append(f'<line x1="970" y1="{ly - 5}" x2="1010" y2="{ly - 5}" stroke="#3c4043" stroke-width="2" stroke-dasharray="7 5"/>')
    p.append(f'<text x="1018" y="{ly}" font-size="12" fill="#202124">later / optional path</text>')
    p.append(f'<line x1="1200" y1="{ly - 5}" x2="1240" y2="{ly - 5}" stroke="#c5221f" stroke-width="2" stroke-dasharray="7 5"/>')
    p.append(f'<text x="1248" y="{ly}" font-size="12" fill="#202124">feedback loop</text>')
    p.append(f'<text x="20" y="{ly + 34}" font-size="12" fill="#5f6368">Labels after the dot are phase IDs from phases.json. '
             'Dotted taps: every module reads and writes through the contract bus. Confidential, Blake Jones.</text>')
    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    svg = build_svg()
    (OUT / "system_network.svg").write_text(svg, encoding="utf-8")
    layout = {"width": W, "height": H,
              "nodes": [dict(zip(["id", "x", "y", "w", "h", "status", "future", "title", "line1", "line2", "phases"], n, strict=True))
                        for n in NODES],
              "edges": [dict(zip(["from", "to", "label", "style"], e, strict=True)) for e in EDGES]}
    (OUT / "system_network.json").write_text(json.dumps(layout, indent=1), encoding="utf-8")
    try:
        import cairosvg  # optional; only for the PNG
    except ImportError:
        return
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(OUT / "system_network.png"), output_width=W * 2)


if __name__ == "__main__":
    main()
