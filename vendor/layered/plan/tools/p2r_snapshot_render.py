"""Render a viewer-style P2R snapshot from SYNTHETIC exporter JSON (p2r_snapshot_data.py)."""
import json
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

d = json.load(open(sys.argv[1]))
out = sys.argv[2]
t, x, y = d["t"], d["x"], d["y"]
fig = plt.figure(figsize=(14, 11), dpi=110)
gs = fig.add_gridspec(4, 1, height_ratios=[3, 2.2, 1.6, 1.0], hspace=0.45)
fig.suptitle(f"P2R viewer snapshot - SYNTHETIC DATA (family {d['family']}, practice seed #{d['practice_seed_index']}, n={d['n']})\n"
             "Engine output from the frozen P2R detector; DQ flag layer is a MOCK (DQ1 not built)",
             fontsize=12, color="#8b0000")
COL = {"gaps": "#2ca02c", "scale": "#d62728", "relation": "#9467bd"}
DQC = {"DECLARED_NULL": "#7f7f7f", "IMPROBABLE_RUN": "#ff7f0e", "CLIP_AFTER_STEEP_APPROACH": "#17becf"}

ax = fig.add_subplot(gs[0])
ax.plot(t, x, lw=0.5, color="#1f77b4", label="x (synthetic)")
if y is not None:
    ax.plot(t, y, lw=0.5, color="#bcbd22", alpha=0.8, label="y (synthetic, related)")
for k, ts in d["t_of_change"].items():
    for i, tc in enumerate(ts):
        ax.axvline(tc, color=COL[k], lw={"scale":5,"relation":2,"gaps":3}[k], ls={"scale":"-","relation":":","gaps":"--"}[k], alpha={"scale":0.5,"relation":1,"gaps":1}[k], zorder={"scale":2,"relation":3,"gaps":3}[k], label=f"detected {k} change" if i == 0 else None)
for m in d["dq_mock"]:
    if m["flag"] in DQC:
        ax.axvspan(m["t0"], max(m["t1"], m["t0"] + 0.4), color=DQC[m["flag"]], alpha=0.25, hatch="//")
ax.set_title("Stream with detected changes (vertical lines; scale and relation coincide at t~150) and DQ flag overlay MOCK (hatched bands)", fontsize=10)
ax.set_xlabel("t (synthetic clock)")
h, l = ax.get_legend_handles_labels()
h += [Patch(facecolor=c, alpha=0.3, hatch="//", label=f"MOCK flag: {f}") for f, c in DQC.items()]
ax.legend(handles=h, fontsize=7, loc="upper left", ncol=2)
ax.text(0.99, 0.02, "MOCK", transform=ax.transAxes, ha="right", va="bottom", fontsize=28, color="#8b0000", alpha=0.25, weight="bold")

ax2 = fig.add_subplot(gs[1])
lv = d["levels"]
segs = lv[0]["segments"]
w = 0.8 / max(len(segs), 1)
for si in range(len(segs)):
    js = [L["j"] for L in lv]
    e = [L["segments"][si]["energy"] for L in lv]
    lg = [math.log2(v) if v and v > 0 else float("nan") for v in e]
    ax2.bar([j + (si - (len(segs) - 1) / 2) * w for j in js], lg, width=w,
            label=f"segment {si+1}: items {segs[si]['start']}-{segs[si]['end']}")
ax2.set_title("Multiscale (Haar) levels: log2 mean squared detail per scale segment (change-straddling details excluded, A2b)", fontsize=10)
ax2.set_xlabel("level j (block 2^j items)")
ax2.set_ylabel("log2 E_j")
ax2.legend(fontsize=7)

ax3 = fig.add_subplot(gs[2])
rel = d.get("relation") or []
for r in rel:
    ax3.barh(0, r["t1"] - r["t0"], left=r["t0"], color=plt.cm.Purples(0.3 + 0.6 * r["weight"]), edgecolor="k")
    ax3.text((r["t0"] + r["t1"]) / 2, 0, f"g={r['g']:.3f}  weight={r['weight']:.3f}", ha="center", va="center", fontsize=9)
gt = d.get("g_true") or []
ax3.set_title(f"Relation weights per relation segment (y on x); synthetic truth g = {gt}", fontsize=10)
ax3.set_yticks([])
ax3.set_xlabel("t (synthetic clock)")

ax4 = fig.add_subplot(gs[3])
ax4.axis("off")
em = [m for m in d["dq_mock"] if m["flag"] not in DQC]
lines = ["DQ channel index (MOCK): " + "; ".join(f"{m['channel']}: {m['flag']} -> listed for Blake to verify, never auto-deleted" for m in em),
         "All values on this page are synthetic (generator plan/tools/p2r_families.py). No client data. MOCK flags are fixed positions, not detector output.",
         f"changes: {d['changes']}   (gaps/scale/relation item indices)"]
ax4.text(0.0, 0.9, "\n".join(lines), fontsize=9, va="top", family="monospace")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
