"""S3 (engel) sonuc sekli: yontem basina tehlikeli blokta durma ve asilabilir blogu asma orani (test, maliyet olcutu).
Sayilar out/eval_up_kin/inis.json (h_safe 12, h_ok 15) dosyasindan okunur."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
INIS = os.path.join(OUTD, "eval_up_kin", "inis.json")
OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_obstacle.png"
ROWS = [("B_fw", "Firmware rule"), ("CUSUM_D", "Twin CUSUM, always stop"), ("CUSUM_D_h", "Twin CUSUM + height at alarm"),
        ("CUSUM_B_h_bekle", "Twin-less CUSUM + wait one cycle"), ("CUSUM_D_h_bekle", "Twin CUSUM + wait one cycle")]
S = json.load(open(INIS))["inis_sum"]
vals = []
for k, lab in ROWS:
    t, c = S[k]["tehlikeli"], S[k]["inilebilir"]
    vals.append((lab, t["durdu"], t["n"], c["indi"], c["n"]))
print(vals)

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.5, 2.45), dpi=300)
h = 0.36
for i, (lab, ts, tn, cc, cn) in enumerate(vals):
    y = len(vals) - 1 - i
    for off, v, n, col in ((h / 2 + 0.01, ts, tn, BLUE), (-h / 2 - 0.01, cc, cn, ORANGE)):
        ax.barh(y + off, 100.0 * v / n, height=h, color=col, edgecolor="white", linewidth=0.8)
        ax.text(100.0 * v / n + 1.5, y + off, "%d/%d" % (v, n), va="center", ha="left", fontsize=6.5, color=INK)
ax.set_yticks(range(len(vals)))
ax.set_yticklabels([v[0] for v in vals][::-1], fontsize=7, color=INK)
ax.set_xlim(0, 118)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Share of test runs (%)", color=INK2)
ax.xaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=INK2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Hazardous block: stopped"), Patch(color=ORANGE, label="Climbable block: climbed")],
          loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, fontsize=6.5, handlelength=1.2)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("RESULT: OK", OUT)
