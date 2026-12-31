"""S4 (engebeli zemin) sonuc sekli: engebe yuksekligine gore guvenli durus orani ve yanlis durus / metre.
Sayilar out/zemin_ozet.json'dan (esikler duz zemin egitiminden, dondurulmus)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
SRC = os.path.join(OUTD, "zemin_ozet.json")
OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_terrain.png"
R = json.load(open(SRC))["levels"]
RULES = [("B_fw", "Firmware rule", "#257de0", "o"), ("B_fw_k2", "Firmware, two blocks", "#f47230", "s"),
         ("CUSUM_B", "Twin-less CUSUM", "#00b894", "D"), ("CUSUM_D", "Twin CUSUM (proposed)", "#f2a600", "^")]
levels = sorted(R.values(), key=lambda L: L["rough_mm"])
xs = [L["rough_mm"] for L in levels]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), dpi=300)
for m, lab, col, mk in RULES:
    if not all(m in L["stop"] for L in levels):
        continue
    safe = [100.0 * L["stop"][m]["safe_stop"] / L["stop"][m]["event_runs"] for L in levels]
    fs = [L["stop"][m]["false_stop_total_per_m"] for L in levels]
    axs[0].plot(xs, safe, "-", color=col, lw=1.4, marker=mk, ms=3.6, mec="white", mew=0.6, label=lab)
    axs[1].plot(xs, fs, "-", color=col, lw=1.4, marker=mk, ms=3.6, mec="white", mew=0.6, label=lab)
axs[0].set_ylabel("Safe stops (%)", color=INK2)
axs[0].set_ylim(0, 105)
axs[1].set_ylabel("False stops per meter", color=INK2)
axs[1].set_ylim(bottom=0)
for ax in axs:
    ax.set_xticks(xs)
    ax.set_xlabel("Bump height (mm)", color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=6.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=6.3, handlelength=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(OUT, bbox_inches="tight")
print("RESULT: OK", OUT)
