#!/usr/bin/env python3
"""English-labelled figures for the IEEE paper (from eval_fren_kin outputs). Usage: p1_paper_figs.py EVAL_DIR OUT_DIR"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
m = json.load(open(os.path.join(D, "metrics.json"), encoding="utf-8"))
roc = json.load(open(os.path.join(D, "roc.json"), encoding="utf-8"))
inis = json.load(open(os.path.join(D, "inis.json"), encoding="utf-8"))
ex = json.load(open(os.path.join(D, "examples_test.json"), encoding="utf-8"))
T, THR, BINS = m["test"], m["thresholds"], m["h_bins"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "figure.dpi": 150})
NAME = {"B_fw": "Firmware threshold", "B_opt": "Optimised threshold", "D_6s": "Twin residual (6 SD)",
        "CUSUM_B": "CUSUM (no twin)", "CUSUM_D": "CUSUM (twin)", "LR_raw": "Logistic reg. (no twin)",
        "LR_twin": "Logistic reg. (twin)", "D_opt": "Twin residual (optimised)"}
COL = {"B_fw": "#8A94A3", "B_opt": "#4C72B0", "D_6s": "#D9772B", "D_opt": "#C44E52", "CUSUM_B": "#17BECF",
       "CUSUM_D": "#3B7BC4", "LR_raw": "#8C564B", "LR_twin": "#2A9D8F"}

# 1) safe stop by step height
sel = ["B_fw", "B_opt", "D_6s", "LR_twin", "CUSUM_B", "CUSUM_D"]
fig, ax = plt.subplots(figsize=(7.0, 2.6))
w = 0.8 / len(sel)
for i, k in enumerate(sel):
    c = T[k]["by_height"]
    ys = [100.0 * c["%d-%d" % tuple(b)]["safe"] / max(c["%d-%d" % tuple(b)]["n"], 1) for b in BINS]
    ax.bar([j + (i - len(sel) / 2 + 0.5) * w for j in range(len(BINS))], ys, w * 0.92, color=COL[k], label=NAME[k])
ax.set_xticks(range(len(BINS)))
ax.set_xticklabels(["10-20", "20-35", "35-50", "50-70", "70-100", "100-150"])
ax.set_xlabel("Step height (mm)")
ax.set_ylabel("Safe stops (%)")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)
ax.legend(ncol=3, loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_by_height.png"))
plt.close(fig)

# 2) ROC
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for k in ("B_opt", "D_opt", "CUSUM_B", "CUSUM_D", "LR_raw", "LR_twin"):
    pts = sorted(roc[k], key=lambda p: -p[2])
    ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "-", color=COL[k], lw=1.3, label=NAME[k])
ax.plot([T["B_fw"]["false_stop_total_per_m"]], [100 * T["B_fw"]["safe_rate"]], "s", color="#16202E", ms=5, label="Firmware (60 mm)")
ax.set_xscale("symlog", linthresh=0.1)
ax.set_xlabel("False stops per metre")
ax.set_ylabel("Safe stops (%)")
ax.grid(alpha=0.3)
ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.45), frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_roc.png"))
plt.close(fig)

# 3) height estimate
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
for ax, k, title, c in ((axs[0], "B", "No twin, at alarm", "#8A94A3"), (axs[1], "B_bekle", "No twin, after one gait cycle", "#5B6575"),
                        (axs[2], "D", "Twin, at alarm", "#3B7BC4")):
    v = inis["h_err"][k]
    ax.plot([a for a, b in v], [b for a, b in v], "o", ms=2.5, color=c, alpha=0.8)
    xs = [9 * (160 / 9) ** (i / 50.0) for i in range(51)]
    ax.plot(xs, xs, "-", color="#16202E", lw=0.8)
    ax.axhline(23, color="#A8501A", ls="--", lw=0.9)
    ax.axvline(28, color="#2A7D4F", ls=":", lw=0.9)
    s = inis["h_err_split"]["%s_test" % k]
    ax.set_title("%s\ntest MAE %.1f mm, SD %.1f mm" % (title, s["mae_mm"], s["sd_err_mm"]))
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(-12, 220)
    ax.set_xlim(9, 160)
    ax.set_xlabel("True step height (mm)")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("Estimated height (mm)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_height_estimate.png"))
plt.close(fig)

# 4) example run (ev044)
dec = {}
for r in csv.DictReader(open(os.path.join(D, "decisions_test.csv"), encoding="utf-8")):
    dec.setdefault(r["tag"], {})[r["method"]] = r
x = ex["ev044"]
FR = 0.02
fig, axs = plt.subplots(3, 1, figsize=(3.5, 4.6), sharex=True)
mt = [(f * FR, v) for f, v in x["meas"] if v is not None]
et = [(f * FR, v) for f, v in x["expect"]]
axs[0].plot([a for a, b in mt], [b for a, b in mt], ".", ms=1.2, color="#555555", label="ToF measurement")
axs[0].plot([a for a, b in et], [b for a, b in et], "-", lw=0.9, color="#D9772B", label="twin expectation")
axs[0].axhline(x["taban"] + 60, color="#8A94A3", ls="--", lw=0.8, label="firmware threshold")
axs[0].set_ylabel("mm")
axs[0].set_ylim(min(b for a, b in et) - 30, x["taban"] + 110)
axs[0].legend(loc="upper left", frameon=False, fontsize=6)
axs[1].plot([f * FR for f, v in x["B"]], [min(v, 300) for f, v in x["B"]], "-", lw=0.6, color="#8A94A3", label="block - baseline")
axs[1].plot([f * FR for f, v in x["D"]], [min(v, 300) for f, v in x["D"]], "-", lw=0.6, color="#D9772B", label="block - twin")
axs[1].axhline(60, color="#8A94A3", ls="--", lw=0.8)
axs[1].set_ylim(-60, 120)
axs[1].set_ylabel("residual (mm)")
axs[1].legend(loc="upper left", frameon=False, fontsize=6)
axs[2].plot([f * FR for f, v in x["CUSUM_D"]], [v for f, v in x["CUSUM_D"]], "-", lw=0.9, color="#3B7BC4", label="CUSUM (twin)")
axs[2].axhline(THR["CUSUM_D"], color="#3B7BC4", ls="--", lw=0.8)
axs[2].set_yscale("symlog", linthresh=10)
axs[2].set_ylim(0, None)
axs[2].set_ylabel("CUSUM")
axs[2].set_xlabel("time (s)")
fd = dec["ev044"]["CUSUM_D"]["decision_frame"]
for ax in axs:
    ax.axvline(x["t_cross"] * FR, color="k", lw=0.6, ls=":")
    if x["t_down"] is not None:
        ax.axvline(x["t_down"] * FR, color="r", lw=0.6, ls=":")
    if fd not in ("", "None"):
        ax.axvline(int(fd) * FR, color="#3B7BC4", lw=1.0)
    ax.set_xlim(x["t_cross"] * FR - 8, (x["t_down"] * FR + 2) if x["t_down"] else x["t_cross"] * FR + 20)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_example_run.png"))
plt.close(fig)
print("ok")
