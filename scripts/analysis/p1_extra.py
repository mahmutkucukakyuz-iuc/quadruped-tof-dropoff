#!/usr/bin/env python3
"""P1 ek analiz: (1) duyarlilik (bozuk okuma orani, montaj acisi hatasi, basamak yuksekligi), (2) ornek zaman serisi sekli."""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]          # eval klasoru
PLAN = sys.argv[2]
plan = {e["tag"]: e for e in json.load(open(PLAN, encoding="utf-8"))}
dec = list(csv.DictReader(open(os.path.join(D, "decisions_test.csv"), encoding="utf-8")))
metrics = json.load(open(os.path.join(D, "metrics.json"), encoding="utf-8"))
THR = metrics["thresholds"]
METHODS = ["B_fw", "B_fw_k2", "B_opt", "D_6s", "D_6s_k2", "D_opt", "CUSUM_B", "CUSUM_D", "LR_raw", "LR_twin"]


def strata(e):
    out = {"bozuk okuma <%2": e["bad_prob"] < 0.02, "bozuk okuma >=%2": e["bad_prob"] >= 0.02,
           "|montaj hatasi| <1,5 derece": abs(e["pitch_err_deg"]) < 1.5, "|montaj hatasi| >=1,5 derece": abs(e["pitch_err_deg"]) >= 1.5,
           "gecikme <=40 ms": e["delay_s"] <= 0.04, "gecikme >=60 ms": e["delay_s"] >= 0.06}
    return out


tab = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))   # strata -> method -> [safe, events, false, noevent]
for r in dec:
    e = plan[r["tag"]]
    for k, v in strata(e).items():
        if not v:
            continue
        c = tab[k][r["method"]]
        if r["event"] == "1":
            c[1] += 1
            c[0] += r["outcome"] == "guvenli_durus"
            c[2] += r["outcome"] == "erken_durus"
        else:
            c[3] += 1
            c[2] += r["outcome"] == "yanlis_durus"
lines = ["| Alt küme | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
for k in tab:
    lines.append("| %s | " % k + " | ".join("%d/%d, yd %d" % (tab[k][m][0], tab[k][m][1], tab[k][m][2]) for m in METHODS) + " |")
txt = "\n".join(lines) + "\n\n(her hucre: güvenli duruş / olaylı koşu, yd = yanlış duruş sayısı: olaysız + erken)\n"
open(os.path.join(D, "sensitivity.md"), "w", encoding="utf-8").write(txt)
print(txt)

# ---- ornek zaman serisi: B_fw kacirdi ya da gec durdu, CUSUM_D erken ve guvenli
ex = json.load(open(os.path.join(D, "examples_test.json"), encoding="utf-8"))
byk = defaultdict(dict)
for r in dec:
    byk[r["tag"]][r["method"]] = r
cands = [t for t, d in byk.items() if d["B_fw"]["event"] == "1" and d["B_fw"]["outcome"] == "kacirdi"
         and d["CUSUM_D"]["outcome"] == "guvenli_durus" and t in ex]
cands.sort(key=lambda t: ex[t]["h"])
tag = cands[len(cands) // 2] if cands else next(iter(ex))
x = ex[tag]
FR = 0.02
fig, axs = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
mt = [(f * FR, v) for f, v in x["meas"] if v is not None]
et = [(f * FR, v) for f, v in x["expect"]]
axs[0].plot([a for a, b in mt], [b for a, b in mt], ".", ms=2, color="#555", label="ToF ölçümü (gürültü, bozuk okuma)")
axs[0].plot([a for a, b in et], [b for a, b in et], "-", lw=1.2, color="#d62728", label="ikiz beklentisi (ileri kinematik)")
axs[0].axhline(x["taban"] + 60, color="#888", ls="--", lw=1, label="firmware eşiği (taban + 60 mm)")
axs[0].set_ylabel("mm")
axs[0].set_ylim(min(b for a, b in et) - 40, x["taban"] + 140)
axs[0].legend(fontsize=7, loc="upper left")
axs[0].set_title("Örnek test koşusu %s: basamak %.1f mm" % (tag, x["h"]), fontsize=10)
axs[1].plot([f * FR for f, v in x["B"]], [min(v, 300) for f, v in x["B"]], "-", lw=0.8, color="#888", label="B: medyan-3 − taban")
axs[1].plot([f * FR for f, v in x["D"]], [min(v, 300) for f, v in x["D"]], "-", lw=0.8, color="#ff7f0e", label="D: medyan-3 − ikiz")
axs[1].axhline(60, color="#888", ls="--", lw=1)
axs[1].axhline(THR["D_6s"], color="#ff7f0e", ls="--", lw=1)
axs[1].set_ylabel("blok artığı (mm)")
axs[1].set_ylim(-60, 140)
axs[1].legend(fontsize=7, loc="upper left")
axs[2].plot([f * FR for f, v in x["CUSUM_D"]], [v for f, v in x["CUSUM_D"]], "-", lw=1.0, color="#9467bd", label="CUSUM (ikiz artığı)")
axs[2].axhline(THR["CUSUM_D"], color="#9467bd", ls="--", lw=1, label="CUSUM eşiği")
axs[2].set_ylabel("CUSUM istatistiği")
axs[2].set_xlabel("zaman (s)")
axs[2].set_yscale("symlog", linthresh=10)
axs[2].set_ylim(0, None)
axs[2].legend(fontsize=7, loc="upper left")
for ax in axs:
    ax.axvline(x["t_cross"] * FR, color="k", lw=0.8, ls=":")
    if x["t_down"] is not None:
        ax.axvline(x["t_down"] * FR, color="r", lw=0.8, ls=":")
    ax.grid(alpha=0.3)
axs[0].text(x["t_cross"] * FR, axs[0].get_ylim()[1], " ışın basamağı görür", fontsize=7, va="top")
if x["t_down"] is not None:
    axs[0].text(x["t_down"] * FR, axs[0].get_ylim()[1], " ön ayak iner (durmazsa)", fontsize=7, va="top", color="r")
fd = byk[tag]["CUSUM_D"]["decision_frame"]
if fd not in ("", "None"):
    for ax in axs:
        ax.axvline(int(fd) * FR, color="#9467bd", lw=1.2)
axs[2].text(int(fd) * FR, THR["CUSUM_D"], " CUSUM kararı", fontsize=7, color="#9467bd")
t0 = x["t_cross"] * FR - 8
t1 = (x["t_down"] * FR + 3) if x["t_down"] else t0 + 25
for ax in axs:
    ax.set_xlim(max(t0, 5), t1)
fig.tight_layout()
fig.savefig(os.path.join(D, "fig_ornek_kosu.png"), dpi=150)
print("ornek:", tag, x["h"])
