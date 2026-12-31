#!/usr/bin/env python3
"""Engel (yukari basamak) testi: robot durmadan engele yuruyunce hangi yukseklige kadar asabiliyor?
Asildi: dusmedi, kosu sonunda iki on ayak ust yuzde ve son 10 s'de govde >= 20 mm ilerledi (p1_evaluate.climb_ok ile ayni)."""
import csv
import json
import os
import sys
from collections import defaultdict

RUNS, OUTD = sys.argv[1], sys.argv[2]
TS = os.path.dirname(os.path.abspath(RUNS))
FOOT_R = 15.0
per = defaultdict(list)
for r in csv.DictReader(open(RUNS, encoding="utf-8")):
    h = -float(r["step_h_mm"])
    rows = list(csv.DictReader(open(os.path.join(TS, "P1_basamak_ts_%s.csv" % r["tag"]), encoding="utf-8")))
    last = rows[-1]
    t_end = float(last["t_s"])
    on_top = float(last["truth_front_feet_to_edge_mm"]) < -20 and min(float(last["truth_fl_z_mm"]), float(last["truth_fr_z_mm"])) >= h + FOOT_R - 4
    x_end = float(last["truth_base_x_m"])
    x_prev = next(float(x["truth_base_x_m"]) for x in rows if float(x["t_s"]) >= t_end - 10)
    prog = 1000 * (x_end - x_prev)
    tc = float(r["t_front_foot_down_s"]) if r["t_front_foot_down_s"] else None
    pitch = max((abs(float(x["truth_pitch_deg"])) for x in rows if tc and float(x["t_s"]) >= tc), default=None)
    ok = on_top and prog >= 20 and r["fell"] != "1"
    per[h].append({"tag": r["tag"], "ok": ok, "fell": r["fell"] == "1", "on_top": on_top, "prog_last10_mm": prog,
                   "pitch_max": pitch, "t_contact": tc, "t_end": t_end})
lines = ["| Engel (mm) | Aştı | Düştü | Takıldı (üste çıkamadı ya da ilerlemedi) | En büyük gövde eğimi (°) |", "|---|---|---|---|---|"]
summ, h_ok = {}, None
for h in sorted(per):
    v = per[h]
    k = sum(x["ok"] for x in v)
    f = sum(x["fell"] for x in v)
    summ[h] = {"n": len(v), "ok": k, "fell": f, "stuck": len(v) - k - f}
    lines.append("| %g | %d/%d | %d | %d | %.1f |" % (h, k, len(v), f, len(v) - k - f, max((x["pitch_max"] or 0) for x in v)))
for h in sorted(summ):
    if summ[h]["ok"] == summ[h]["n"]:
        h_ok = h
    else:
        break
lines += ["", "Bütün fazlarda aşılan en büyük engel (kesintisiz): %s mm" % h_ok]
print("\n".join(lines))
os.makedirs(OUTD, exist_ok=True)
open(os.path.join(OUTD, "cikis_testi.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump({"per_h": per, "summary": summ, "h_ok": h_ok}, open(os.path.join(OUTD, "cikis_testi.json"), "w"), indent=1, default=float)
