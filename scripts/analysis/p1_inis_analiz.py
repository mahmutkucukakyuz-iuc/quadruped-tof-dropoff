#!/usr/bin/env python3
"""Inis testi: robot durmadan basamaktan inerken hangi yukseklige kadar guvenli?
Olcut (kosu basina): dusmedi + inisten sonra yurumeye devam etti (on ayak indikten sonra govde >= 60 mm ilerledi)
+ arka ayaklar da indi (govde alt duzeye gecti). Ayrica en buyuk gövde egimi raporlanir."""
import csv
import json
import os
import sys
from collections import defaultdict

RUNS, OUTD = sys.argv[1], sys.argv[2]
TS = os.path.dirname(os.path.abspath(RUNS))
rows = list(csv.DictReader(open(RUNS, encoding="utf-8")))
per = defaultdict(list)
for r in rows:
    h = float(r["step_h_mm"])
    ts = list(csv.DictReader(open(os.path.join(TS, "P1_basamak_ts_%s.csv" % r["tag"]), encoding="utf-8")))
    tdown = float(r["t_front_foot_down_s"]) if r["t_front_foot_down_s"] else None
    x_down = next((float(x["truth_base_x_m"]) for x in ts if tdown is not None and float(x["t_s"]) >= tdown), None)
    x_end = float(ts[-1]["truth_base_x_m"])
    prog = None if x_down is None else 1000.0 * (x_end - x_down)
    pitch = max(abs(float(x["truth_pitch_deg"])) for x in ts if tdown is not None and float(x["t_s"]) >= tdown) if tdown else None
    roll = max(abs(float(x["truth_roll_deg"])) for x in ts if tdown is not None and float(x["t_s"]) >= tdown) if tdown else None
    base_on_lower = float(ts[-1]["truth_base_x_m"]) > 0.0
    fell = r["fell"] == "1"
    ok = (not fell) and prog is not None and prog >= 60.0 and base_on_lower
    per[h].append({"tag": r["tag"], "start": float(r["start_nominal_mm"]), "fell": fell, "prog_mm": prog,
                   "pitch_max": pitch, "roll_max": roll, "base_on_lower": base_on_lower, "ok": ok})
lines = ["| Basamak (mm) | Güvenli iniş | Düştü | En büyük eğim (°) | En büyük yalpa (°) | İnişten sonra ilerleme (mm, en az) |",
         "|---|---|---|---|---|---|"]
summ = {}
for h in sorted(per):
    v = per[h]
    k = sum(x["ok"] for x in v)
    summ[h] = {"n": len(v), "ok": k, "fell": sum(x["fell"] for x in v),
               "pitch_max": max((x["pitch_max"] or 0) for x in v), "roll_max": max((x["roll_max"] or 0) for x in v),
               "prog_min": min((x["prog_mm"] if x["prog_mm"] is not None else -1) for x in v)}
    s = summ[h]
    lines.append("| %g | %d/%d | %d | %.1f | %.1f | %.0f |" % (h, k, s["n"], s["fell"], s["pitch_max"], s["roll_max"], s["prog_min"]))
safe = [h for h in sorted(summ) if summ[h]["ok"] == summ[h]["n"]]
h_ok = None
for h in sorted(summ):                      # tum alcak yukseklikler de guvenliyse
    if summ[h]["ok"] == summ[h]["n"]:
        h_ok = h
    else:
        break
lines += ["", "Bütün başlangıç noktalarında güvenli inilen en büyük yükseklik (kesintisiz): %s mm" % h_ok]
txt = "\n".join(lines)
print(txt)
os.makedirs(OUTD, exist_ok=True)
open(os.path.join(OUTD, "inis_testi.md"), "w", encoding="utf-8").write(txt + "\n")
json.dump({"per_h": per, "summary": summ, "h_ok": h_ok}, open(os.path.join(OUTD, "inis_testi.json"), "w"), indent=1, default=float)
