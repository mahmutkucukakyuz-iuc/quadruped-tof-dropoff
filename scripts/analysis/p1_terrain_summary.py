#!/usr/bin/env python3
"""Zemin dayaniklilik testi ozeti (2026-12-17). Esikler dondurulmus: hepsi duz zemin egitim kosularindan
(p1_evaluate.py --rear, egitim = plan_main_rear 'train'). Bu betik yalniz okur ve ozetler.

Girdi: out/eval_zemin_<split>/ (metrics.json, inis.json), out/eval_fren_kin/ ve data/ altindaki ts CSV'leri.
Cikti: out/zemin_ozet.json ve zemin_ozet.md
"""
import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
LEVELS = [("test", 0), ("rough3s", 3), ("rough6s", 6), ("rough10s", 10)]   # 0: makaledeki duz zemin degerlendirmesi
RAMPS = [5, 10, 15, 20, 30]
STOP_RULES = ["B_fw", "B_fw_k2", "D_6s", "CUSUM_B", "CUSUM_D"]
DOS_RULES = ["CUSUM_B_h_bekle", "CUSUM_D_h", "CUSUM_D_h_bekle"]


def f(x):
    return None if x in ("", None) else float(x)


def rsd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else None


def flat_spread(tags):
    """Duz (olaysiz) kosularda yuruyus sirasinda ornek bazinda robust yayilim: ikizsiz (olcum - TABAN), ikiz on,
    ikiz on + arka. Bozuk okumalar ve bos okumalar haric; ayakta hizalama P1/p1_evaluate ile ayni (ust medyan)."""
    B, D, R = [], [], []
    for tag in tags:
        rows = list(csv.DictReader(open(os.path.join(DATA, "P1_basamak_ts_%s.csv" % tag), encoding="utf-8")))
        kal = [r for r in rows if r["phase"] == "kalibre" and int(r["key"]) >= 5]
        v = sorted(f(r["tof_meas_mm"]) - float(r["twin_fk_mm"]) for r in kal if f(r["tof_meas_mm"]) is not None)
        has_r = "rear_meas_mm" in rows[0]
        vr = sorted(f(r["rear_meas_mm"]) - float(r["rear_twin_fk_mm"]) for r in kal if f(r["rear_meas_mm"]) is not None) if has_r else []
        d, dr = v[len(v) // 2], (vr[len(vr) // 2] if vr else None)
        taban = f(rows[-1]["taban_mm"])
        for r in rows:
            if r["phase"] not in ("basla", "dongu") or r["inj_bad"] == "1":
                continue
            m, mr = f(r["tof_meas_mm"]), (f(r["rear_meas_mm"]) if has_r else None)
            if m is None:
                continue
            rf = m - float(r["twin_fk_mm"]) - d
            D.append(rf)
            if taban is not None:
                B.append(m - taban)
            if mr is not None:
                R.append(rf + mr - float(r["rear_twin_fk_mm"]) - dr)
    med = lambda x: float(np.median(x)) if len(x) else None
    return {"twinless": rsd(B), "twin": rsd(D), "twin_rear": rsd(R) if R else None, "n": len(D),
            "twin_median": med(D), "twinless_median": med(B), "twin_rear_median": med(R) if R else None}


res = {"levels": {}, "ramps": {}}
for split, A in LEVELS:
    d = os.path.join(OUTD, "eval_fren_kin" if split == "test" else "eval_zemin_%s" % split)
    if not os.path.isfile(os.path.join(d, "metrics.json")):
        print("eksik:", d)
        continue
    M = json.load(open(os.path.join(d, "metrics.json")))
    I = json.load(open(os.path.join(d, "inis.json")))
    flat_tags = sorted({r["tag"] for r in I["inis"]["CUSUM_D_h"] if r["cls"] == "duz"})
    L = {"rough_mm": A, "n_step": M["test"]["B_fw"]["event_runs"], "n_flat": M["test"]["B_fw"]["noevent_runs"],
         "neg_walk_m": M["test"]["B_fw"]["neg_walk_m"], "stop": {}, "dos": {}, "spread": flat_spread(flat_tags),
         "falls_open_loop": sum(1 for r in I["inis"]["CUSUM_D_h"] if r["cls"] == "tehlikeli"),
         "cusum_par": M["cusum"]}
    for m in STOP_RULES:
        x = M["test"].get(m)
        if x:
            L["stop"][m] = {k: x[k] for k in ("safe_stop", "event_runs", "safe_ci95", "missed", "falls", "early_false_stop",
                                              "noevent_false_stop", "false_stop_total", "false_stop_total_per_m",
                                              "edge_margin_mm_mean", "latency_s_mean")}
    for m in DOS_RULES:
        x = I["inis_sum"].get(m)
        if x:
            L["dos"][m] = x
    L["paired"] = {k: v for k, v in M["paired_test"].items() if k in ("CUSUM_D_vs_B_fw", "CUSUM_B_vs_B_fw", "B_fw_k2_vs_B_fw")}
    res["levels"][split] = L

for deg in RAMPS:
    d = os.path.join(OUTD, "eval_zemin_ramp%d" % deg)
    if not os.path.isfile(os.path.join(d, "inis.json")):
        continue
    I = json.load(open(os.path.join(d, "inis.json")))
    rows = I["inis"]["CUSUM_D_h"]
    rr = I["inis"].get("CUSUM_D_h_bekle", [])
    res["ramps"][deg] = {"n": len(rows), "fell_open_loop": sum(r["cls"] == "tehlikeli" for r in rows),
                         "CUSUM_D_h": [{"oc": r["oc"], "h_est": r["h_est"], "cls": r["cls"]} for r in rows],
                         "CUSUM_D_h_bekle": [{"oc": r["oc"], "h_est": r["h_est"], "cls": r["cls"]} for r in rr]}

json.dump(res, open(os.path.join(OUTD, "zemin_ozet.json"), "w"), indent=1, default=float)
lines = ["# Zemin dayaniklilik testi (esikler duz zemin egitiminden, dondurulmus)", ""]
lines += ["| Engebe | Kural | Guvenli durus | Erken | Duz yanlis | YD/m | Kacirma (dusme) |", "|---|---|---|---|---|---|---|"]
for split, L in res["levels"].items():
    for m, x in L["stop"].items():
        lines.append("| %d mm | %s | %d/%d | %d | %d/%d | %.2f | %d (%d) |" % (
            L["rough_mm"], m, x["safe_stop"], x["event_runs"], x["early_false_stop"], x["noevent_false_stop"], L["n_flat"],
            x["false_stop_total_per_m"] or 0.0, x["missed"], x["falls"]))
lines += ["", "| Engebe | Kural | Tehlikeli: durdu/n | Inilebilir: indi/n | Duz: bosuna/n |", "|---|---|---|---|---|"]
for split, L in res["levels"].items():
    for m, x in L["dos"].items():
        lines.append("| %d mm | %s | %d/%d | %d/%d | %d/%d |" % (L["rough_mm"], m, x["tehlikeli"]["durdu"], x["tehlikeli"]["n"],
                     x["inilebilir"]["indi"], x["inilebilir"]["n"], x["duz"]["bosuna_durus"], x["duz"]["n"]))
lines += ["", "| Engebe | ikizsiz | ikiz | ikiz + arka |", "|---|---|---|---|"]
for split, L in res["levels"].items():
    s = L["spread"]
    lines.append("| %d mm | %.1f | %.1f | %s | med ikiz %.1f |" % (L["rough_mm"], s["twinless"], s["twin"],
                 "-" if s["twin_rear"] is None else "%.1f" % s["twin_rear"], s["twin_median"]))
lines += ["", "| Rampa | n | acik dongude dustu | CUSUM_D_h sonuclari | CUSUM_D_h_bekle sonuclari |", "|---|---|---|---|---|"]
for deg, R in res["ramps"].items():
    lines.append("| %d deg | %d | %d | %s | %s |" % (deg, R["n"], R["fell_open_loop"],
                 ", ".join("%s(%s)" % (r["oc"], "-" if r["h_est"] is None else "%.0f" % r["h_est"]) for r in R["CUSUM_D_h"]),
                 ", ".join("%s(%s)" % (r["oc"], "-" if r["h_est"] is None else "%.0f" % r["h_est"]) for r in R["CUSUM_D_h_bekle"])))
open(os.path.join(OUTD, "zemin_ozet.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("RESULT: OK")
