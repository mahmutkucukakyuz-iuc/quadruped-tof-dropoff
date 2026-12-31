#!/usr/bin/env python3
"""S4 (engebe ve rampa) icin uctan uca kapali dongu dogrulamasi (2026-12-18).
Isaac'te robot cevrimici karar verir: online=cusum_h, h_wait_fr=0 -> CUSUM_D_h (alarm aninda kestir),
h_wait_fr=140 -> CUSUM_D_h_bekle (bir dongu bekle). Gercek sonuc, cevrimdisi tahminle (eval_zemin_<split>/inis.json)
karsilastirilir. Esikler ve parametreler duz zemin egitiminden (eval_zemin_rough10s/demo_params.json, h_safe 23).
Kullanim: p1_validate_s4.py <plan.json> <runs.csv> <out.json>"""
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
OUT_DIR = OUTD
plan = {e["tag"]: e for e in json.load(open(sys.argv[1], encoding="utf-8"))}
runs = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
OUT = sys.argv[3]
_cache = {}


def pred_rows(split, method):
    k = (split, method)
    if k not in _cache:
        I = json.load(open(os.path.join(OUT_DIR, "eval_zemin_%s" % split, "inis.json"), encoding="utf-8"))
        _cache[k] = {r["tag"]: r for r in I["inis"][method]}
    return _cache[k]


def actual(r, e):
    stopped = r["stop_fi"] not in ("", None)
    if not int(e["event"]):
        return "bosuna_durus" if stopped or r["decided"] == "1" else "dogru_devam"
    if r["label"] == "erken_durus":
        return "erken_durus"
    if r["fell"] == "1":
        return "dustu"
    if r["front_foot_descended"] == "1":
        return "indi"
    return "durdu" if stopped else "indi"


rows = []
for r in runs:
    e = plan.get(r["tag"])
    if not e:
        continue
    method = "CUSUM_D_h_bekle" if int(e.get("h_wait_fr", 0)) > 0 else "CUSUM_D_h"
    p = pred_rows(e["split"], method).get(e["src_tag"])
    rows.append({"tag": r["tag"], "split": e["split"], "method": method, "cls": p["cls"] if p else None,
                 "pred": p["oc"] if p else None, "act": actual(r, e),
                 "h_est_online": r.get("h_est_mm"), "h_est_offline": None if not p else p.get("h_est"),
                 "edge_brake": r.get("front_feet_to_edge_at_brake_mm"), "max_tilt": r.get("max_tilt_deg")})
summ = {}
for key in sorted({(x["split"], x["method"]) for x in rows}):
    rs = [x for x in rows if (x["split"], x["method"]) == key]
    d = {"n": len(rs), "agree": sum(x["pred"] == x["act"] for x in rs)}
    for c in ("tehlikeli", "inilebilir", "ara", "duz"):
        cr = [x for x in rs if x["cls"] == c]
        if cr:
            d[c] = dict(Counter(x["act"] for x in cr), n=len(cr))
    eb = [float(x["edge_brake"]) for x in rs if x["edge_brake"] not in ("", None) and x["act"] == "durdu"]
    d["edge_at_stop_min_mm"] = min(eb) if eb else None
    summ["%s|%s" % key] = d
res = {"summary": summ, "n": len(rows), "agree": sum(x["pred"] == x["act"] for x in rows),
       "disagree": [x for x in rows if x["pred"] != x["act"]], "rows": rows}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({"n": res["n"], "agree": res["agree"], "summary": summ, "disagree": res["disagree"]}, indent=1, ensure_ascii=False))
