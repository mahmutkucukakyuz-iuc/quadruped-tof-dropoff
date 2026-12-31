#!/usr/bin/env python3
"""Engel (yukari basamak) icin uctan uca kapali dongu dogrulamasi.
Isaac'te robot CUSUM_D_h_bekle ile cevrimici karar verir (alarm -> bir dongu bekle -> kestir -> as ya da dur).
Gercek sonuc, cevrimdisi tahminle (eval_up_kin/inis.json, CUSUM_D_h_bekle) karsilastirilir.
Kullanim: p1_validate_up.py plan_val4_up.json plan_val4_up_runs.csv plan_engel_runs.csv eval_up_kin/inis.json h_ok out.json"""
import csv
import json
import sys
from collections import Counter

plan = {e["tag"]: e for e in json.load(open(sys.argv[1], encoding="utf-8"))}
runs = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
src = {r["tag"]: r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8"))}
inis = json.load(open(sys.argv[4], encoding="utf-8"))
H_OK = float(sys.argv[5])
OUT = sys.argv[6]
METHOD = sys.argv[7] if len(sys.argv) > 7 else "CUSUM_D_h_bekle"
pred = {r["tag"]: r["oc"] for r in inis["inis"][METHOD]}


def actual(r):
    stopped = r["stop_fi"] not in ("", None)
    if r["label"] == "erken_durus":
        return "erken_durus"
    if r["fell"] == "1":
        return "dustu"
    if stopped and r["front_foot_descended"] != "1":
        return "durdu"
    return "indi" if r["climbed"] == "1" else "dustu"       # indi = asti; dustu = takildi


def cls(e):
    s = src[e["src_tag"]]
    if s["fell"] == "1" or s["climbed"] != "1":
        return "tehlikeli"
    return "inilebilir" if abs(float(e["h_mm"])) <= H_OK else "ara"


rows = []
for r in runs:
    e = plan.get(r["tag"])
    if not e:
        continue
    rows.append({"tag": r["tag"], "src": e["src_tag"], "cls": cls(e), "h": abs(float(e["h_mm"])),
                 "pred": pred.get(e["src_tag"]), "act": actual(r), "h_est": r.get("h_est_mm"),
                 "descend": r.get("descend"), "edge_stop": r.get("front_feet_to_edge_at_stop_mm"),
                 "max_tilt": r.get("max_tilt_deg")})
summ = {"n": len(rows), "agree": sum(x["pred"] == x["act"] for x in rows)}
for c in ("tehlikeli", "inilebilir", "ara"):
    cr = [x for x in rows if x["cls"] == c]
    summ[c] = dict(Counter(x["act"] for x in cr), n=len(cr))
eb = [float(x["edge_stop"]) for x in rows if x["edge_stop"] not in ("", None) and x["act"] == "durdu"]
summ["edge_at_stop_min_mm"] = min(eb) if eb else None
summ["edge_at_stop_mean_mm"] = sum(eb) / len(eb) if eb else None
res = {"method": METHOD, "summary": summ, "disagree": [x for x in rows if x["pred"] != x["act"]], "rows": rows}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({"summary": summ, "disagree": res["disagree"]}, indent=1, ensure_ascii=False))
