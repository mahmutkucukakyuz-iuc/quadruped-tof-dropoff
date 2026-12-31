#!/usr/bin/env python3
"""Uctan uca kapali dongu dogrulamasi (cevrimici karar + fren noktasinda durus + in ya da dur).
Isaac'te robotun kendi verdigi kararin sonucu ile cevrimdisi tahmin (eval_fren/inis.json) karsilastirilir.
Kullanim: p1_validate2.py plan_val2.json plan_val2_runs.csv plan_main_runs.csv eval_fren/inis.json h_ok out.json"""
import csv
import json
import sys
from collections import Counter

plan = {e["tag"]: e for e in json.load(open(sys.argv[1], encoding="utf-8"))}
runs = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
main = {r["tag"]: r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8"))}
inis = json.load(open(sys.argv[4], encoding="utf-8"))
H_OK = float(sys.argv[5])
OUT = sys.argv[6]
pred = {}
for m, key in (("CUSUM_D_h", "cusum_h"), ("B_fw", "fw")):
    for r in inis["inis"][m]:
        pred[(r["tag"], key)] = r["oc"]


def actual(r, e):
    ev = int(e["event"])
    stopped = r["stop_fi"] not in ("", None)
    early = r["label"] == "erken_durus"
    fell = r["fell"] == "1"
    down = r["front_foot_descended"] == "1"
    if not ev:
        return "bosuna_durus" if stopped or r["decided"] == "1" else "dogru_devam"
    if early:
        return "erken_durus"
    if fell:
        return "dustu"
    if down:
        return "indi"
    return "durdu" if stopped else "indi"


def cls(e):
    if not int(e["event"]):
        return "duz"
    if main[e["src_tag"]]["fell"] == "1":
        return "tehlikeli"
    return "inilebilir" if float(e["h_mm"]) <= H_OK else "ara"


rows, conf = [], Counter()
for r in runs:
    e = plan.get(r["tag"])
    if not e:
        continue
    a = actual(r, e)
    p = pred.get((e["src_tag"], e["online"]))
    conf[(e["online"], p, a)] += 1
    rows.append({"tag": r["tag"], "online": e["online"], "cls": cls(e), "h": e["h_mm"], "pred": p, "act": a,
                 "h_est": r.get("h_est_mm"), "edge_brake": r.get("front_feet_to_edge_at_brake_mm"),
                 "max_tilt": r.get("max_tilt_deg")})
summ = {}
for on in ("cusum_h", "fw"):
    rs = [x for x in rows if x["online"] == on]
    d = {"n": len(rs), "agree": sum(x["pred"] == x["act"] for x in rs)}
    for c in ("tehlikeli", "inilebilir", "ara", "duz"):
        cr = [x for x in rs if x["cls"] == c]
        d[c] = dict(Counter(x["act"] for x in cr), n=len(cr))
    eb = [float(x["edge_brake"]) for x in rs if x["edge_brake"] not in ("", None) and x["act"] == "durdu"]
    d["edge_at_stop_min_mm"] = min(eb) if eb else None
    d["edge_at_stop_mean_mm"] = sum(eb) / len(eb) if eb else None
    summ[on] = d
res = {"summary": summ, "confusion": {"%s | %s -> %s" % k: v for k, v in sorted(conf.items(), key=str)},
       "disagree": [x for x in rows if x["pred"] != x["act"]], "rows": rows}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({"summary": summ, "confusion": res["confusion"], "disagree": res["disagree"]}, indent=1, ensure_ascii=False))
