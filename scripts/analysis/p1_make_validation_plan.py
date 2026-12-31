#!/usr/bin/env python3
"""Kapali dongu dogrulama plani: cevrimdisi dedektor kararlarini (karar karesi) Isaac Sim'de DONDURMA ile yeniden oynat.

Ayni kosu (ayni seed, ayni sensor parametreleri) karar karesinde durdurulur; robotun gercekten guvenle durup durmadigi
(on ayak indi mi, dustu mu, kenara kalan pay) olculur ve cevrimdisi tahminle karsilastirilir.
Ayni (kosu, kare) cifti birden fazla yontemde cikiyorsa bir kez kosulur.
"""
import argparse
import csv
import json

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
ap.add_argument("--decisions", required=True, help="eval/decisions_test.csv")
ap.add_argument("--methods", nargs="+", default=["B_fw", "D_opt", "CUSUM_D", "LR_twin"])
ap.add_argument("--out", required=True)
ap.add_argument("--only-events", action="store_true")
a = ap.parse_args()

base = {e["tag"]: e for e in json.load(open(a.plan, encoding="utf-8"))}
pairs = {}
for r in csv.DictReader(open(a.decisions, encoding="utf-8")):
    if r["method"] not in a.methods or r["decision_frame"] in ("", "None"):
        continue
    if a.only_events and r["event"] != "1":
        continue
    k = (r["tag"], int(r["decision_frame"]))
    pairs.setdefault(k, []).append((r["method"], r["outcome"]))
plan = []
for (tag, fd), ms in sorted(pairs.items()):
    e = dict(base[tag])
    e["tag"] = "fz_%s_f%d" % (tag, fd)
    e["freeze_fi"] = fd
    e["src_tag"] = tag
    e["methods"] = [m for m, _ in ms]
    e["predicted"] = sorted(set(o for _, o in ms))
    plan.append(e)
json.dump(plan, open(a.out, "w", encoding="utf-8"), indent=1)
print("dogrulama kosusu:", len(plan))
