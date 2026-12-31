#!/usr/bin/env python3
"""Kapali dongu dogrulamasi: cevrimdisi tahmin edilen sonuc ile karar karesinde DONDURULAN Isaac kosusunun gercek sonucu."""
import csv
import json
import sys
from collections import Counter

plan = {e["tag"]: e for e in json.load(open(sys.argv[1], encoding="utf-8"))}
runs = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
out_json = sys.argv[3]
rows, conf = [], Counter()
for r in runs:
    e = plan.get(r["tag"])
    if not e:
        continue
    pred = e["predicted"][0] if len(e["predicted"]) == 1 else "/".join(e["predicted"])
    down = r["front_foot_descended"] == "1"
    fell = r["fell"] == "1"
    lab = r["label"]
    if lab == "erken_durus":
        act = "erken_durus"
    elif down or fell:
        act = "kacirdi_dustu" if fell else "kacirdi"
    else:
        act = "guvenli_durus"
    conf[(pred, act)] += 1
    rows.append({"tag": r["tag"], "methods": "+".join(e["methods"]), "h_mm": e["h_mm"], "freeze_fi": e["freeze_fi"],
                 "predicted": pred, "actual": act, "feet_to_edge_at_stop_mm": r["front_feet_to_edge_at_stop_mm"],
                 "feet_to_edge_final_mm": r["front_feet_to_edge_final_mm"], "max_tilt_deg": r["max_tilt_deg"]})
agree = sum(v for (p, a), v in conf.items() if p == a)
edges = [(float(x["feet_to_edge_at_stop_mm"]), float(x["feet_to_edge_final_mm"])) for x in rows
         if x["actual"] == "guvenli_durus" and x["feet_to_edge_final_mm"] not in ("", None)]
drift = [a - b for a, b in edges]
res = {"n": len(rows), "agree": agree, "confusion": {"%s -> %s" % k: v for k, v in sorted(conf.items())},
       "final_edge_mm_min": min(b for a, b in edges) if edges else None,
       "drift_after_stop_mm_mean": sum(drift) / len(drift) if drift else None,
       "drift_after_stop_mm_max": max(drift) if drift else None,
       "max_tilt_safe_deg": max(float(x["max_tilt_deg"]) for x in rows if x["actual"] == "guvenli_durus") if rows else None,
       "rows": rows}
json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, ensure_ascii=False))
