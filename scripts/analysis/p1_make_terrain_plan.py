#!/usr/bin/env python3
"""Zemin dayaniklilik plani (2026-12-17). Esikler DONDURULMUS kalir; bu kosular yalniz test icindir.

Iki bolum:
  * Engebe (rough): plan_main test kosularinin (60 basamak + 20 duz) AYNISI, ustune engebeli zemin.
    Ayni seed, ayni sensor parametreleri, ayni basamak ve baslangic; basamak kosularinda gurultu dizisi
    2026-12-06 uzunlugunda (nf_noise=2840), boylece duz zemindeki esiyle BIREBIR ayni gurultuyu gorur.
  * Asagi rampa: kenardan baslayan, ramp_deg egimli, h_mm derinlikli rampa; sensor parametreleri
    test basamak kosularindan sirayla alinir, seed'ler yeni (1301..).
Calistirma: python p1_make_terrain_plan.py <cikti.json> [--rough 5 10] [--ramps 5 10 15 20 30] [--ramp-depth 60] [--pilot]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--main", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "plans", "plan_main.json"))
ap.add_argument("--rough", type=float, nargs="*", default=[5.0, 10.0])
ap.add_argument("--ramps", type=float, nargs="*", default=[5.0, 10.0, 15.0, 20.0, 30.0])
ap.add_argument("--ramp-depth", type=float, default=60.0)
ap.add_argument("--ramp-starts", type=int, default=4)
ap.add_argument("--pilot", action="store_true", help="kisa deneme: her bolumden birkac kosu")
args = ap.parse_args()

main = json.load(open(args.main, encoding="utf-8"))
test = [e for e in main if e.get("split") == "test" and e.get("freeze_fi") is None]
ev = [e for e in test if e["event"]]
ne = [e for e in test if not e["event"]]
plan = []
for A in args.rough:
    src = (ev[:3] + ne[:1]) if args.pilot else (ev + ne)
    for e in src:
        x = dict(e)
        x["tag"] = "r%ds_%s" % (int(A), e["tag"])
        x["rough_mm"] = A
        x["rough_from_spawn"] = True
        x["split"] = "rough%ds" % int(A)
        x["src_tag"] = e["tag"]
        if e["event"]:
            x["nf_noise"] = 2840
        plan.append(x)
k = 0
for deg in args.ramps:
    for j in range(1 if args.pilot else args.ramp_starts):
        s = ev[k % len(ev)]
        k += 1
        seed = 1300 + k
        plan.append({"tag": "rp%d_%02d" % (int(deg), j), "seed": seed, "event": 1, "h_mm": args.ramp_depth,
                     "start_mm": 60.0 + 50.0 * j, "freeze_fi": None, "split": "ramp%d" % int(deg),
                     "sigma_mm": s["sigma_mm"], "bad_prob": s["bad_prob"], "delay_s": s["delay_s"],
                     "pitch_err_deg": s["pitch_err_deg"], "ramp_deg": deg, "src_tag": s["tag"]})
json.dump(plan, open(args.out, "w", encoding="utf-8"), indent=0)
print("plan %d kosu -> %s" % (len(plan), args.out))
