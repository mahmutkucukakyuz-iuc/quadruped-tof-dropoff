#!/usr/bin/env python3
"""P1 ana veri seti plani: olayli + olaysiz acik dongu kosulari, alan rastgelelestirmesi (domain randomization).

Her kosu icin rastgele: basamak yuksekligi (h), baslangic mesafesi, ToF gurultusu, bozuk okuma olasiligi, gecikme ve
ToF montaj acisi hatasi (ikiz bunu bilmez). Egitim / test ayrimi seed ile yapilir (yarisi egitim, yarisi test).
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n-event", type=int, default=120)
ap.add_argument("--n-noevent", type=int, default=40)
ap.add_argument("--h-min", type=float, default=10.0)
ap.add_argument("--h-max", type=float, default=150.0)
ap.add_argument("--h-log", action="store_true", help="h log-duzgun (alcak basamaklar daha sik)")
ap.add_argument("--seed0", type=int, default=1000)
ap.add_argument("--rng", type=int, default=20261206)
ap.add_argument("--up", action="store_true", help="yukari basamak / alcak engel: h_mm negatif yazilir")
ap.add_argument("--prefix", default="ev")
a = ap.parse_args()

rs = np.random.RandomState(a.rng)
plan = []


def sensor():
    return {"sigma_mm": float(np.round(rs.uniform(3.0, 8.0), 2)),
            "bad_prob": float(np.round(rs.uniform(0.0, 0.05), 4)),
            "delay_s": float(rs.choice([0.02, 0.04, 0.06, 0.08])),
            "pitch_err_deg": float(np.round(np.clip(rs.normal(0.0, 1.5), -3.0, 3.0), 2))}


# olayli: yukseklik tabakali (her tabakada esit sayi) -> egitim ve test ayni dagilim
edges = np.geomspace(a.h_min, a.h_max, 7) if a.h_log else np.linspace(a.h_min, a.h_max, 7)
for i in range(a.n_event):
    b = i % 6
    h = float(np.round(rs.uniform(edges[b], edges[b + 1]), 1))
    e = {"tag": "%s%03d" % (a.prefix, i + 1), "seed": a.seed0 + i + 1, "event": 1, "h_mm": -h if a.up else h,
         "start_mm": float(np.round(rs.uniform(50.0, 250.0), 1)), "freeze_fi": None,
         "split": "train" if (i // 6) % 2 == 0 else "test"}
    e.update(sensor())
    plan.append(e)
for i in range(a.n_noevent):
    e = {"tag": "ne%03d" % (i + 1), "seed": a.seed0 + 500 + i + 1, "event": 0, "h_mm": None, "start_mm": None,
         "freeze_fi": None, "split": "train" if i % 2 == 0 else "test"}
    e.update(sensor())
    plan.append(e)
# kosu sirasi karisik (zaman etkisi olmasin), ama tekrarlanabilir
order = rs.permutation(len(plan))
plan = [plan[k] for k in order]
json.dump(plan, open(a.out, "w", encoding="utf-8"), indent=1)
print("plan", len(plan), "olayli", a.n_event, "olaysiz", a.n_noevent, "h tabakalari", [round(x, 1) for x in edges])
