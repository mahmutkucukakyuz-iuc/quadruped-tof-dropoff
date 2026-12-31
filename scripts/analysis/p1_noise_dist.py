#!/usr/bin/env python3
"""Uzaklikla buyuyen ToF gurultusu (2026-12-23): kayitli acik dongu test kosularina, simulatorun plan anahtari
noise_dist=1 ile uretecegi gurultunun AYNISINI cevrimdisi uygular (ayni seed, ayni dizi, ayni yuvarlama).
Kazanc: Komarizadehasl vd. 2022, Tablo 3, VL53L0X (isik yok), 290 mm'ye gore. Isaac ile karsilastirma: --check
Cikti: P1_basamak_ts_nds_<tag>.csv, plan_nds.json, plan_nds_runs.csv"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
PLANS = os.path.join(ROOT, "plans")
NDS = os.path.join(OUTD, "nds")          # generated files go here, never into DATA
D, SD = (290.0, 340.0, 440.0, 540.0, 640.0), (7.3, 8.8, 13.2, 18.1, 24.4)
gain = lambda d: float(np.interp(d, D, SD)) / SD[0]
ts = lambda t: list(csv.DictReader(open(os.path.join(DATA, "P1_basamak_ts_%s.csv" % t), encoding="utf-8")))


def synth(e, rows, g):
    """g(d): carpan. Bozuk okumalar (inj_bad) ve isin isabetsizligi degismez."""
    z = np.random.RandomState(int(e["seed"])).randn(2840 if e["event"] else max(3679, len(rows)))
    out = []
    for i, r in enumerate(rows):
        if r["inj_bad"] == "1" or r["truth_tof_mm"] == "" or r["tof_meas_mm"] == "":
            out.append(r["tof_meas_mm"]); continue
        d = float(r["truth_tof_mm"])
        out.append(int(round(d + g(d) * float(e["sigma_mm"]) * z[i])))
    return out


num = lambda v: None if v in ("", None) else float(v)
if __name__ == "__main__":
    if "--check" in sys.argv:
        for e in json.load(open(os.path.join(PLANS, "plan_noised_isaac.json"))):
            base, isa = ts(e["src_tag"]), ts(e["tag"]); s = synth(e, base, gain); n = min(len(isa), len(s))
            dif = [i for i in range(n) if num(s[i]) != num(isa[i]["tof_meas_mm"])]
            print(e["tag"], "h", e["h_mm"], "kare", n, "farkli", len(dif), "ilk", dif[:1], "en buyuk fark", max([abs((num(s[i]) or 0) - (num(isa[i]["tof_meas_mm"]) or 0)) for i in dif] or [0]))
        sys.exit()
    os.makedirs(NDS, exist_ok=True)
    main = [e for e in json.load(open(os.path.join(PLANS, "plan_main.json"), encoding="utf-8")) if e["split"] == "test"]
    runs = {r["tag"]: r for r in csv.DictReader(open(os.path.join(DATA, "plan_main_runs.csv"), encoding="utf-8"))}
    plan, rr, bad, mx, over = [], [], 0, 0.0, 0
    for e in main:
        rows = ts(e["tag"]); one = synth(e, rows, lambda d: 1.0)
        bad += sum(num(a) != num(r["tof_meas_mm"]) for a, r in zip(one, rows))
        g = [gain(float(r["truth_tof_mm"])) for r in rows if r["truth_tof_mm"]]; mx = max(mx, max(g)); over += any(x > 1.0 for x in g)
        new = synth(e, rows, gain); t = "nds_" + e["tag"]
        for r, v in zip(rows, new): r["tof_meas_mm"] = v
        with open(os.path.join(NDS, "P1_basamak_ts_%s.csv" % t), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        plan.append(dict(e, tag=t, split="noised", src_tag=e["tag"])); rr.append(dict(runs[e["tag"]], tag=t))
    json.dump(plan, open(os.path.join(NDS, "plan_nds.json"), "w"), indent=0)
    with open(os.path.join(NDS, "plan_nds_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rr[0].keys()); w.writeheader(); w.writerows(rr)
    print("kosu", len(plan), "| kazanc 1 iken kayitla farkli ornek:", bad, "| en buyuk kazanc %.2f" % mx, "| 290 mm'yi asan kosu", over)
