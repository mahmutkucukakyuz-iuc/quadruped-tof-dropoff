#!/usr/bin/env python3
"""P1 basamak/kenar: acik dongu kayitlari uzerinde dedektorlerin CEVRIMDISI degerlendirmesi.

Her kosunun ham ToF akisi (gurultu, aykiri okuma, gecikme dahil) Isaac Sim'de acik dongude kaydedildi. Dedektorler
karar verene kadar pasif oldugu ve gurultu kare indeksli oldugu icin, karar anina kadarki akis kapali dongudeki
akisin aynisidir; boylece her yontem AYNI 100+ kosu uzerinde, ayni kosullarla karsilastirilir. Karar karesinde
durdurmanin gercek sonucu ayrica kapali dongu (dondurma) kosulariyla dogrulanir (p1_validate).

Yontemler (hepsi ayni akistan; esikler YALNIZ egitim kosularindan):
  B_fw    : firmware otonom.py kurali aynen: medyan-3 blok > TABAN + 60 mm (TABAN ayakta kalibre).
  B_opt   : ayni ozellik (medyan-3 - TABAN), esik optimize: egitimde yanlis durus sifir olan en kucuk esik.
  D_6s    : ikiz artigi (medyan-3 olcum - medyan-3 ikiz beklentisi), esik = medyan + 6 x robust sigma (olaysiz egitim).
  D_opt   : ikiz artigi, esik B_opt ile ayni olcutle optimize (ikizin katkisini esit kosulda ayirmak icin).
  CUSUM_B : ornek bazinda (olcum - TABAN) uzerinde tek yonlu robust CUSUM (Huber kirpma), h optimize.
  CUSUM_D : ornek bazinda ikiz artigi uzerinde ayni CUSUM.
  LR_raw  : lojistik regresyon (numpy), ikizsiz ozellikler (olcum - TABAN istatistikleri, bos okuma sayisi).
  LR_twin : ayni model + ikiz artigi ozellikleri.
Calistirma: python scripts/analysis/p1_evaluate.py --runs data/plan_main_runs.csv --plan plans/plan_main.json --twin kin --stop-mode fren --h-ok 28 --h-safe 23 --out out/eval_fren_kin
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("DT_DATA", os.path.join(ROOT, "data"))        # runs + time series (Kaggle dataset)
OUTD = os.environ.get("DT_OUT", os.path.join(ROOT, "out"))          # regenerated results
FRAME_S = 0.02
TOF_N = 3
ARMED = ("basla", "dongu")
B_FW_MM = 60.0                # otonom.py KENAR_ESIK_MM ve KENAR_ENGEL_MM (ikisi de 60)
SPEED_MM_S = 15.7          # isaac_walk.json: duz zeminde ortalama ilerleme (yanlis durus / metre icin)
INF = 1e9

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--plan", nargs="+", required=True)
ap.add_argument("--ts-dir", default=DATA)
ap.add_argument("--out", default=os.path.join(OUTD, "eval"))
ap.add_argument("--margin-fr", type=int, default=0, help="guvenli durus icin ayak inmeden en az kac kare once")
ap.add_argument("--no-figs", action="store_true")
ap.add_argument("--stop-mode", choices=("fren", "anlik"), default="fren",
                help="fren: DUR'dan sonra sonraki FREN noktasini izleyen SINIR pozunda durur (firmware); anlik: karar karesinde")
ap.add_argument("--h-safe", type=float, default=25.0, help="in-ya-da-dur karari: kestirilen yukseklik bundan kucukse in (mm)")
ap.add_argument("--h-ok", type=float, default=None, help="dogruluk sinifi: bu yukseklige kadar (dahil) basamak guvenle inilebilir (iniş testinden)")
ap.add_argument("--direction", choices=("down", "up"), default="down",
                help="down: asagi basamak/kenar (okuma uzar); up: yukari basamak/alcak engel (okuma kisalir)")
ap.add_argument("--twin", choices=("kin", "tablo"), default="kin",
                help="kin: ikiz beklentisi = ileri kinematik + basta hizalama (egitim verisi yok); tablo: + egitim duz kosularindan faz duzeltmesi")
ap.add_argument("--gait", default=os.path.join(ROOT, "config", "gait_forward.csv"))
ap.add_argument("--thr-mode", choices=("cost", "zfa"), default="cost",
                help="cost: egitimde maliyet en kucuk (kacirip dusme 5, kacirma 2, yanlis durus 1); zfa: egitimde yanlis durus sifir olan en kucuk esik")
ap.add_argument("--test-split", default="test",
                help="degerlendirilecek bolum (zemin kosulari: rough3, rough6, rough10, ramp10 ...); egitim HER ZAMAN 'train'")
ap.add_argument("--rear", action="store_true",
                help="arka ToF kayitliysa ek kural CUSUM_R: on artik + arka artik (yalpa terimi birbirini goturur)")
ap.add_argument("--adapt-fr", type=int, default=0,
                help=">0: ek kural CUSUM_A: ikiz artigi, son N varista (CUSUM sifirken) artik medyanina gore yeniden hizalanir; "
                     "k ve kirpma CUSUM_D ile ayni, esik egitimde ayni maliyet olcutuyle (2026-12-17, engebe testi sonrasi)")
args = ap.parse_args()
SG = -1.0 if args.direction == "up" else 1.0
os.makedirs(args.out, exist_ok=True)


def f_or_none(x):
    return None if x in ("", None) else float(x)


def fr(t):
    return None if t is None else int(round(t / FRAME_S)) - 1


# ------------------------------------------------------------------ yukleme
plan = {}
for p in args.plan:
    for e in json.load(open(p, encoding="utf-8")):
        plan[e["tag"]] = e
runs = []
for rp in args.runs:
    for r in csv.DictReader(open(rp, encoding="utf-8")):
        if r["tag"] in plan and plan[r["tag"]].get("freeze_fi") is None:
            r["split"] = plan[r["tag"]].get("split", "test")
            runs.append(r)
print("kosu:", len(runs), "egitim", sum(r["split"] == "train" for r in runs), "test", sum(r["split"] == "test" for r in runs))


def load_ts(tag):
    rows = list(csv.DictReader(open(os.path.join(args.ts_dir, "P1_basamak_ts_%s.csv" % tag), encoding="utf-8")))
    return rows


class Stream:
    """Ham akistan durum deposunun yeniden kurulmasi (P1_basamak.StateStore ile birebir)."""

    def __init__(self, run):
        self.run = run
        self.rows = load_ts(run["tag"])
        self.delay = int(run["delay_fr"])
        n = len(self.rows)
        self.phase = [r["phase"] for r in self.rows]
        self.key = [int(r["key"]) for r in self.rows]
        self.meas = [f_or_none(r["tof_meas_mm"]) for r in self.rows]
        self.fk = [float(r["twin_fk_mm"]) for r in self.rows]
        self.has_rear = "rear_meas_mm" in self.rows[0]
        self.meas_r = [f_or_none(r["rear_meas_mm"]) for r in self.rows] if self.has_rear else None
        self.fk_r = [float(r["rear_twin_fk_mm"]) for r in self.rows] if self.has_rear else None
        self.on_lower = [int(r["truth_on_lower"]) for r in self.rows]
        self.feet_edge = [f_or_none(r["truth_front_feet_to_edge_mm"]) for r in self.rows]
        self.sim_blocks = {i: (f_or_none(r["block_med_mm"]), f_or_none(r["block_exp_twin_mm"]))
                           for i, r in enumerate(self.rows) if r["block_new"] == "1"}
        # varislar: kare fi'de olculen ornek fi + delay karesinde depoya girer
        self.arrivals = []                     # (varis karesi, olcum karesi)
        for mf in range(n):
            af = mf + self.delay
            if af < n:
                self.arrivals.append((af, mf))
        self.blocks = []                       # (tamamlanma karesi, [olcum kareleri])
        acc = []
        for af, mf in self.arrivals:
            acc.append(mf)
            if len(acc) >= TOF_N:
                self.blocks.append((af, acc))
                acc = []
        # TABAN (kenar_kalibre): faz 'kalibre' ve k >= 5 olan bloklarin medyanlari, son 3'u 30 mm icinde
        self.taban = None
        kal = []
        for af, mfs in self.blocks:
            if all(self.phase[m] == "kalibre" and self.key[m] >= 5 for m in mfs):
                kal.append(med([self.meas[m] for m in mfs]))
                last = kal[-3:]
                if len(last) == 3 and None not in last and max(last) - min(last) <= 30.0:
                    self.taban = sorted(last)[1]
                    break
        self.t_cross = fr(f_or_none(run["t_cross_s"]))
        self.t_down = fr(f_or_none(run["t_front_foot_down_s"]))
        self.event = int(run["event"])
        self.h = f_or_none(run["step_h_mm"])
        self.fell = int(run["fell"])
        if self.h is not None and self.h < 0:            # yukari basamak / engel
            self.h = -self.h
            self.climb_ok = climb_ok(self.rows, self.h, run)
            self.fell = int(self.fell or not self.climb_ok)   # tehlike: dustu ya da asamadi
        self.armed_frames = sum(1 for p in self.phase if p in ARMED)


FOOT_R_MM = 15.0


def climb_ok(rows, h, run):
    """Engel asildi mi: kosu sonunda iki on ayak da ust yuzde (z >= h + R - 4 mm, kenarin 20 mm otesinde)
    ve son 10 s'de govde >= 20 mm ilerledi (takili kalmadi)."""
    if not rows:
        return False
    last = rows[-1]
    t_end = float(last["t_s"])
    on_top = (float(last["truth_front_feet_to_edge_mm"]) < -20.0 and
              min(float(last["truth_fl_z_mm"]), float(last["truth_fr_z_mm"])) >= h + FOOT_R_MM - 4.0)
    x_end = float(last["truth_base_x_m"])
    x_prev = next((float(r["truth_base_x_m"]) for r in rows if float(r["t_s"]) >= t_end - 10.0), x_end)
    return bool(on_top and (x_end - x_prev) * 1000.0 >= 20.0 and run["fell"] != "1")


def med(vals):
    v = sorted(x for x in vals if x is not None)
    return v[len(v) // 2] if v else None


def _fren_map(path):
    rows = [ln for ln in open(path, encoding="utf-8").read().splitlines() if ln.strip() and not ln.startswith("#")]
    fl, n = {}, 0
    for r in csv.DictReader(rows):
        if r["phase"] == "dongu":
            n += 1
            if int(r["flag"] or 0):
                fl[int(r["k"])] = int(r["flag"])
    sin = sorted(k for k, f in fl.items() if f & 1)
    return {k: min(sin, key=lambda q: (q - k) % n) for k, f in fl.items() if f & (8 | 16)}


FREN_K = _fren_map(args.gait)


def brake(s, fd):
    """DUR karesi -> robotun durdugu kare (P1_basamak.brake_idx ile ayni kural)."""
    if fd is None or args.stop_mode == "anlik":
        return fd
    n = len(s.phase)
    for j in range(fd, n):
        if s.phase[j] == "dongu" and s.key[j] in FREN_K:
            tk = FREN_K[s.key[j]]
            for m in range(j, n):
                if s.phase[m] == "dongu" and s.key[m] == tk:
                    return m
            return fd
    return fd


streams = [Stream(r) for r in runs]

# ------------------------------------------------------------------ yeniden kurulum dogrulamasi (sim bloklari ile birebir mi)
mism = 0
for s in streams:
    for af, mfs in s.blocks:
        if af in s.sim_blocks:
            sm, se = s.sim_blocks[af]
            om = med([s.meas[m] for m in mfs])
            if not ((sm is None and om is None) or (sm is not None and om is not None and abs(sm - om) < 1e-6)):
                mism += 1
    if s.taban is not None and abs(s.taban - float(s.run["taban_mm"])) > 1e-6:
        mism += 1
print("yeniden kurulum uyusmazligi:", mism)

train = [s for s in streams if s.run["split"] == "train"]
test = [s for s in streams if s.run["split"] == args.test_split]
if args.rear:
    _nr = [s.run["tag"] for s in train + test if not s.has_rear]
    if _nr:
        raise SystemExit("--rear: arka ToF kaydi olmayan kosular: %s" % _nr[:5])

# ------------------------------------------------------------------ ikiz hizalamasi
# (1) kosu basinda, ayakta kalibrasyon sirasinda ikiz fiziksel robotla hizalanir: d_off = medyan(olcum - ileri kinematik)
#     (TABAN kalibrasyonunun ikizdeki karsiligi; montaj acisi hatasi gibi sabit sapmalari alir)
# (2) faz duzeltmesi (faz, k) yalniz EGITIM olaysiz kosularindan: medyan(olcum - ileri kinematik - d_off)
for s in streams:
    v = [s.meas[mf] - s.fk[mf] for af, mf in s.arrivals
         if s.phase[mf] == "kalibre" and s.key[mf] >= 5 and s.meas[mf] is not None and s.phase[af] == "kalibre"]
    s.d_off = float(sorted(v)[len(v) // 2]) if v else 0.0          # P1_basamak ile ayni (ust medyan)
    if args.rear and s.has_rear:                                     # arka ToF icin ayni ayakta hizalama
        vr = [s.meas_r[mf] - s.fk_r[mf] for af, mf in s.arrivals
              if s.phase[mf] == "kalibre" and s.key[mf] >= 5 and s.meas_r[mf] is not None and s.phase[af] == "kalibre"]
        s.d_off_r = float(sorted(vr)[len(vr) // 2]) if vr else 0.0
acc = {}
for s in train:
    if s.event:
        continue
    for af, mf in s.arrivals:
        if s.meas[mf] is not None:
            acc.setdefault("%s:%d" % (s.phase[mf], s.key[mf]), []).append(s.meas[mf] - s.fk[mf] - s.d_off)
BIAS = {k: float(np.median(v)) for k, v in acc.items()} if args.twin == "tablo" else {}


def expect(s, mf):
    return s.fk[mf] + s.d_off + BIAS.get("%s:%d" % (s.phase[mf], s.key[mf]), 0.0)


# ------------------------------------------------------------------ skor dizileri: her yontem icin (karar karesi, skor)
def block_scores(s, kind):
    out = []
    for af, mfs in s.blocks:
        if s.phase[af] not in ARMED or not all(s.phase[m] in ARMED for m in mfs):
            continue
        vals = [s.meas[m] for m in mfs]
        d = med(vals)
        if d is None:
            out.append((af, INF))
            continue
        if kind == "B":
            out.append((af, SG * (d - s.taban) if s.taban is not None else -INF))
        else:
            e = med([expect(s, m) for m, v in zip(mfs, vals) if v is not None])
            out.append((af, SG * (d - e)))
    return out


def sample_resid(s, kind, mf):
    v = s.meas[mf]
    if v is None:
        return None
    if kind == "A":                      # cevrimici yeniden hizalanmis ikiz artigi (adapt_scores doldurur)
        return s.ra.get(mf)
    if kind == "R":                      # on + arka ikiz artigi; arka okuma yoksa yalniz on artik
        rf = v - expect(s, mf)
        vr = s.meas_r[mf]
        rr = 0.0 if vr is None else vr - s.fk_r[mf] - s.d_off_r
        return SG * (rf + rr)
    return SG * (v - (s.taban if kind == "B" else expect(s, mf)))


def robust_sigma(x):
    x = np.asarray(x, dtype=float)
    m = np.median(x)
    return float(m), float(1.4826 * np.median(np.abs(x - m)))


# olaysiz egitimden ornek bazinda artik dagilimi (CUSUM parametreleri)
CUSUM_PAR = {}
for kind in (("B", "D", "R") if args.rear else ("B", "D")):
    xs = [sample_resid(s, kind, mf) for s in train if not s.event for af, mf in s.arrivals
          if s.phase[mf] in ARMED and s.phase[af] in ARMED]
    xs = [x for x in xs if x is not None]
    m, sg = robust_sigma(xs)
    CUSUM_PAR[kind] = {"mu": m, "sigma": sg, "k": m + 1.0 * sg, "clip": 6.0 * sg}


def cusum_scores(s, kind):
    p = CUSUM_PAR[kind]
    S, out = 0.0, []
    for af, mf in s.arrivals:
        if s.phase[mf] not in ARMED or s.phase[af] not in ARMED:
            S = 0.0
            continue
        r = sample_resid(s, kind, mf)
        z = p["clip"] if r is None else max(-p["clip"], min(p["clip"], r - p["k"]))
        S = max(0.0, S + z)
        out.append((af, S))
    return out


def adapt_scores(s):
    """CUSUM_A: ikiz artigi r eksi son N varistaki artiklarin medyani (cevrimici hizalama; ayakta hizalamanin
    yurudukce guncellenmesi). Referans yalniz S = 0 iken guncellenir: birikim basladiginda donar, boylece basamak
    referansa karismaz. k ve kirpma CUSUM_D'den (duz zemin egitimi). Yeniden hizalanmis artik s.ra'da saklanir."""
    p = CUSUM_PAR["D"]
    N, NMIN = args.adapt_fr, max(10, args.adapt_fr // 4)
    S, out, buf = 0.0, [], []
    s.ra = {}
    for af, mf in s.arrivals:
        if s.phase[mf] not in ARMED or s.phase[af] not in ARMED:
            S = 0.0
            continue
        r = sample_resid(s, "D", mf)
        base = float(np.median(buf)) if len(buf) >= NMIN else 0.0
        ra = None if r is None else r - base
        s.ra[mf] = ra
        z = p["clip"] if ra is None else max(-p["clip"], min(p["clip"], ra - p["k"]))
        S = max(0.0, S + z)
        if S <= 0.0 and r is not None:
            buf.append(r)
            if len(buf) > N:
                buf.pop(0)
        out.append((af, S))
    return out


# lojistik regresyon ozellikleri: her varista son 6 ornek penceresi
def window_feats(s, use_twin):
    feats, frames, labels = [], [], []
    win = []
    for af, mf in s.arrivals:
        if s.phase[mf] not in ARMED or s.phase[af] not in ARMED:
            win = []
            continue
        win.append(mf)
        win = win[-6:]
        if len(win) < 3:
            continue
        rawr = [sample_resid(s, "B", m) for m in win]
        f = []
        groups = [("B", rawr)]
        if use_twin:
            groups.append(("D", [sample_resid(s, "D", m) for m in win]))
        for _, rr in groups:
            v3 = [x for x in rr[-3:] if x is not None]
            v6 = [x for x in rr if x is not None]
            f += [np.median(v3) if v3 else 0.0, min(v3) if v3 else 0.0, max(v3) if v3 else 0.0,
                  np.median(v6) if v6 else 0.0, np.mean(v6) if v6 else 0.0]
        f.append(sum(1 for m in win if s.meas[m] is None))
        feats.append(f)
        frames.append(af)
        labels.append(1 if sum(s.on_lower[m] for m in win[-3:]) >= 2 else 0)
    return feats, frames, labels


def lr_fit(X, y, l2=1e-2, iters=3000, lr=0.1):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    wpos = 0.5 / max(y.mean(), 1e-6)
    wneg = 0.5 / max(1 - y.mean(), 1e-6)
    sw = np.where(y > 0, wpos, wneg)
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (sw * (p - y)) / len(y) + l2 * np.r_[w[:-1], 0]
        w -= lr * g
    return {"w": w, "mu": mu, "sd": sd}


def lr_prob(m, X):
    X = np.asarray(X, float)
    Z = np.hstack([(X - m["mu"]) / m["sd"], np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-Z @ m["w"]))


LR = {}
for name, tw in (("LR_raw", False), ("LR_twin", True)):
    X, y = [], []
    for s in train:
        f, _, l = window_feats(s, tw)
        if s.event and s.t_down is not None:          # ayak indikten sonrasi egitime girmez
            keep = [i for i, af in enumerate(_) if af < s.t_down]
            f, l = [f[i] for i in keep], [l[i] for i in keep]
        X += f
        y += l
    LR[name] = (lr_fit(X, y), tw)
    print(name, "egitim ornegi", len(y), "pozitif", int(sum(y)))


def lr_scores(s, name):
    m, tw = LR[name]
    f, frames, _ = window_feats(s, tw)
    if not f:
        return []
    return list(zip(frames, lr_prob(m, f)))


def persist(sc, k=2):
    """Kalicilik: art arda k blok esigi asmali (skor = son k blok skorunun en kucugu)."""
    out = []
    for i, (af, v) in enumerate(sc):
        if i + 1 >= k:
            out.append((af, min(x for _, x in sc[i + 1 - k:i + 1])))
    return out


METHODS = {
    "B_fw": lambda s: block_scores(s, "B"),
    "B_opt": lambda s: block_scores(s, "B"),
    "D_6s": lambda s: block_scores(s, "D"),
    "D_opt": lambda s: block_scores(s, "D"),
    "CUSUM_B": lambda s: cusum_scores(s, "B"),
    "CUSUM_D": lambda s: cusum_scores(s, "D"),
    "LR_raw": lambda s: lr_scores(s, "LR_raw"),
    "LR_twin": lambda s: lr_scores(s, "LR_twin"),
    "B_fw_k2": lambda s: persist(block_scores(s, "B")),
    "D_6s_k2": lambda s: persist(block_scores(s, "D")),
}
if args.rear:
    METHODS["CUSUM_R"] = lambda s: cusum_scores(s, "R")
if args.adapt_fr > 0:
    METHODS["CUSUM_A"] = adapt_scores
SC = {m: {id(s): f(s) for s in streams} for m, f in METHODS.items()}


def neg_max(s, scores):
    """Negatif bolgedeki en buyuk skor: olaysizda tum yuruyus, olaylida isin basamagi gormeden onceki kisim."""
    lim = None if not s.event else s.t_cross
    v = [sc for af, sc in scores if lim is None or af < lim]
    return max(v) if v else -INF


def decide(scores, thr):
    for af, sc in scores:
        if sc > thr:
            return af
    return None


def outcome(s, fd):
    if not s.event:
        return "dogru_devam" if fd is None else "yanlis_durus"
    if fd is None:
        return "kacirdi_dustu" if s.fell else "kacirdi"
    if s.t_cross is not None and fd < s.t_cross:
        return "erken_durus"
    if s.t_cross is None:
        return "erken_durus"
    fs = brake(s, fd)
    if s.t_down is not None and fs >= s.t_down - args.margin_fr:
        return "kacirdi_dustu" if s.fell else "kacirdi"
    return "guvenli_durus"


# ------------------------------------------------------------------ esikler (yalniz egitimden)
COST = {"kacirdi_dustu": 5.0, "kacirdi": 2.0, "yanlis_durus": 1.0, "erken_durus": 1.0}


def train_cost(name, thr):
    return sum(COST.get(outcome(s, decide(SC[name][id(s)], thr)), 0.0) for s in train)


THR, THR_ZFA, THR_COST = {"B_fw": B_FW_MM, "B_fw_k2": B_FW_MM}, {}, {}
for name in ("B_opt", "D_opt", "CUSUM_B", "CUSUM_D", "LR_raw", "LR_twin") + (("CUSUM_R",) if args.rear else ()) + (("CUSUM_A",) if args.adapt_fr > 0 else ()):
    nm = max(neg_max(s, SC[name][id(s)]) for s in train)
    THR_ZFA[name] = nm + (1e-3 if name.startswith("LR") else 0.5)    # egitimde yanlis durus sifir olan en kucuk esik
    vals = np.array(sorted(set(sc for s in train for af, sc in SC[name][id(s)] if abs(sc) < INF)))
    cand = list(np.quantile(vals, np.linspace(0.0, 1.0, 300))) + [THR_ZFA[name]]
    costs = [train_cost(name, c) for c in cand]
    cmin = min(costs)
    tied = sorted(c for c, k in zip(cand, costs) if k == cmin)
    THR_COST[name] = float(tied[len(tied) // 2])          # esit maliyetliler arasinda ortadaki (en saglam) esik
    THR[name] = THR_COST[name] if args.thr_mode == "cost" else THR_ZFA[name]
res_d = [sc for s in train if not s.event for af, sc in SC["D_6s"][id(s)] if sc < INF]
m_, sg_ = robust_sigma(res_d)
THR["D_6s"] = m_ + 6.0 * sg_
THR["D_6s_k2"] = THR["D_6s"]
print("esikler:", json.dumps({k: round(float(v), 4) for k, v in THR.items()}))


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    from math import comb
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


H_BINS = None


def evaluate(set_, thr_map):
    out = {}
    for m in METHODS:
        rows = []
        for s in set_:
            fd = decide(SC[m][id(s)], thr_map[m])
            oc = outcome(s, fd)
            fs = brake(s, fd)
            edge = s.feet_edge[fs] if (fd is not None and oc == "guvenli_durus") else None
            lat = None if (fd is None or s.t_cross is None or fd < s.t_cross) else (fd - s.t_cross) * FRAME_S
            rows.append({"tag": s.run["tag"], "event": s.event, "h": s.h, "fd": fd, "oc": oc, "edge": edge,
                         "lat": lat, "fell_open": s.fell})
        out[m] = rows
    return out


def neg_walk_m(set_):
    """Tehlikesiz yuruyus mesafesi: olaysiz kosularin tum yuruyusu + olayli kosularda isin basamagi gormeden onceki kisim."""
    fr_ = 0
    for s in set_:
        armed = [i for i, p in enumerate(s.phase) if p in ARMED]
        if not armed:
            continue
        if s.event and s.t_cross is not None:
            fr_ += max(0, s.t_cross - armed[0])
        elif not s.event:
            fr_ += len(armed)
    return fr_ * FRAME_S * SPEED_MM_S / 1000.0


def summarize(ev, set_):
    S = {}
    ne = [s for s in set_ if not s.event]
    walk_m = sum(s.armed_frames for s in ne) * FRAME_S * SPEED_MM_S / 1000.0
    negm = neg_walk_m(set_)
    for m, rows in ev.items():
        e = [r for r in rows if r["event"]]
        n = [r for r in rows if not r["event"]]
        safe = sum(r["oc"] == "guvenli_durus" for r in e)
        miss = sum(r["oc"].startswith("kacirdi") for r in e)
        falls = sum(r["oc"] == "kacirdi_dustu" for r in e)
        early = sum(r["oc"] == "erken_durus" for r in e)
        fs = sum(r["oc"] == "yanlis_durus" for r in n)
        edges = [r["edge"] for r in e if r["edge"] is not None]
        lats = [r["lat"] for r in e if r["lat"] is not None and r["oc"] == "guvenli_durus"]
        S[m] = {"event_runs": len(e), "safe_stop": safe, "safe_rate": safe / max(len(e), 1),
                "safe_ci95": wilson(safe, len(e)), "missed": miss, "falls": falls, "early_false_stop": early,
                "noevent_runs": len(n), "noevent_false_stop": fs, "false_stop_per_m": fs / walk_m if walk_m else None,
                "noevent_walk_m": walk_m, "neg_walk_m": negm,
                "false_stop_total": fs + early, "false_stop_total_per_m": (fs + early) / negm if negm else None,
                "edge_margin_mm_mean": float(np.mean(edges)) if edges else None,
                "edge_margin_mm_min": float(np.min(edges)) if edges else None,
                "latency_s_mean": float(np.mean(lats)) if lats else None,
                "latency_s_max": float(np.max(lats)) if lats else None}
        # yukseklik siniflari
        cls = {}
        for lo, hi in H_BINS:
            cr = [r for r in e if r["h"] is not None and lo <= r["h"] < hi]
            k = sum(r["oc"] == "guvenli_durus" for r in cr)
            cls["%d-%d" % (lo, hi)] = {"n": len(cr), "safe": k, "ci95": wilson(k, len(cr)),
                                       "falls": sum(r["oc"] == "kacirdi_dustu" for r in cr)}
        S[m]["by_height"] = cls
    # eslestirilmis karsilastirma: guvenli durus gostergesi
    pair = {}
    for ref in ("B_fw", "B_opt"):
        for m in ev:
            if m == ref:
                continue
            a = {r["tag"]: r["oc"] == "guvenli_durus" for r in ev[ref] if r["event"]}
            b = {r["tag"]: r["oc"] == "guvenli_durus" for r in ev[m] if r["event"]}
            only_m = sum(1 for t in a if b[t] and not a[t])
            only_ref = sum(1 for t in a if a[t] and not b[t])
            pair["%s_vs_%s" % (m, ref)] = {"only_method": only_m, "only_ref": only_ref, "mcnemar_p": mcnemar_exact(only_m, only_ref)}
    return S, pair


# yukseklik siniflari plandan
hs = sorted(s.h for s in streams if s.event and s.h is not None)
H_BINS = [(0, 20), (20, 35), (35, 50), (50, 70), (70, 100), (100, 1000)]

ev_test = evaluate(test, THR)
ev_train = evaluate(train, THR)
S_test, P_test = summarize(ev_test, test)
S_train, _ = summarize(ev_train, train)
STRATA_TEST = {}                                   # bozuk okuma olasiligina gore (S1 < %2 <= S2)
for _nm, _f in (("S1_bad_lt2", lambda s: float(s.run["bad_prob"]) < 0.02), ("S2_bad_ge2", lambda s: float(s.run["bad_prob"]) >= 0.02)):
    _sub = [s for s in test if _f(s)]
    _tags = {s.run["tag"] for s in _sub}
    _ev = {m: [r for r in rows if r["tag"] in _tags] for m, rows in ev_test.items()}
    STRATA_TEST[_nm] = summarize(_ev, _sub)[0]

# ROC: test kumesinde esik taramasi (yanlis durus / m  vs  guvenli durus orani)
roc = {}
walk_m = neg_walk_m(test)
for m in ("B_opt", "D_opt", "CUSUM_B", "CUSUM_D", "LR_raw", "LR_twin") + (("CUSUM_R",) if args.rear else ()) + (("CUSUM_A",) if args.adapt_fr > 0 else ()):
    vals = sorted(set(sc for s in test for af, sc in SC[m][id(s)] if sc < INF))
    if len(vals) > 400:
        vals = list(np.quantile(vals, np.linspace(0, 1, 400)))
    pts = []
    for thr in vals:
        ev = evaluate(test, dict(THR, **{m: thr}))[m]
        e = [r for r in ev if r["event"]]
        n = [r for r in ev if not r["event"]]
        fs = sum(r["oc"] == "yanlis_durus" for r in n) + sum(r["oc"] == "erken_durus" for r in e)
        pts.append((fs / (walk_m + 1e-9), sum(r["oc"] == "guvenli_durus" for r in e) / max(len(e), 1), float(thr)))
    roc[m] = pts

# canli demo icin ikiz ve CUSUM parametreleri (yalniz egitimden)
json.dump({"bias": BIAS, "cusum_D": CUSUM_PAR["D"], "cusum_B": CUSUM_PAR["B"], "thr": THR, "thr_mode": args.thr_mode,
           "b_fw_mm": B_FW_MM, "note": "expect = twin_fk + d_off(kalibre, k>=5 medyani) + bias[faz:k]"},
          open(os.path.join(args.out, "demo_params.json"), "w", encoding="utf-8"), indent=1, default=float)
# ornek kosularin akislari (sekil icin)
ex = {}
for s in test:
    if not s.event:
        continue
    ex[s.run["tag"]] = {
        "h": s.h, "t_cross": s.t_cross, "t_down": s.t_down, "taban": s.taban, "delay": s.delay,
        "meas": [(mf, s.meas[mf]) for af, mf in s.arrivals if s.phase[mf] in ARMED],
        "expect": [(mf, expect(s, mf)) for af, mf in s.arrivals if s.phase[mf] in ARMED],
        "B": SC["B_fw"][id(s)], "D": SC["D_6s"][id(s)], "CUSUM_D": SC["CUSUM_D"][id(s)], "CUSUM_B": SC["CUSUM_B"][id(s)]}
json.dump(ex, open(os.path.join(args.out, "examples_test.json"), "w"), default=float)
# ------------------------------------------------------------------ in ya da dur: ikiz artigindan yukseklik kestirimi
def h_est(s, kind, fd, n=25):
    """Basamak yuksekligi (mm) = artik medyani x sin(45). Ornekler: CUSUM'un degisim noktasi kestiriminden (alarmdan
    once S'nin en son 0 oldugu kare) alarma kadar varan gecerli orneklerin son n tanesi."""
    sc = SC[{"B": "CUSUM_B", "D": "CUSUM_D", "R": "CUSUM_R", "A": "CUSUM_A"}[kind]][id(s)]
    cp = max([af for af, v in sc if af <= fd and v <= 0.0] or [-1])
    v = [sample_resid(s, kind, mf) for af, mf in s.arrivals
         if cp < af <= fd and s.phase[mf] in ARMED and s.phase[af] in ARMED]
    v = [x for x in v if x is not None][-n:]
    return None if not v else 0.7071 * float(np.median(v))


INIS_METHODS = [("B_fw", None), ("B_fw_k2", None), ("D_6s", None), ("CUSUM_D", None), ("CUSUM_B_h", "B"), ("CUSUM_B_h_bekle", "B"),
                ("CUSUM_D_h", "D"), ("CUSUM_D_h_bekle", "D")]
if args.rear:
    INIS_METHODS += [("CUSUM_R_h", "R"), ("CUSUM_R_h_bekle", "R")]
if args.adapt_fr > 0:
    INIS_METHODS += [("CUSUM_A_h", "A"), ("CUSUM_A_h_bekle", "A")]
WAIT_FR = 140                                      # bir yuruyus dongusu (gait_forward.csv meta N=140, 2,8 s)


def h_est_wait(s, kind, fd, w=WAIT_FR):
    """Adil ikizsiz kestirim: alarmdan sonra bir yuruyus dongusu boyunca varan gecerli orneklerin artik medyani x sin 45."""
    v = [sample_resid(s, kind, mf) for af, mf in s.arrivals
         if fd < af <= fd + w and s.phase[mf] in ARMED and s.phase[af] in ARMED]
    v = [x for x in v if x is not None]
    return None if not v else 0.7071 * float(np.median(v))


def inis_action(s, m, kind):
    base = {"CUSUM_B_h": "CUSUM_B", "CUSUM_B_h_bekle": "CUSUM_B", "CUSUM_D_h": "CUSUM_D", "CUSUM_D_h_bekle": "CUSUM_D",
            "CUSUM_R_h": "CUSUM_R", "CUSUM_R_h_bekle": "CUSUM_R", "CUSUM_A_h": "CUSUM_A", "CUSUM_A_h_bekle": "CUSUM_A"}.get(m, m)
    fd = decide(SC[base][id(s)], THR[base])
    if m in ("CUSUM_B_h_bekle", "CUSUM_D_h_bekle", "CUSUM_R_h_bekle", "CUSUM_A_h_bekle") and fd is not None:
        he = h_est_wait(s, kind, fd)
        fd = min(fd + WAIT_FR, len(s.phase) - 1)    # karar bir dongu sonra
        if he is not None and he < args.h_safe:
            return None, he, True
        return fd, he, False
    he = h_est(s, kind, fd) if (kind and fd is not None) else None
    if kind and fd is not None and he is not None and he < args.h_safe:
        return None, he, True                 # inilebilir: durma
    return fd, he, False


def inis_outcome(s, fd, descend):
    if not s.event:
        return "dogru_devam" if fd is None else "bosuna_durus"
    if fd is None:
        return "dustu" if s.fell else "indi"
    if s.t_cross is None or fd < s.t_cross:
        return "erken_durus"
    fs = brake(s, fd)
    if s.t_down is not None and fs >= s.t_down - args.margin_fr:
        return "dustu" if s.fell else "indi"           # durmak istedi ama ayak indi
    return "durdu"


def h_class(s):
    if not s.event:
        return "duz"
    if s.fell:
        return "tehlikeli"
    if args.h_ok is not None and s.h <= args.h_ok:
        return "inilebilir"
    return "ara"


INIS = {}
HERR = {"B": [], "D": [], "B_bekle": [], "D_bekle": []}
HERR_ROWS = []
HERR_SPLIT = {}
for m, kind in INIS_METHODS:
    rows = []
    for s_ in test:
        fd, he, dsc = inis_action(s_, m, kind)
        oc = inis_outcome(s_, fd, dsc)
        rows.append({"tag": s_.run["tag"], "cls": h_class(s_), "h": s_.h, "oc": oc, "h_est": he, "fd": fd})
    INIS[m] = rows
for s_ in test + train:
    if not s_.event:
        continue
    for kind, base, key in (("B", "CUSUM_B", "B"), ("D", "CUSUM_D", "D"), ("B", "CUSUM_B", "B_bekle"), ("D", "CUSUM_D", "D_bekle")):
        fd = decide(SC[base][id(s_)], THR[base])
        if fd is not None and s_.t_cross is not None and fd >= s_.t_cross:
            he = h_est_wait(s_, kind, fd) if key.endswith("_bekle") else h_est(s_, kind, fd)
            if he is not None:
                HERR[key].append((s_.h, he))
                HERR_SPLIT.setdefault((key, s_.run["split"]), []).append((s_.h, he))
                HERR_ROWS.append({"key": key, "split": s_.run["split"], "tag": s_.run["tag"], "h": s_.h, "h_est": he,
                                  "fd": fd, "t_cross": s_.t_cross, "fell": s_.fell})
INIS_SUM = {}
for m, rows in INIS.items():
    d = {}
    for c in ("tehlikeli", "ara", "inilebilir", "duz"):
        cr = [r for r in rows if r["cls"] == c]
        d[c] = {"n": len(cr), **{k: sum(r["oc"] == k for r in cr) for k in
                                 ("durdu", "indi", "dustu", "erken_durus", "bosuna_durus", "dogru_devam")}}
    INIS_SUM[m] = d
HERR_SUM = {k: {"n": len(v), "mean_err_mm": float(np.mean([b - a for a, b in v])) if v else None,
                "sd_err_mm": float(np.std([b - a for a, b in v])) if v else None,
                "mae_mm": float(np.mean([abs(b - a) for a, b in v])) if v else None} for k, v in HERR.items()}
lines = ["", "## In ya da dur (h_safe %.1f mm, h_ok %s mm, durma: %s)" % (args.h_safe, args.h_ok, args.stop_mode), "",
         "| Yontem | Tehlikeli: durdu / n (dustu, erken) | Inilebilir: indi / n (durdu, erken) | Ara: durdu / indi / n | Duz: bosuna durus / n |",
         "|---|---|---|---|---|"]
for m, d in INIS_SUM.items():
    t, i, a, z = d["tehlikeli"], d["inilebilir"], d["ara"], d["duz"]
    lines.append("| %s | %d/%d (%d, %d) | %d/%d (%d, %d) | %d / %d / %d | %d/%d |" % (
        m, t["durdu"], t["n"], t["dustu"], t["erken_durus"], i["indi"], i["n"], i["durdu"], i["erken_durus"],
        a["durdu"], a["indi"], a["n"], z["bosuna_durus"], z["n"]))
HSPLIT_SUM = {}
for (k, sp), v in HERR_SPLIT.items():
    e = [b - a for a, b in v]
    HSPLIT_SUM["%s_%s" % (k, sp)] = {"n": len(v), "mean_err_mm": float(np.mean(e)), "sd_err_mm": float(np.std(e)),
                                     "mae_mm": float(np.mean(np.abs(e))), "max_abs_mm": float(np.max(np.abs(e)))}
NAMES = {"D": "ikiz (alarm aninda)", "B": "ikizsiz (alarm aninda)", "B_bekle": "ikizsiz (bir dongu bekleyip)",
         "D_bekle": "ikiz (bir dongu bekleyip)"}
lines += ["", "Yukseklik kestirimi (twin=%s):" % args.twin]
for k in ("D", "B", "B_bekle", "D_bekle"):
    for sp in ("train", args.test_split):
        v = HSPLIT_SUM.get("%s_%s" % (k, sp))
        if v:
            lines.append("- %s, %s: n %d, ortalama hata %.1f mm, std %.1f mm, MAE %.1f mm, en buyuk %.1f mm" % (
                NAMES[k], "egitim" if sp == "train" else "test", v["n"], v["mean_err_mm"], v["sd_err_mm"], v["mae_mm"], v["max_abs_mm"]))
open(os.path.join(args.out, "table_inis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
json.dump({"h_err": HERR, "h_err_rows": HERR_ROWS, "h_err_sum": HERR_SUM, "h_err_split": HSPLIT_SUM, "twin": args.twin, "inis": INIS, "inis_sum": INIS_SUM},
          open(os.path.join(args.out, "inis.json"), "w"), indent=1, default=float)

res = {"thresholds": THR, "twin": args.twin, "stop_mode": args.stop_mode, "h_safe": args.h_safe, "h_ok": args.h_ok, "fren_k": FREN_K, "thr_mode": args.thr_mode, "thr_zfa": THR_ZFA, "thr_cost": THR_COST, "cost_weights": COST, "bias_n": len(BIAS), "bias_minmax": [min(BIAS.values()), max(BIAS.values())] if BIAS else None,
       "cusum": CUSUM_PAR, "replay_mismatch": mism, "margin_fr": args.margin_fr,
       "n_train": len(train), "n_test": len(test), "test": S_test, "train": S_train, "paired_test": P_test, "strata_test": STRATA_TEST,
       "h_bins": H_BINS}
json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1, default=float)
json.dump(roc, open(os.path.join(args.out, "roc.json"), "w"))
with open(os.path.join(args.out, "decisions_test.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "tag", "event", "h_mm", "decision_frame", "outcome", "edge_mm", "latency_s"])
    for m, rows in ev_test.items():
        for r in rows:
            w.writerow([m, r["tag"], r["event"], r["h"], r["fd"], r["oc"], r["edge"], r["lat"]])
with open(os.path.join(args.out, "decisions_train.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "tag", "event", "h_mm", "decision_frame", "outcome", "edge_mm", "latency_s"])
    for m, rows in ev_train.items():
        for r in rows:
            w.writerow([m, r["tag"], r["event"], r["h"], r["fd"], r["oc"], r["edge"], r["lat"]])

# tablo
lines = ["| Yontem | Esik | Guvenli durus | %95 GA | Kacirma (dusme) | Erken durus | Olaysiz yanlis durus | Kenar payi ort/min (mm) | Gecikme ort (s) |",
         "|---|---|---|---|---|---|---|---|---|"]
for m in METHODS:
    x = S_test[m]
    lo, hi = x["safe_ci95"]
    lines.append("| %s | %.3g | %d/%d (%.0f%%) | %.0f-%.0f%% | %d (%d) | %d | %d/%d | %s | %s |" % (
        m, THR[m], x["safe_stop"], x["event_runs"], 100 * x["safe_rate"], 100 * (lo or 0), 100 * (hi or 0),
        x["missed"], x["falls"], x["early_false_stop"], x["noevent_false_stop"], x["noevent_runs"],
        "-" if x["edge_margin_mm_mean"] is None else "%.0f / %.0f" % (x["edge_margin_mm_mean"], x["edge_margin_mm_min"]),
        "-" if x["latency_s_mean"] is None else "%.2f" % x["latency_s_mean"]))
lines += ["", "| Yontem | " + " | ".join("%d-%d mm" % b for b in H_BINS) + " |", "|---|" + "---|" * len(H_BINS)]
for m in METHODS:
    c = S_test[m]["by_height"]
    lines.append("| %s | " % m + " | ".join("%d/%d" % (c["%d-%d" % b]["safe"], c["%d-%d" % b]["n"]) for b in H_BINS) + " |")
lines += ["", "| Karsilastirma | yalniz yontem | yalniz referans | McNemar p |", "|---|---|---|---|"]
for k, v in P_test.items():
    lines.append("| %s | %d | %d | %.3g |" % (k, v["only_method"], v["only_ref"], v["mcnemar_p"]))
open(os.path.join(args.out, "table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

if not args.no_figs:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"B_fw_k2": "#bbbbbb", "D_6s_k2": "#ffbb78", "B_fw": "#888888", "B_opt": "#1f77b4", "D_6s": "#ff7f0e", "D_opt": "#d62728", "CUSUM_B": "#17becf",
           "CUSUM_D": "#9467bd", "LR_raw": "#8c564b", "LR_twin": "#2ca02c", "CUSUM_R": "#e377c2", "CUSUM_A": "#bcbd22"}
    # 1) yukseklige gore guvenli durus
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(H_BINS))
    wd = 0.8 / len(METHODS)
    for i, m in enumerate(METHODS):
        c = S_test[m]["by_height"]
        ys = [c["%d-%d" % b]["safe"] / max(c["%d-%d" % b]["n"], 1) for b in H_BINS]
        ax.bar(xs + (i - len(METHODS) / 2 + 0.5) * wd, ys, wd, label=m, color=COL[m])
    ax.set_xticks(xs)
    ax.set_xticklabels(["%d-%d" % b if b[1] < 1000 else ">%d" % b[0] for b in H_BINS])
    ax.set_xlabel("Basamak yüksekliği (mm)")
    ax.set_ylabel("Güvenli duruş oranı (test)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_yukseklige_gore.png"), dpi=150)
    plt.close(fig)
    # 2) ROC
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, pts in roc.items():
        pts = sorted(pts, key=lambda p: -p[2])        # esik buyukten kucuge
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=COL[m], label=m, lw=1.4)
        ax.plot([S_test[m]["false_stop_total_per_m"]], [S_test[m]["safe_rate"]], "o", color=COL[m], ms=5)
    ax.plot([S_test["B_fw"]["false_stop_total_per_m"]], [S_test["B_fw"]["safe_rate"]], "s", color=COL["B_fw"], label="B_fw (firmware)")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("Yanlış duruş / metre tehlikesiz yürüyüş (test)")
    ax.set_ylabel("Güvenli duruş oranı (test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_roc.png"), dpi=150)
    plt.close(fig)
print("RESULT: OK", args.out)
