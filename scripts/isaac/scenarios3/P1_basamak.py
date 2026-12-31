#!/usr/bin/env python3
"""P1_basamak - Odak problem (ucuncu tur): yururken ALCAK BASAMAK / KENAR tespiti icin veri uretici.

Isaac Sim 5.1.0, 8-DOF dort bacakli (Orion). Sahne ve robot S3b_basamak ile ayni; fark:
  * Kosular bir PLAN dosyasindan gelir (JSON listesi). Her kayit: tag, seed, event, h_mm, start_mm,
    freeze_fi (null = ACIK DONGU: robot hic durmaz), sensor parametreleri (sigma_mm, bad_prob, delay_s,
    pitch_err_deg = ToF montaj acisi hatasi; ikiz bunu BILMEZ).
  * Acik dongu kosulari tum dedektorlerin CEVRIMDISI degerlendirilmesi icin tam akisi yazar (komut edilen 8 eklem,
    ham ToF ornegi, gercek durum). Gurultu kare indeksli oldugu icin karar anina kadarki akis kapali donguyle aynidir.
  * freeze_fi verilirse robot o karede durdurulur (kapali dongu dogrulamasi: dedektorun karar karesi).
  * Sonuclar eklenerek yazilir; ayni tag yeniden kosulmaz (kaldigi yerden devam).
  * ToF konumu 2026-12-04 duzeltmesiyle: (0.108, 0, -0.016) m (ultrasonigin altindaki yuva).

Calistirma (depo kokunden; OMNI_KIT_ACCEPT_EULA=YES, PYTHONIOENCODING=utf-8):
    python -u scripts/isaac/scenarios3/P1_basamak.py --plan plans/plan_x.json --headless
    python -I scripts/isaac/scenarios3/P1_basamak.py --selftest   (Isaac acilmaz)
Cikti: out/sim/<plan adi>_runs.csv, P1_basamak_ts_<tag>.csv, P1_basamak_beam.json ve "RESULT:" satiri.
AYNI ANDA TEK ISAAC SIM SURECI (ogrencinin kurali).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

DEFAULT_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCEN = "P1_basamak"

# ---- SENSOR MODELI (ikinci turun ortak sabitleri) ------------------------------------------------------
TOF_SIGMA_MM = 5.0            # ToF Gauss gurultusu
NOISE_D_MM = (290.0, 340.0, 440.0, 540.0, 640.0)      # Komarizadehasl vd. 2022, Tablo 3: VL53L0X, isik yok
NOISE_SD_MM = (7.3, 8.8, 13.2, 18.1, 24.4)


def noise_gain(d_mm):
    """290 mm'ye gore gurultu carpani (dogrusal ara deger; 290 altinda 1, 640 ustunde sabit)."""
    if d_mm <= NOISE_D_MM[0]:
        return 1.0
    for i in range(1, len(NOISE_D_MM)):
        if d_mm <= NOISE_D_MM[i]:
            f = (d_mm - NOISE_D_MM[i - 1]) / (NOISE_D_MM[i] - NOISE_D_MM[i - 1])
            return (NOISE_SD_MM[i - 1] + f * (NOISE_SD_MM[i] - NOISE_SD_MM[i - 1])) / NOISE_SD_MM[0]
    return NOISE_SD_MM[-1] / NOISE_SD_MM[0]

TOF_BAD_PROB = 0.02           # ornek basina aykiri/bos okuma olasiligi (%2)
TOF_BAD_NONE_FRAC = 0.5       # bozuk okumanin bos (None) olma payi; kalani aykiri deger
TOF_OUTLIER_MM = (30.0, 1200.0)   # aykiri deger: bu aralikta duzgun dagilimli
TOF_VALID_MM = (0.0, 2000.0)  # firmware _tof: 0..2000 mm disi gecersiz
TOF_DELAY_S = 0.040           # ToF gecikmesi: olcum durum deposuna 40 ms gec girer
US_SIGMA_MM = 10.0            # ultrasonik (ortak sabit; S3b kurallari ultrasonik kullanmaz)
US_BAD_PROB = 0.02
US_DELAY_S = 0.060
IMU_SIGMA_DEG = 0.3           # IMU acisi (ortak sabit; S3b kurallari IMU kullanmaz)
IMU_DELAY_S = 0.020

# ---- ToF modeli (add_sensors.py ile ayni) --------------------------------------------------------------
TOF_PITCH_DEG = 45.0
TOF_RANGE_M = 2.0
SELF_SKIP_STEP_M = 0.004

# ---- sahne ---------------------------------------------------------------------------------------------
UPPER_LEN_M = 3.6             # ust duzey: x -3.2 .. 0, ust yuzu z = 0 ; basamak kenari x = 0
UPPER_THICK_M = 0.30
LOWER_LEN_M = 1.2             # alt duzey kutulari: x 0 .. 1.2, ust yuzu z = -h
LOWER_THICK_M = 0.25
LANE_W_M = 0.5                # her olay seed'i icin ayri y seridi
CATCH_Z_M = -0.60             # en altta guvenlik zemini
EDGE_X_M = 0.0
NOEVENT_SPAWN_X_M = -2.6      # olaysiz: basamak isinin ~2.2 m otesinde
STEP_CLASSES_MM = ((15.0, 30.0), (30.0, 45.0), (45.0, 60.0), (60.0, 90.0))
START_MM = (50.0, 120.0)      # yuruyus baslarken isinin kenara kalan mesafesi (seed'den)

# ---- yontem B (firmware otonom.py degerleri; olcek degisikligi YOK) ------------------------------------
B_KENAR_ESIK_MM = 60.0        # P["KENAR_ESIK_MM"]
TOF_N = 3                     # P["TOF_N"]: bir _tof() cagrisinda okunan ornek sayisi (B ve D ORTAK)
B_KALIBRE_N = 3               # kenar_kalibre(n=3)
B_KALIBRE_YAYILIM_MM = 30.0

# ---- yontem D (ikiz): hepsi olayli kosulardan ONCE sabit ------------------------------------------------
D_K_SIGMA = 6.0               # esik = medyan(artik) + K * 1.4826 * MAD(artik); olaysiz referanstan

# ---- kosu duzeni ----------------------------------------------------------------------------------------
EVENT_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
NOEVENT_SEEDS = (101, 102, 103, 104, 105)
REF_BIAS_SEEDS = (201, 202, 203)      # ikizin faz duzeltmesi bu olaysiz kosulardan ogrenilir
REF_THR_SEEDS = (204, 205, 206)       # D esigi bu (duzeltmede KULLANILMAYAN) olaysiz kosulardan
GAIT_CYCLES = 24              # ~50 s dongu: kacirilan basamakta on ayak inene kadar yurunebilsin
KALIBRE_HOLD_FRAMES = 30      # 'duz' sonrasi ayakta 0.6 s: B taban kalibrasyonu
HOLD_AFTER_STOP_S = 2.0       # karardan sonra dondurulmus halde izleme
NOEVENT_WALK_S = 30.0         # olaysiz kosuda yuruyus suresi
POST_DESCENT_S = 8.0          # karar yoksa: ilk on ayak indikten sonra izleme suresi
FALL_TILT_DEG = 45.0
FALL_ZREL_M = 0.06            # govde, altindaki duzeye gore bundan alcaksa 'coktu'
FRAME_S = 0.02
BASE_HEIGHT = 0.178

LEGS = ("fl", "fr", "rl", "rr")
JOINTS = ["%s_%s_joint" % (leg, j) for leg in LEGS for j in ("shoulder", "knee")]
ROBOT_PRIM = "/World/quadruped"
UPPER_PRIM = "/World/upper"
STEPS_ROOT = "/World/steps"
T = "[%s]" % SCEN

# ---- ikizin geometri modeli (URDF'ten; simulasyon durumundan DEGIL) -----------------------------------
HIP_XY = {"fl": (0.08645, 0.0738), "fr": (0.08645, -0.0739), "rl": (-0.08555, 0.0738), "rr": (-0.08555, -0.0739)}
KNEE_X = -0.09995
FOOT_XZ = (0.1015, -0.03883)
FOOT_R = 0.015
TOF_POS = (0.108, 0.0, -0.016)   # 2026-12-04 duzeltmesi (URDF tof_front_link)
COM_XY = (-0.0336, 0.0)       # firmware denge.REF_COM (-32, 0) mm + AYAR COM_X (-1.6 mm)


def foot_in_body(leg, sh_deg, kn_deg):
    a, b = math.radians(sh_deg), math.radians(kn_deg)
    fx, fz = FOOT_XZ
    x1 = fx * math.cos(b) + fz * math.sin(b) + KNEE_X
    z1 = -fx * math.sin(b) + fz * math.cos(b)
    x2 = x1 * math.cos(a) - z1 * math.sin(a)
    z2 = x1 * math.sin(a) + z1 * math.cos(a)
    hx, hy = HIP_XY[leg]
    return (hx + x2, hy, z2)


def _plane3(p, q, r):
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = p, q, r
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    a = ((z2 - z1) * (y3 - y1) - (z3 - z1) * (y2 - y1)) / det
    b = ((x2 - x1) * (z3 - z1) - (x3 - x1) * (z2 - z1)) / det
    return a, b, z1 - a * x1 - b * y1


def _bary_min(p, q, r, pt):
    det = (q[1] - r[1]) * (p[0] - r[0]) + (r[0] - q[0]) * (p[1] - r[1])
    l1 = ((q[1] - r[1]) * (pt[0] - r[0]) + (r[0] - q[0]) * (pt[1] - r[1])) / det
    l2 = ((r[1] - p[1]) * (pt[0] - r[0]) + (p[0] - r[0]) * (pt[1] - r[1])) / det
    return min(l1, l2, 1.0 - l1 - l2)


def twin_geometry(deg8):
    """Komut edilen 8 eklem acisi -> (duz zeminde beklenen ToF [m], govde yuksekligi [m], pitch, roll [deg])."""
    pts = [foot_in_body(leg, deg8[2 * i], deg8[2 * i + 1]) for i, leg in enumerate(LEGS)]
    best = None
    for j in range(4):
        tri = [pts[i] for i in range(4) if i != j]
        a, b, c = _plane3(*tri)
        clear = pts[j][2] - (a * pts[j][0] + b * pts[j][1] + c)
        score = (1 if clear >= -0.0005 else 0, _bary_min(tri[0], tri[1], tri[2], COM_XY))
        if best is None or score > best[0]:
            best = (score, (a, b, c))
    a, b, c = best[1]
    nn = math.sqrt(a * a + b * b + 1.0)
    n = (-a / nn, -b / nn, 1.0 / nn)
    off = n[2] * c - FOOT_R
    ang = math.radians(TOF_PITCH_DEG)
    d = (math.cos(ang), 0.0, -math.sin(ang))
    nd = n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
    nps = n[0] * TOF_POS[0] + n[1] * TOF_POS[1] + n[2] * TOF_POS[2]
    dist = (off - nps) / nd
    return dist, -off, math.degrees(math.atan(a)), -math.degrees(math.atan(b))


TOF_REAR_POS = (-0.130, 0.0, -0.016)   # URDF tof_rear_link (yaw 180 deg): isin geriye ve 45 deg asagi


def twin_geometry_rear(deg8):
    """Arka ToF icin twin_geometry'nin aynisi: komut -> duz zeminde beklenen arka okuma [m] (zemin catisi)."""
    pts = [foot_in_body(leg, deg8[2 * i], deg8[2 * i + 1]) for i, leg in enumerate(LEGS)]
    best = None
    for j in range(4):
        tri = [pts[i] for i in range(4) if i != j]
        a, b, c = _plane3(*tri)
        clear = pts[j][2] - (a * pts[j][0] + b * pts[j][1] + c)
        score = (1 if clear >= -0.0005 else 0, _bary_min(tri[0], tri[1], tri[2], COM_XY))
        if best is None or score > best[0]:
            best = (score, (a, b, c))
    a, b, c = best[1]
    nn = math.sqrt(a * a + b * b + 1.0)
    n = (-a / nn, -b / nn, 1.0 / nn)
    off = n[2] * c - FOOT_R
    ang = math.radians(TOF_PITCH_DEG)
    d = (-math.cos(ang), 0.0, -math.sin(ang))
    nd = n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
    nps = n[0] * TOF_REAR_POS[0] + n[1] * TOF_REAR_POS[1] + n[2] * TOF_REAR_POS[2]
    return (off - nps) / nd


def event_params(seed):
    """Olay parametreleri yalniz seed'den: (basamak yuksekligi mm, sinif indeksi, baslangic isin-kenar mm).
    Sinif = (seed - 1) % 4 (dort sinif da dolsun diye katmanli); sinif icinde duzgun dagilim."""
    import numpy as _np
    rs = _np.random.RandomState(7000 + seed)
    ci = (seed - 1) % len(STEP_CLASSES_MM)
    lo, hi = STEP_CLASSES_MM[ci]
    h = float(rs.uniform(lo, hi))
    start = float(rs.uniform(*START_MM))
    return h, ci, start


class StateStore:
    """Durum deposu. 'current' = guncel durum; 'history' = zaman damgali, yalniz eklenen gecmis; 'cmd_log' =
    komut gecmisi (olcum zamanindaki komutu bulmak icin). Olcumler depoya GECIKMELI girer; her ornek olcum
    zamani (t_meas) ve varis zamani (t_arr) ile saklanir. Karar kurallari yalniz 'current' okur; simulasyonun
    gercek durumu buraya HIC yazilmaz."""

    def __init__(self, block_n):
        self.block_n = block_n
        self.current = {"t_now": 0.0, "tof_mm": None, "tof_t_meas": None, "tof_age_s": None,
                        "block": None, "block_id": 0, "block_new": False, "cmd": None, "taban_mm": None}
        self._acc = []
        self.cmd_log = {}
        self.history = []

    def put_cmd(self, t, phase, key, deg8):
        c = {"t": t, "phase": phase, "key": key, "deg": list(deg8)}
        self.current["cmd"] = c
        self.current["t_now"] = t
        self.current["block_new"] = False
        self.cmd_log[int(round(t / FRAME_S))] = c
        self.history.append((t, "cmd", phase, key))

    def put_tof(self, t_now, t_meas, value_mm, sid):
        """Gecikmis olcumun varisi. Ornek, olcum ZAMANINDAKI komutla eslenir (bilinen nominal gecikme)."""
        c = self.current
        smp = {"t_meas": t_meas, "t_arr": t_now, "mm": value_mm, "sid": sid,
               "cmd": self.cmd_log.get(int(round(t_meas / FRAME_S)))}
        if value_mm is not None:
            c["tof_mm"], c["tof_t_meas"] = value_mm, t_meas
        self._acc.append(smp)
        if len(self._acc) >= self.block_n:          # firmware _tof(): TOF_N taze okuma = bir blok
            c["block"], self._acc = self._acc, []
            c["block_id"] += 1
            c["block_new"] = True
        self.history.append((t_now, "tof", value_mm, t_meas))

    def tick(self, t_now):
        c = self.current
        c["t_now"] = t_now
        c["tof_age_s"] = None if c["tof_t_meas"] is None else t_now - c["tof_t_meas"]


def fw_median(vals):
    """Firmware _tof: gecerli okumalarin v[len(v)//2]'si; hic gecerli yoksa None."""
    v = sorted(x for x in vals if x is not None)
    return v[len(v) // 2] if v else None


def rule_B(block_vals, taban_mm, up=False):
    """Firmware _sinif (kenar modu): d is None or d > TABAN + KENAR_ESIK_MM -> 'kenar';
    up=True (engel): d < TABAN - KENAR_ENGEL_MM -> 'engel' (otonom.py:227-228). Doner (dur?, d)."""
    d = fw_median(block_vals)
    if up:
        return (d is None or d < taban_mm - B_KENAR_ESIK_MM), d
    return (d is None or d > taban_mm + B_KENAR_ESIK_MM), d


def rule_D(block_vals, block_exp, thr_mm):
    """Ikiz: AYNI d (ayni blok, ayni medyan, ayni None kurali). Beklenti = ayni suzgecin, ayni gecerli
    orneklerin ikiz beklentilerine uygulanmasi. d - beklenti > esik -> dur. Doner (dur?, d, beklenti)."""
    d = fw_median(block_vals)
    e = fw_median([x for v, x in zip(block_vals, block_exp) if v is not None])
    return (d is None or d - e > thr_mm), d, e


ap = argparse.ArgumentParser(description="P1 basamak/kenar: plan tabanli veri uretici (acik dongu ve dondurma)")
ap.add_argument("--plan", default=None, help="JSON kosu plani")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--gui", action="store_true", help="pencere; kosu gercek zamanli oynar")
ap.add_argument("--selftest", action="store_true", help="ikiz geometrisi (Isaac acilmaz)")
ap.add_argument("--max-runs", type=int, default=0, help="bu surecte en fazla bu kadar kosu (0 = hepsi)")
ap.add_argument("--speed", type=float, default=1.0, help="--gui gosterim hizi (fizik ve sonuclar degismez)")
ap.add_argument("--live", default=None, help="canli panel icin durum akisi CSV (demo)")
ap.add_argument("--params", default=None, help="cevrimici karar icin ikiz/CUSUM parametreleri (eval/demo_params.json)")
ap.add_argument("--pause", action="store_true", help="--gui: her kosudan once Enter bekle")
ap.add_argument("--stop-mode", choices=("fren", "anlik"), default="fren",
                help="fren: firmware gibi sonraki FREN noktasindan sonraki SINIR pozunda (4 ayak yerde) dur; anlik: karar karesinde dondur")
ap.add_argument("--h-wait-fr", type=int, default=0,
                help="cusum_h: alarmdan sonra yukseklik kestirimi icin bu kadar kare yurumeye devam et (0: alarm aninda; yukari yon icin 140 = bir dongu)")
ap.add_argument("--h-safe", type=float, default=25.0, help="cusum_h: bu yukseklikten (mm) alcak basamakta durma, in")
ap.add_argument("--record", default=None, help="yedek video: her kosunun kareleri bu klasorde <tag>/ altina yazilir")
ap.add_argument("--no-resume", action="store_true", help="tamamlanmis kosulari da yeniden kos (demo)")
ap.add_argument("--pkg", default=DEFAULT_PKG)
ap.add_argument("--dt", type=float, default=1.0 / 400.0)
ap.add_argument("--kp", type=float, default=20.0)
ap.add_argument("--kv", type=float, default=0.5)
ap.add_argument("--effort", type=float, default=3.9)
ap.add_argument("--armature", type=float, default=0.005)
ap.add_argument("--mu-static", type=float, default=0.8)
ap.add_argument("--mu-dynamic", type=float, default=0.7)
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--clearance", type=float, default=0.01)
args = ap.parse_args()

if args.selftest:
    st = [38.1183, 86.3677] * 4
    d, h, p, r = twin_geometry(st)
    print("%s selftest STAND: beklenen ToF %.4f m, govde %.4f m, pitch %.3f roll %.3f" % (T, d, h, p, r))
    print("%s medyan ornekleri: %s %s %s" % (T, fw_median([300, None, 900]), fw_median([None, None, None]),
                                           fw_median([300, 310, 900])))
    sys.exit(0)

if not args.plan:
    print("%s ERROR: --plan gerekli" % T)
    print("  RESULT: FAIL - arguman")
    sys.exit(2)
with open(args.plan, "r", encoding="utf-8") as _f:
    PLAN = json.load(_f)
HEADLESS = not (args.gui or args.record)
USD_PATH = os.path.join(args.pkg, "usd", "quadruped.usd")
GAIT_PATH = os.path.join(args.pkg, "config", "gait_forward.csv")
OUT_DIR = os.path.join(args.pkg, "out", "sim")
BEAM_JSON = os.path.join(OUT_DIR, SCEN + "_beam.json")
RESULTS_CSV = os.path.join(OUT_DIR, os.path.splitext(os.path.basename(args.plan))[0] + "_runs.csv")
os.makedirs(OUT_DIR, exist_ok=True)
SPEED = max(0.25, float(args.speed))
DP = None
if args.params:
    with open(args.params, "r", encoding="utf-8") as _f:
        DP = json.load(_f)
EVENT_ENTRIES = [e for e in PLAN if e["event"]]
LANE_SEEDS = sorted(set(int(e["seed"]) for e in EVENT_ENTRIES))
LANE_H = {}
for e in EVENT_ENTRIES:
    if LANE_H.setdefault(int(e["seed"]), float(e["h_mm"])) != float(e["h_mm"]):
        raise SystemExit("ayni seed icin farkli h_mm: %s" % e["seed"])
LANE_Y = {s_: ((s_ % 1000) - 60) * LANE_W_M for s_ in LANE_SEEDS}   # serit yalniz seed'e bagli: dogrulama kosusu ayni yerde
# ZEMIN (2026-12-17): plan kaydinda rough_mm (engebe tepe yuksekligi) ya da ramp_deg + h_mm (asagi rampa) olabilir.
# Bu anahtarlar yoksa sahne ve kosu eskisiyle birebir aynidir. Olaysiz zemin kosulari da kendi seritlerinde (seed'den).
TERRAIN = {int(e["seed"]): e for e in PLAN if float(e.get("rough_mm", 0) or 0) > 0 or e.get("ramp_deg")}
for _e in PLAN:                     # bir seed = bir serit = tek zemin: ayni seed farkli zeminle ayni planda olamaz
    _t = TERRAIN.get(int(_e["seed"]))
    _key = lambda e_: (float(e_.get("rough_mm", 0) or 0), float(e_.get("ramp_deg") or 0), bool(e_.get("rough_from_spawn")))
    if (_t is None and (float(_e.get("rough_mm", 0) or 0) > 0 or _e.get("ramp_deg"))) or (_t is not None and _key(_t) != _key(_e)):
        raise SystemExit("zemin cakismasi: seed %s icin planda farkli zeminler var (%s); her zemin seviyesi ayri plan olmali" % (_e["seed"], _e["tag"]))
for _s, _e in TERRAIN.items():
    LANE_Y.setdefault(_s, ((_s % 1000) - 60) * LANE_W_M)
LANE_SPAN = 2.0 * max([abs(y_) for y_ in LANE_Y.values()] + [1.0]) + LANE_W_M


def load_gait(path):
    meta, phases, data = {}, {}, []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f.read().splitlines():
            if ln.startswith("#"):
                if ln.startswith("# meta:"):
                    for tok in ln[7:].split():
                        k, v = tok.split("=")
                        meta[k] = float(v)
            elif ln.strip():
                data.append(ln)
    for row in csv.DictReader(data):
        phases.setdefault(row["phase"], []).append((int(row["k"]), [float(row[j]) for j in JOINTS]))
    return meta, phases


def build_sequence(meta, phases, n):
    N, kg = int(meta["N"]), int(meta["kg"])
    D = {k: a for k, a in phases["dongu"]}
    seq = [("duz", i, a) for i, (_, a) in enumerate(phases["duz"])]
    seq += [("kalibre", i, phases["duz"][-1][1]) for i in range(KALIBRE_HOLD_FRAMES)]
    for ph in ("hazirlik", "kaydir", "basla"):
        seq += [(ph, i, a) for i, (_, a) in enumerate(phases[ph])]
    for i in range(n * N - 2 * kg):
        seq.append(("dongu", (kg + 1 + i) % N, D[(kg + 1 + i) % N]))
    return seq


META, PHASES = load_gait(GAIT_PATH)
SEQ = build_sequence(META, PHASES, GAIT_CYCLES)


def _dongu_flags(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        rows = [ln for ln in f.read().splitlines() if ln.strip() and not ln.startswith("#")]
    for r in csv.DictReader(rows):
        if r["phase"] == "dongu" and int(r["flag"] or 0):
            out[int(r["k"])] = int(r["flag"])
    return out


_FL = _dongu_flags(GAIT_PATH)
_SINIR = sorted(k for k, f in _FL.items() if f & 1)
_FREN = sorted(k for k, f in _FL.items() if f & (8 | 16))
_NN = int(META["N"])
FREN_K = {k: min(_SINIR, key=lambda q: (q - k) % _NN) for k in _FREN}   # fren noktasi -> ardindan gelen SINIR
STOP_MODE = args.stop_mode
H_SAFE = float(args.h_safe)


def brake_idx(fi):
    """DUR karesi fi -> robotun durdugu SEQ indeksi. fren: sonraki FREN noktasina kadar yuru, ardindan gelen SINIR
    pozunda (4 ayak yerde, duz) dur (firmware: 'ayak havadayken ASLA durmaz'). FREN rampasindaki yavaslama yok
    sayilir (ayni poza ~15 kare erken varilir)."""
    if STOP_MODE == "anlik":
        return fi
    for j in range(fi, len(SEQ)):
        if SEQ[j][0] == "dongu" and SEQ[j][1] in FREN_K:
            tk = FREN_K[SEQ[j][1]]
            for m in range(j, len(SEQ)):
                if SEQ[m][0] == "dongu" and SEQ[m][1] == tk:
                    return m
    return fi
STAND_DEG = PHASES["stand"][0][1]
ARMED_PHASES = ("basla", "dongu")
print("%s sequence %d frames = %.1f s ; blok %d ornek" % (T, len(SEQ), len(SEQ) * FRAME_S, TOF_N))

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": HEADLESS, "width": 1280, "height": 720,
                                "extra_args": ["--/app/vulkan=false"]})
status = "error"
try:
    import numpy as np
    import omni.physx
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    def to_np(v):
        for attr in ("detach", "cpu", "numpy"):
            if hasattr(v, attr):
                try:
                    v = getattr(v, attr)()
                except Exception:
                    pass
        return np.asarray(v, dtype=float)

    # ------------------------------------------------------------------ sahne
    world = World(physics_dt=args.dt, rendering_dt=FRAME_S, stage_units_in_meters=1.0)
    physics_dt = float(world.get_physics_dt())
    sub = int(round(FRAME_S / physics_dt))
    stage = omni.usd.get_context().get_stage()
    add_reference_to_stage(usd_path=USD_PATH, prim_path=ROBOT_PRIM)
    z0 = BASE_HEIGHT + args.clearance
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath(ROBOT_PRIM)).SetTranslate(Gf.Vec3d(NOEVENT_SPAWN_X_M, 0.0, z0))
    PhysicsSchemaTools.addGroundPlane(stage, "/World/groundPlane", "Z", max(25.0, LANE_SPAN + 12.0), Gf.Vec3f(0, 0, CATCH_Z_M), Gf.Vec3f(0.5))
    total_w = LANE_SPAN

    def add_box(path, cx, cy, top_z, lx, ly, lz):
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr(1.0)
        x = UsdGeom.XformCommonAPI(c.GetPrim())
        x.SetTranslate(Gf.Vec3d(cx, cy, top_z - lz / 2.0))
        x.SetScale(Gf.Vec3f(lx, ly, lz))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return c.GetPrim()

    boxes = [add_box(UPPER_PRIM, EDGE_X_M - UPPER_LEN_M / 2.0, 0.0, 0.0, UPPER_LEN_M, total_w + 1.0, UPPER_THICK_M)]
    UsdGeom.Xform.Define(stage, STEPS_ROOT)
    STEP_H = {}
    for s in LANE_SEEDS:
        h_mm = LANE_H[s]
        STEP_H[s] = h_mm
        _rd = float(TERRAIN.get(s, {}).get("ramp_deg") or 0.0)
        if _rd > 0.0:                       # asagi rampa: kenardan (x=0) basliyor, h derinlikte alt duzeye iniyor
            _th, _D, _tk = math.radians(_rd), h_mm / 1000.0, 0.05
            _L = _D / math.tan(_th)
            _rp = UsdGeom.Cube.Define(stage, "%s/seed%d_ramp" % (STEPS_ROOT, s))
            _rp.CreateSizeAttr(1.0)
            _x = UsdGeom.XformCommonAPI(_rp.GetPrim())
            _x.SetTranslate(Gf.Vec3d(_L / 2.0 - math.sin(_th) * _tk / 2.0, LANE_Y[s], -_D / 2.0 - math.cos(_th) * _tk / 2.0))
            _x.SetRotate(Gf.Vec3f(0.0, _rd, 0.0))
            _x.SetScale(Gf.Vec3f(_D / math.sin(_th) + 0.01, LANE_W_M, _tk))
            UsdPhysics.CollisionAPI.Apply(_rp.GetPrim())
            boxes.append(_rp.GetPrim())
            boxes.append(add_box("%s/seed%d" % (STEPS_ROOT, s), EDGE_X_M + _L + LOWER_LEN_M / 2.0, LANE_Y[s], -_D,
                                 LOWER_LEN_M, LANE_W_M, LOWER_THICK_M))
            continue
        boxes.append(add_box("%s/seed%d" % (STEPS_ROOT, s), EDGE_X_M + LOWER_LEN_M / 2.0, LANE_Y[s], -h_mm / 1000.0,
                             LOWER_LEN_M, LANE_W_M, LOWER_THICK_M))
    ROUGH_W_M, ROUGH_CELL_M, ROUGH_RES_M = 0.40, 0.04, 0.01
    _beam_off = None
    if os.path.isfile(BEAM_JSON):
        with open(BEAM_JSON, "r", encoding="utf-8") as _f:
            _beam_off = float(json.load(_f)["beam_offset_m"])
    for s, e in sorted(TERRAIN.items()):
        A = float(e.get("rough_mm", 0) or 0) / 1000.0
        if A <= 0.0:
            continue
        if int(e["event"]):                 # dogus: kenar - isin ofseti - baslangic; engebe on ayaklarin onunden kenara 60 mm kalaya
            _x0 = EDGE_X_M - _beam_off - float(e["start_mm"]) / 1000.0
            xa, xb = _x0 + 0.12, EDGE_X_M - 0.06
        else:
            _x0 = NOEVENT_SPAWN_X_M
            xa, xb = _x0 + 0.12, _x0 + 0.95
        if e.get("rough_from_spawn"):       # engebe dogus noktasini da kapsar: ayakta kalibrasyon da engebede;
            xa = _x0 - 0.40                 # olayli kosuda kenara kadar uzanir (kenar cizgisinde yukseklik 0)
            if int(e["event"]):
                xb = EDGE_X_M
        _rs = np.random.RandomState(900000 + s)
        ncx = int(math.ceil((xb - xa) / ROUGH_CELL_M)) + 1
        ncy = int(round(ROUGH_W_M / ROUGH_CELL_M)) + 1
        ctrl = _rs.uniform(0.0, A, size=(ncx, ncy))
        ctrl[0, :] = ctrl[-1, :] = 0.0      # kenarlarda duz zemine yumusak gecis
        ctrl[:, 0] = ctrl[:, -1] = 0.0
        nx = int(round((xb - xa) / ROUGH_RES_M)) + 1
        ny = int(round(ROUGH_W_M / ROUGH_RES_M)) + 1
        pts, idxs, cnts = [], [], []
        for i in range(nx):
            x = xa + (xb - xa) * i / (nx - 1)
            u = (x - xa) / ROUGH_CELL_M
            i0 = min(int(u), ncx - 2)
            fu = u - i0
            for j in range(ny):
                yy = -ROUGH_W_M / 2.0 + ROUGH_W_M * j / (ny - 1)
                v = (yy + ROUGH_W_M / 2.0) / ROUGH_CELL_M
                j0 = min(int(v), ncy - 2)
                fv = v - j0
                z = ((1 - fu) * (1 - fv) * ctrl[i0, j0] + fu * (1 - fv) * ctrl[i0 + 1, j0]
                     + (1 - fu) * fv * ctrl[i0, j0 + 1] + fu * fv * ctrl[i0 + 1, j0 + 1])
                pts.append(Gf.Vec3f(float(x), float(LANE_Y[s] + yy), float(z)))
        for i in range(nx - 1):
            for j in range(ny - 1):
                a_, b_, c_, d_ = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
                idxs += [a_, b_, c_, a_, c_, d_]
                cnts += [3, 3]
        mesh = UsdGeom.Mesh.Define(stage, "/World/rough/seed%d" % s)
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr(cnts)
        mesh.CreateFaceVertexIndicesAttr(idxs)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
        boxes.append(mesh.GetPrim())
    if TERRAIN:
        print("%s zemin: %d serit (engebe %s ; rampa %s)" % (T, len(TERRAIN),
              sorted(set(float(e.get("rough_mm", 0) or 0) for e in TERRAIN.values())),
              sorted(set(float(e.get("ramp_deg") or 0) for e in TERRAIN.values()))))
    if not HEADLESS:
        UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(800.0)
        for _bp in boxes:
            UsdGeom.Gprim(_bp).CreateDisplayColorAttr([Gf.Vec3f(0.72, 0.78, 0.86) if str(_bp.GetPath()) == UPPER_PRIM
                                                       else Gf.Vec3f(0.30, 0.36, 0.46)])

    art_root, bodies = None, {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PRIM)):
        if art_root is None and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_root = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = str(prim.GetPath())
    if art_root is None or "tof_front_link" not in bodies:
        raise RuntimeError("articulation root / tof_front_link bulunamadi")
    if not HEADLESS:                 # yalniz gorsel: ToF isini boyunca ince kirmizi cizgi (carpisma yok)
        _bc = UsdGeom.Cube.Define(stage, bodies["tof_front_link"] + "/demo_beam")
        _bc.CreateSizeAttr(1.0)
        _a = math.radians(TOF_PITCH_DEG)
        _bx = UsdGeom.XformCommonAPI(_bc.GetPrim())
        _bx.SetTranslate(Gf.Vec3d(0.5 * 0.45 * math.cos(_a), 0.0, -0.5 * 0.45 * math.sin(_a)))
        _bx.SetRotate(Gf.Vec3f(0.0, TOF_PITCH_DEG, 0.0))
        _bx.SetScale(Gf.Vec3f(0.45, 0.003, 0.003))
        _bc.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.1, 0.1)])

    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/contact")
    mat_api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mat_api.CreateStaticFrictionAttr(args.mu_static)
    mat_api.CreateDynamicFrictionAttr(args.mu_dynamic)
    mat_api.CreateRestitutionAttr(0.0)
    targets = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/groundPlane")) if p.HasAPI(UsdPhysics.CollisionAPI)]
    targets += boxes + [stage.GetPrimAtPath(ROBOT_PRIM)]
    targets += [stage.GetPrimAtPath(bodies["%s_foot" % leg]) for leg in LEGS]
    for p in targets:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(
            mat, UsdShade.Tokens.strongerThanDescendants if p.GetName().endswith("_foot")
            else UsdShade.Tokens.weakerThanDescendants, "physics")
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(art_root)).CreateSleepThresholdAttr().Set(0.0)

    art = Articulation(prim_paths_expr=art_root, name="quadruped",
                       positions=np.array([[NOEVENT_SPAWN_X_M, 0.0, z0]]), orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
    world.reset()
    art.initialize()
    n_dof = int(art.num_dof)
    idx = np.array([int(art.get_dof_index(j)) for j in JOINTS])
    ones = np.ones((1, n_dof))
    art.set_gains(kps=ones * args.kp, kds=ones * args.kv)
    art.set_max_efforts(ones * args.effort)
    art.set_armatures(ones * args.armature)
    art.set_solver_position_iteration_counts(np.array([8]))
    scene_query = omni.physx.get_physx_scene_query_interface()
    print("%s scene ok: %d serit ; basamaklar (mm) %s ; physics dt %.5f, %d substeps" % (
        T, len(LANE_SEEDS), ", ".join("%d:%.1f" % (s, STEP_H[s]) for s in LANE_SEEDS), physics_dt, sub))

    def targets_rad(deg8):
        q = np.zeros((1, n_dof))
        q[0, idx] = np.radians(np.asarray(deg8, dtype=float))
        return q

    def link_matrix(name):
        return UsdGeom.Xformable(stage.GetPrimAtPath(bodies[name])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    def cast(o, d, max_range):
        o = np.array([float(v) for v in o])
        d = np.array([float(v) for v in d])
        d = d / np.linalg.norm(d)
        travelled = 0.0
        for _ in range(400):
            remaining = max_range - travelled
            if remaining <= 0.0:
                break
            s = o + d * travelled
            hit = scene_query.raycast_closest((float(s[0]), float(s[1]), float(s[2])),
                                              (float(d[0]), float(d[1]), float(d[2])), float(remaining))
            if not hit["hit"]:
                break
            if str(hit["collision"]).startswith(ROBOT_PRIM):
                travelled += float(hit["distance"]) + SELF_SKIP_STEP_M
                continue
            return travelled + float(hit["distance"]), str(hit["collision"])
        return None, None

    def tof_truth():
        """Gurultusuz isin (yalniz 'fiziksel sensor' modeli ve metrik icin)."""
        m = link_matrix("tof_front_link")
        o = m.ExtractTranslation()
        a = math.radians(TOF_PITCH_DEG + RUN["pitch_err_deg"])
        d = m.TransformDir(Gf.Vec3d(math.cos(a), 0.0, -math.sin(a)))
        dist, prim = cast(o, d, TOF_RANGE_M)
        hx = None if dist is None else float(o[0]) + float(d[0]) / math.sqrt(sum(float(c) ** 2 for c in d)) * dist
        return dist, prim, hx

    def tof_rear_truth():
        """Arka ToF gurultusuz isini (link +x geriye bakar)."""
        m = link_matrix("tof_rear_link")
        o = m.ExtractTranslation()
        a = math.radians(TOF_PITCH_DEG + RUN.get("pitch_err_rear_deg", 0.0))
        d = m.TransformDir(Gf.Vec3d(math.cos(a), 0.0, -math.sin(a)))
        dist, prim = cast(o, d, TOF_RANGE_M)
        return dist

    def spawn(x0, y0, z_extra=0.0):
        q0 = targets_rad(STAND_DEG)
        art.set_world_poses(positions=np.array([[x0, y0, z0 + z_extra]]), orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
        art.set_joint_positions(q0)
        art.set_joint_position_targets(q0)
        try:
            art.set_velocities(np.zeros((1, 6)))
            art.set_joint_velocities(np.zeros((1, n_dof)))
        except Exception as e:
            print("  note: could not zero the velocities (%s)" % e)
        for _ in range(int(round(args.settle / physics_dt))):
            world.step(render=False)

    TS_COLS = ["t_s", "phase", "key", "frozen", "armed", "tof_meas_mm", "tof_arrived_mm", "arrived_t_meas_s",
               "block_new", "block_med_mm", "block_exp_twin_mm", "taban_mm", "resid_B_mm", "resid_D_mm",
               "decision_flag", "meas_age_ms", "inj_bad", "truth_tof_mm", "truth_on_lower", "truth_base_x_m",
               "truth_base_z_m", "truth_pitch_deg", "truth_roll_deg", "truth_fl_z_mm", "truth_fr_z_mm",
               "truth_front_feet_to_edge_mm", "twin_fk_mm"] + ["cmd_%s" % j_ for j_ in JOINTS] + [
               "rear_meas_mm", "rear_truth_mm", "rear_twin_fk_mm"]

    def rms(vals):
        return None if not vals else math.sqrt(sum(v * v for v in vals) / len(vals))

    RUN = {"pitch_err_deg": 0.0}

    def run_one(entry, ref):
        """entry: plan kaydi. freeze_fi None -> acik dongu (karar yok); sayi -> o karede dondur."""
        online = entry.get("online", "none")
        post_s = float(entry.get("post_descent_s", POST_DESCENT_S))
        method = "F" if entry.get("freeze_fi") is not None else ("B" if online == "fw" else "C" if online in ("cusum", "cusum_h") else None)
        tag, seed, event = entry["tag"], int(entry["seed"]), int(entry["event"])
        freeze_fi = entry.get("freeze_fi")
        TOF_SIGMA_MM = float(entry.get("sigma_mm", 5.0))
        TOF_BAD_PROB = float(entry.get("bad_prob", 0.02))
        NOISE_DIST = bool(entry.get("noise_dist"))   # gurultu uzaklikla buyur (Komarizadehasl 2022, Tablo 3, VL53L0X)
        DELAY_FR = int(round(float(entry.get("delay_s", 0.04)) / FRAME_S))
        RUN["pitch_err_deg"] = float(entry.get("pitch_err_deg", 0.0))
        cls_i = None
        if event:
            h_mm, start_mm = float(entry["h_mm"]), float(entry["start_mm"])
            x0, y0 = EDGE_X_M - ref["beam_offset_m"] - start_mm / 1000.0, LANE_Y[seed]
        else:
            h_mm, start_mm, x0, y0 = None, None, NOEVENT_SPAWN_X_M, (LANE_Y[seed] if seed in TERRAIN else 0.0)
        h_m = 0.0 if h_mm is None else h_mm / 1000.0
        UP = bool(event) and h_m < 0.0              # yukari basamak / alcak engel
        SG = -1.0 if UP else 1.0                    # artik isareti: engelde okuma kisalir
        NF = len(SEQ)
        rng = np.random.RandomState(seed)
        NFN = int(entry.get("nf_noise", NF))        # gurultu dizisi uzunlugu (2026-12-06 basamak kosulari: 2840)
        gauss, u_bad, u_kind, u_val = rng.randn(NFN), rng.rand(NFN), rng.rand(NFN), rng.rand(NFN)
        if NFN < NF:                                # eski uzunluk: onek ayni kalir, eksik kisim ayni akistan eklenir
            _m = NF - NFN
            gauss = np.concatenate([gauss, rng.randn(_m)])
            u_bad, u_kind, u_val = [np.concatenate([u_, rng.rand(_m)]) for u_ in (u_bad, u_kind, u_val)]
        rng_r = np.random.RandomState(500000 + seed)      # arka ToF: AYRI akis (on ToF gurultusunu kaydirmaz)
        gauss_r, u_bad_r, u_kind_r, u_val_r = rng_r.randn(NF), rng_r.rand(NF), rng_r.rand(NF), rng_r.rand(NF)
        RUN["pitch_err_rear_deg"] = float(entry.get("pitch_err_rear_deg",
                                                    max(-3.0, min(3.0, 1.5 * np.random.RandomState(700000 + seed).randn()))))
        fk_rear_cache = {}
        bias = ref.get("bias", {}) if ref else {}
        thr_d = ref.get("thr_d_mm") if ref else None
        fk_cache = {}

        def twin_fk(cmd):
            kk = (cmd["phase"], cmd["key"])
            if kk not in fk_cache:
                dist, hh, pt, rl = twin_geometry(cmd["deg"])
                fk_cache[kk] = 1000.0 * dist
            return fk_cache[kk]

        def twin_expect(cmd):
            """Ikizin beklentisi [mm]: komut -> ileri kinematik -> isin/duz zemin kesisimi + referans
            kosularin SENSOR akisindan ogrenilen (faz, k) duzeltmesi. Simulasyon durumu kullanilmaz."""
            return twin_fk(cmd) + bias.get("%s:%d" % (cmd["phase"], cmd["key"]), 0.0)

        spawn(x0, y0, (float(entry.get("rough_mm", 0) or 0) / 1000.0) if entry.get("rough_from_spawn") else 0.0)
        if not HEADLESS:
            try:
                from isaacsim.core.utils.viewports import set_camera_view
                tx = -0.20 if event else x0 + 0.25
                set_camera_view(eye=[tx + 0.70, y0 - 1.05, 0.42], target=[tx, y0, 0.0])
            except Exception as _e:
                print("  note: camera not set (%s)" % _e)
        # cevrimici ikiz + CUSUM (degerlendirmedekiyle ayni: beklenti = ileri kinematik + d_off + faz duzeltmesi)
        cz = {"S": 0.0, "doff_vals": [], "doff": None, "fire": False, "last": None, "rbuf": [], "off": False,
              "h_est": None, "descend": False, "alarm_fi": None, "wbuf": []}
        h_wait = int(entry.get("h_wait_fr", args.h_wait_fr))
        brake_at, stop_fi, feet_at_stop = None, None, None
        cpar = DP["cusum_D"] if DP else None
        cthr = float(DP["thr"]["CUSUM_D"]) if DP else None
        cbias = DP["bias"] if DP else {}
        rec = None
        if args.record:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from recorder import Recorder
            rec = Recorder(os.path.join(args.record, tag))
            rec.warmup(world, 30)
        live_f = None
        if args.live:
            live_f = open(args.live, "w", encoding="utf-8", newline="")
            live_f.write("# title=%s|online=%s|h=%s|thr=%s\n" % (entry.get("title", tag), online, h_mm, cthr))
            live_f.write("t,phase,meas,expect,resid,S,taban,blk,dec,on_lower,feet_edge,fell,h_est,descend,stopped\n")
            live_f.flush()
        store = StateStore(TOF_N)
        cur = store.current
        pending = []                      # (varis karesi, t_meas, deger, sid) : sensor gecikme kuyrugu
        side = {}                         # sid -> (inj, temiz deger) : YALNIZ metrik
        rows, kal_meds = [], []
        decision_t, decision_fi, age_at_dec, blk_age_at_dec, feet_at_dec, frozen_cmd = None, None, None, None, None, None
        dec_outlier, dec_bad_in_block = None, None
        t_cross, t_walk0, start_real = None, None, None
        t_foot_down, feet_down = None, set()
        fell, fell_t, min_zrel, max_tilt = False, None, 9.0, 0.0
        pitch_pre_max, pitch_post_max, roll_post_max = 0.0, 0.0, 0.0
        refdata = {"samples": [], "blocks": [], "beam_offset_m": None}
        blk_d, blk_e = None, None
        res_b_blocks, res_d_blocks = [], []
        t_wall = time.time()
        for fi in range(NF):
            frozen = frozen_cmd is not None
            ph, key, deg8 = frozen_cmd if frozen else SEQ[fi]
            art.set_joint_position_targets(targets_rad(deg8))
            for s in range(sub):
                world.step(render=(not HEADLESS) and rec is None and s == sub - 1)
            if rec is not None:
                rec.grab(world, (fi + 1) * FRAME_S, ph)
            if not HEADLESS and rec is None:
                if not simulation_app.is_running():
                    break
                lag = (fi + 1) * FRAME_S / SPEED - (time.time() - t_wall)
                if lag > 0:
                    time.sleep(lag)
            t = round((fi + 1) * FRAME_S, 4)
            # ---- "fiziksel robot": gercek durum (yalniz sensor modeli ve metrik icin)
            d_true, hit_prim, hit_x = tof_truth()
            on_lower = hit_prim is not None and hit_prim.startswith(STEPS_ROOT)
            p_b, q_b = art.get_world_poses()
            p_b, q_b = to_np(p_b)[0], to_np(q_b)[0]
            w, qx, qy, qz = [float(v) for v in q_b]
            roll = math.degrees(math.atan2(2 * (w * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * qy - qz * qx)))))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))
            fpos = {leg: link_matrix("%s_foot" % leg).ExtractTranslation() for leg in ("fl", "fr")}
            feet_edge_mm = 1000.0 * (EDGE_X_M - max(float(fpos[leg][0]) for leg in fpos))
            # ---- sensor modeli: gurultu + aykiri/bos (kare indeksli; B ve D ayni diziyi gorur)
            inj = 0
            clean = None if d_true is None else float(round(1000.0 * d_true + (noise_gain(1000.0 * d_true) if NOISE_DIST else 1.0) * TOF_SIGMA_MM * gauss[fi]))
            meas = clean
            if u_bad[fi] < TOF_BAD_PROB:
                inj = 1
                meas = None if u_kind[fi] < TOF_BAD_NONE_FRAC else float(round(
                    TOF_OUTLIER_MM[0] + u_val[fi] * (TOF_OUTLIER_MM[1] - TOF_OUTLIER_MM[0])))
            if meas is not None and not (TOF_VALID_MM[0] <= meas <= TOF_VALID_MM[1]):
                meas = None
            if clean is not None and not (TOF_VALID_MM[0] <= clean <= TOF_VALID_MM[1]):
                clean = None
            side[fi] = (inj, clean)
            # ---- arka ToF (yalniz kayit; kararlar kullanmaz): ayni sensor modeli, ayri rastgele akis
            dr = tof_rear_truth()
            rmeas = None if dr is None else float(round(1000.0 * dr + (noise_gain(1000.0 * dr) if NOISE_DIST else 1.0) * TOF_SIGMA_MM * gauss_r[fi]))
            if u_bad_r[fi] < TOF_BAD_PROB:
                rmeas = None if u_kind_r[fi] < TOF_BAD_NONE_FRAC else float(round(
                    TOF_OUTLIER_MM[0] + u_val_r[fi] * (TOF_OUTLIER_MM[1] - TOF_OUTLIER_MM[0])))
            if rmeas is not None and not (TOF_VALID_MM[0] <= rmeas <= TOF_VALID_MM[1]):
                rmeas = None
            _rk = (ph, key)
            if _rk not in fk_rear_cache:
                fk_rear_cache[_rk] = 1000.0 * twin_geometry_rear(deg8)
            pending.append((fi + DELAY_FR, t, meas, fi))
            # ---- durum deposu: komut hemen, olcum GECIKMELI girer
            store.put_cmd(t, ph, key, deg8)
            arrived, arrived_tm = None, None
            while pending and pending[0][0] <= fi:
                _, tm, val, sid = pending.pop(0)
                store.put_tof(t, tm, val, sid)
                _sc = store.cmd_log.get(int(round(tm / FRAME_S)))
                if _sc is not None:
                    if _sc["phase"] == "kalibre" and _sc["key"] >= 5 and ph == "kalibre" and val is not None:
                        cz["doff_vals"].append(val - twin_fk(_sc))
                    if cpar is not None:
                        if _sc["phase"] in ARMED_PHASES and ph in ARMED_PHASES and frozen_cmd is None:
                            if cz["doff"] is None:
                                _dv = sorted(cz["doff_vals"])
                                cz["doff"] = _dv[len(_dv) // 2] if _dv else 0.0
                            _ex = twin_fk(_sc) + cz["doff"] + cbias.get("%s:%d" % (_sc["phase"], _sc["key"]), 0.0)
                            _r = None if val is None else SG * (val - _ex)
                            cz["last"] = (val, _ex, _r)
                            cz["new"] = True
                            if not cz["off"]:              # inis karari verildiyse izleme surer, karar yok
                                _z = cpar["clip"] if _r is None else max(-cpar["clip"], min(cpar["clip"], _r - cpar["k"]))
                                cz["S"] = max(0.0, cz["S"] + _z)
                                if cz["S"] <= 0.0:
                                    cz["rbuf"] = []               # degisim noktasi: S sifirlaninca pencere bastan
                                elif _r is not None:
                                    cz["rbuf"] = (cz["rbuf"] + [_r])[-25:]
                                if cz["alarm_fi"] is not None and not cz["fire"]:      # bekleme penceresi (h_wait)
                                    if _r is not None:
                                        cz["wbuf"].append(_r)
                                    if fi >= cz["alarm_fi"] + h_wait:
                                        _wb = sorted(cz["wbuf"])
                                        cz["h_est"] = 0.7071 * _wb[len(_wb) // 2] if _wb else None
                                        if cz["h_est"] is not None and cz["h_est"] < H_SAFE:
                                            cz["descend"], cz["off"] = True, True
                                        else:
                                            cz["fire"] = True
                                elif online == "cusum_h" and h_wait > 0 and cz["S"] > cthr and decision_t is None:
                                    cz["alarm_fi"] = fi                       # alarm: karar bir pencere sonra
                                elif online in ("cusum", "cusum_h") and cz["S"] > cthr and decision_t is None:
                                    _rb = sorted(cz["rbuf"])
                                    cz["h_est"] = 0.7071 * _rb[len(_rb) // 2] if _rb else None
                                    if online == "cusum_h" and cz["h_est"] is not None and cz["h_est"] < H_SAFE:
                                        cz["descend"], cz["off"] = True, True     # inilebilir: durma, yuru ve in
                                    else:
                                        cz["fire"] = True
                        elif frozen_cmd is None and not cz["off"]:
                            cz["S"] = 0.0
                arrived, arrived_tm = val, tm
                smp_cmd = store.cmd_log.get(int(round(tm / FRAME_S)))
                if smp_cmd is not None and val is not None:
                    refdata["samples"].append((smp_cmd["phase"], smp_cmd["key"], val, twin_fk(smp_cmd),
                                               side[sid][0], smp_cmd["phase"] in ARMED_PHASES))
            store.tick(t)
            armed = (ph in ARMED_PHASES) and not frozen
            if ph == "basla" and key == 0 and t_walk0 is None:
                t_walk0 = t - FRAME_S
            # ---- yeni blok (firmware _tof(): TOF_N taze okuma) -> kalibrasyon ve karar
            flag, new_blk = 0, cur["block_new"]
            if new_blk:
                blk = cur["block"]
                vals = [s_["mm"] for s_ in blk]
                cmds_ok = all(s_["cmd"] is not None for s_ in blk)
                # B taban kalibrasyonu (kenar_kalibre: n medyan okuma, yayilim <= 30 mm)
                if cur["taban_mm"] is None and cmds_ok and all(
                        s_["cmd"]["phase"] == "kalibre" and s_["cmd"]["key"] >= 5 for s_ in blk):
                    kal_meds.append(fw_median(vals))
                    last = kal_meds[-B_KALIBRE_N:]
                    if len(last) == B_KALIBRE_N and None not in last and max(last) - min(last) <= B_KALIBRE_YAYILIM_MM:
                        cur["taban_mm"] = sorted(last)[len(last) // 2]
                if cmds_ok:
                    exps = [twin_expect(s_["cmd"]) for s_ in blk]
                    stop_d, blk_d, blk_e = rule_D(vals, exps, thr_d if thr_d is not None else 1e9)
                    blk_armed = all(s_["cmd"]["phase"] in ARMED_PHASES for s_ in blk)
                    stop_b = rule_B(vals, cur["taban_mm"], UP)[0] if cur["taban_mm"] is not None else False
                    if blk_armed and not frozen and blk_d is not None:
                        refdata["blocks"].append(blk_d - blk_e)
                        if t_cross is None and decision_t is None:
                            res_d_blocks.append(blk_d - blk_e)
                            if cur["taban_mm"] is not None:
                                res_b_blocks.append(blk_d - cur["taban_mm"])
                    stop = stop_b if online == "fw" else False
                    if armed and blk_armed and decision_t is None and stop:
                        decision_t, decision_fi, flag = t, fi, 1
                        age_at_dec = cur["tof_age_s"]
                        blk_age_at_dec = sum(t - s_["t_meas"] for s_ in blk) / len(blk)
                        feet_at_dec = feet_edge_mm
                        brake_at = brake_idx(fi)            # geri besleme: sonraki SINIR pozunda dur
                        # metrik: ayni blok bozuk okuma OLMADAN da tetikler miydi? (yalniz etiket icin)
                        cvals = [side[s_["sid"]][1] for s_ in blk]
                        dec_bad_in_block = int(any(side[s_["sid"]][0] for s_ in blk))
                        if method == "B":
                            c_stop = rule_B(cvals, cur["taban_mm"])[0]
                        else:
                            c_stop = rule_D(cvals, exps, thr_d)[0]
                        dec_outlier = int(not c_stop)
            # ---- dondurma (kapali dongu dogrulamasi): planlanan karede dur
            if ((freeze_fi is not None and fi == int(freeze_fi)) or cz["fire"]) and decision_t is None:
                decision_t, decision_fi, flag = t, fi, 1
                feet_at_dec = feet_edge_mm
                brake_at = brake_idx(fi)
            if brake_at is not None and frozen_cmd is None and fi >= brake_at:
                frozen_cmd = (ph, key, deg8)          # bu karenin komutu (SINIR pozu) tutulur
                stop_fi, feet_at_stop = fi, feet_edge_mm
            # ---- gercek olaylar (metrik)
            if ph == "kaydir" and hit_x is not None:
                start_real = 1000.0 * (EDGE_X_M - hit_x)
                refdata["beam_offset_m"] = float(hit_x - x0)
            if event and t_cross is None and ph in ARMED_PHASES and on_lower:
                t_cross = t
            if event:
                for leg in fpos:
                    if UP:                          # engel yuzune temas: ayak kenara degdi, ust yuzun altinda
                        if float(fpos[leg][0]) > EDGE_X_M - FOOT_R - 0.003 and float(fpos[leg][2]) < -h_m + FOOT_R - 0.003:
                            feet_down.add(leg)
                    elif float(fpos[leg][0]) > EDGE_X_M and float(fpos[leg][2]) < FOOT_R - h_m / 2.0:
                        feet_down.add(leg)
                if feet_down and t_foot_down is None:
                    t_foot_down = t
            zrel = float(p_b[2]) - (-h_m if (event and float(p_b[0]) > EDGE_X_M) else 0.0)
            if t_walk0 is not None:
                min_zrel = min(min_zrel, zrel)
                if t_foot_down is None:
                    pitch_pre_max = max(pitch_pre_max, abs(pitch))
                else:
                    pitch_post_max = max(pitch_post_max, abs(pitch))
                    roll_post_max = max(roll_post_max, abs(roll))
            if t_walk0 is not None:
                max_tilt = max(max_tilt, tilt)
            if not fell and (tilt > FALL_TILT_DEG or zrel < FALL_ZREL_M):
                fell, fell_t = True, t
            rB = None if (blk_d is None or cur["taban_mm"] is None) else blk_d - cur["taban_mm"]
            rD = None if (blk_d is None or blk_e is None) else blk_d - blk_e
            rows.append([t, ph, key, int(frozen), int(armed), meas, arrived, arrived_tm, int(new_blk),
                         blk_d if new_blk else None, blk_e if new_blk else None, cur["taban_mm"],
                         rB if new_blk else None, rD if new_blk else None, flag,
                         None if cur["tof_age_s"] is None else 1000.0 * cur["tof_age_s"], inj,
                         None if d_true is None else 1000.0 * d_true, int(on_lower), float(p_b[0]), float(p_b[2]),
                         pitch, roll, 1000.0 * float(fpos["fl"][2]), 1000.0 * float(fpos["fr"][2]), feet_edge_mm,
                         twin_fk({"phase": ph, "key": key, "deg": deg8})] + list(deg8) + [
                         rmeas, None if dr is None else 1000.0 * dr, fk_rear_cache[_rk]])
            if live_f is not None:
                _lv = cz["last"] if (cz.get("new") and cz["last"]) else (None, None, None)
                cz["new"] = False
                live_f.write("%.3f,%s,%s,%s,%s,%.2f,%s,%s,%d,%d,%.1f,%d,%s,%d,%d\n" % (
                    t, ph, "" if _lv[0] is None else "%.0f" % _lv[0], "" if _lv[1] is None else "%.1f" % _lv[1],
                    "" if _lv[2] is None else "%.1f" % _lv[2], cz["S"], "" if cur["taban_mm"] is None else "%.0f" % cur["taban_mm"],
                    "" if blk_d is None else "%.0f" % blk_d, int(decision_t is not None), int(on_lower), feet_edge_mm, int(fell),
                    "" if cz["h_est"] is None else "%.1f" % cz["h_est"], int(cz["descend"]), int(stop_fi is not None)))
                if fi % 5 == 0:
                    live_f.flush()
            # ---- bitis kosullari
            if stop_fi is not None and fi >= stop_fi + int(round(HOLD_AFTER_STOP_S / FRAME_S)):
                break
            if fell and t >= fell_t + 0.5:
                break
            if not event and t_walk0 is not None and t >= t_walk0 + NOEVENT_WALK_S:
                break
            if event and decision_t is None and t_foot_down is not None and t >= t_foot_down + post_s:
                break

        if live_f is not None:
            live_f.close()
        if rec is not None:
            rec.finish(world, 10)
        # ---- metrikler
        def fmt(v, n=2):
            return "" if v is None else (round(float(v), n) if not isinstance(v, str) else v)

        decided = decision_t is not None
        pre_end = min([x for x in (t_cross, decision_t) if x is not None] or [1e9])
        # temsil: olay oncesi yuruyuste, varan gecerli ve bozuk OLMAYAN ornekler
        smp_twin, smp_taban = [], []
        taban = cur["taban_mm"]
        for (kind_t, kind, val, tm) in [h_ for h_ in store.history if h_[1] == "tof"]:
            if val is None or tm is None or kind_t >= pre_end:
                continue
            sid = int(round(tm / FRAME_S)) - 1
            c = store.cmd_log.get(int(round(tm / FRAME_S)))
            if c is None or c["phase"] not in ARMED_PHASES or side.get(sid, (1, None))[0]:
                continue
            smp_twin.append(val - twin_expect(c))
            if taban is not None:
                smp_taban.append(val - taban)
        early = decided and bool(event) and (t_cross is None or decision_t < t_cross)
        latency = None if (not decided or t_cross is None or decision_t < t_cross) else decision_t - t_cross
        t_stop = None if stop_fi is None else round((stop_fi + 1) * FRAME_S, 4)
        foot_down_before_dec = t_foot_down is not None and (t_stop is None or t_foot_down <= t_stop)
        if cz["descend"]:
            label = "indi_dustu" if fell else ("indi" if t_foot_down is not None else "inis_karari")
        elif method is None:
            label = ("acik_dongu_dustu" if fell else "acik_dongu_indi" if t_foot_down is not None
                     else "acik_dongu_olaysiz") if event else "acik_dongu_olaysiz"
        elif event:
            # Algilama = isin basamagi gordukten SONRA, on ayak inmeden ONCE, bozuk okumasiz da tetiklenecek karar.
            if early:
                label = "erken_durus"            # basamaktan once durdu: algilama belirsiz (payda disi)
            elif foot_down_before_dec:
                label = "kacirdi_gec_durus" if decided else "kacirdi"   # on ayak indi: KACIRDI (sonradan dursa da)
            elif decided and dec_outlier:
                label = "aykiri_durus"           # ayak inmeden, yalniz bozuk okuma yuzunden durdu: belirsiz
            elif decided:
                label = "algiladi_durdu"
            else:
                label = "karar_yok"              # ayak inmeden kosu bitti (olmamali)
        else:
            label = "yanlis_durus" if decided else "dogru_devam"
        detected = 1 if label == "algiladi_durdu" else 0 if label in ("kacirdi", "kacirdi_gec_durus") else ""
        row = {
            "scenario": SCEN, "method": method or "ref", "seed": seed, "event": int(bool(event)),
            "tag": tag, "freeze_fi": "" if freeze_fi is None else int(freeze_fi), "online": online,
            "stop_mode": STOP_MODE, "decision_fi": "" if decision_fi is None else decision_fi,
            "stop_fi": "" if stop_fi is None else stop_fi,
            "front_feet_to_edge_at_brake_mm": fmt(feet_at_stop, 1),
            "h_est_mm": fmt(cz["h_est"], 1), "descend": int(cz["descend"]), "h_safe_mm": H_SAFE,
            "sigma_mm": TOF_SIGMA_MM, "bad_prob": TOF_BAD_PROB, "delay_fr": DELAY_FR,
            "pitch_err_deg": RUN["pitch_err_deg"], "max_tilt_deg": fmt(max_tilt, 2),
            "t_fell_s": fmt(fell_t), "base_x_final_m": fmt(rows[-1][19] if rows else None, 4),
            "step_h_mm": fmt(h_mm, 1), "step_class": "",
            "start_nominal_mm": fmt(start_mm, 1), "start_realized_mm": fmt(start_real if event else None, 1),
            "label": label, "decided": int(decided), "detected": detected if (event and method) else "",
            "t_walk_start_s": fmt(t_walk0), "t_cross_s": fmt(t_cross), "t_decision_s": fmt(decision_t),
            "latency_after_cross_s": fmt(latency, 3),
            "false_stop": int((decided and not event) or early),
            "decision_outlier_triggered": fmt(dec_outlier, 0), "decision_bad_in_block": fmt(dec_bad_in_block, 0),
            "front_foot_descended": int(t_foot_down is not None) if event else "",
            "front_feet_down_n": len(feet_down) if event else "",
            "t_front_foot_down_s": fmt(t_foot_down),
            "max_abs_pitch_before_descent_deg": fmt(pitch_pre_max, 2),
            "max_abs_pitch_after_descent_deg": fmt(pitch_post_max if t_foot_down is not None else None, 2),
            "max_abs_roll_after_descent_deg": fmt(roll_post_max if t_foot_down is not None else None, 2),
            "fell": int(fell), "min_base_z_rel_mm": fmt(1000.0 * min_zrel, 1),
            "up": int(UP), "climbed": (int((not fell) and bool(rows) and rows[-1][19] > EDGE_X_M + 0.10) if UP else ""),
            "front_feet_to_edge_at_stop_mm": fmt(feet_at_dec if event else None, 1),
            "front_feet_to_edge_final_mm": fmt(rows[-1][25] if event else None, 1),
            "taban_mm": fmt(taban, 1),
            "thr_mm": "",
            "rms_sample_twin_clean_mm": fmt(rms(smp_twin)), "rms_sample_taban_clean_mm": fmt(rms(smp_taban)),
            "rms_block_resid_D_mm": fmt(rms(res_d_blocks)), "rms_block_resid_B_mm": fmt(rms(res_b_blocks)),
            "max_block_resid_D_mm": fmt(max(res_d_blocks) if res_d_blocks else None),
            "max_block_resid_B_mm": fmt(max(res_b_blocks) if res_b_blocks else None),
            "meas_age_at_decision_ms": fmt(None if age_at_dec is None else 1000 * age_at_dec, 1),
            "block_mean_age_at_decision_ms": fmt(None if blk_age_at_dec is None else 1000 * blk_age_at_dec, 1),
            "n_pre_blocks": len(res_d_blocks), "sim_s": fmt(rows[-1][0] if rows else None),
            "history_len": len(store.history),
            "rough_mm": float(entry.get("rough_mm", 0) or 0), "ramp_deg": float(entry.get("ramp_deg") or 0),
            "rough_from_spawn": int(bool(entry.get("rough_from_spawn"))),
            "pitch_err_rear_deg": round(RUN["pitch_err_rear_deg"], 3),
        }
        with open(os.path.join(OUT_DIR, "%s_ts_%s.csv" % (SCEN, tag)), "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(TS_COLS)
            for r in rows:
                wr.writerow(["" if v is None else (("%.3f" % v) if isinstance(v, float) else v) for v in r])
        print("  run %-22s h %5s label %-15s t_cross %6s t_dec %6s lat %6s outl %s foot_down %s pitch_post %s fell %d taban %s rmsD %s rmsB %s age %s (wall %.0f s)" % (
            tag, row["step_h_mm"], label, row["t_cross_s"], row["t_decision_s"], row["latency_after_cross_s"],
            row["decision_outlier_triggered"], row["t_front_foot_down_s"], row["max_abs_pitch_after_descent_deg"],
            int(fell), row["taban_mm"], row["rms_block_resid_D_mm"], row["rms_block_resid_B_mm"],
            row["meas_age_at_decision_ms"], time.time() - t_wall))
        sys.stdout.flush()
        return row, refdata

    # isin ofseti (dogus x'inden isinin zemine degdigi noktaya): bir olaysiz kalibrasyon kosusu
    if os.path.isfile(BEAM_JSON):
        with open(BEAM_JSON, "r", encoding="utf-8") as f:
            ref = json.load(f)
    else:
        _, rd = run_one({"tag": "beam_cal", "seed": 199, "event": 0, "sigma_mm": 0.0, "bad_prob": 0.0}, {})
        ref = {"beam_offset_m": rd["beam_offset_m"]}
        with open(BEAM_JSON, "w", encoding="utf-8") as f:
            json.dump(ref, f, indent=1)
    print("%s beam offset %.4f m" % (T, ref["beam_offset_m"]))

    done = set()
    if os.path.isfile(RESULTS_CSV):
        with open(RESULTS_CSV, "r", encoding="utf-8") as f:
            done = set(r["tag"] for r in csv.DictReader(f))
    todo = [e for e in PLAN if args.no_resume or e["tag"] not in done]
    if args.max_runs:
        todo = todo[:args.max_runs]
    print("%s plan %d kosu ; tamam %d ; bu surecte %d" % (T, len(PLAN), len(done), len(todo)))
    n_ok = 0
    for e in todo:
        if args.pause and not HEADLESS:
            import msvcrt
            print("")
            print("  >>> SIRADAKI: %s" % e.get("title", e["tag"]))
            print("  >>> Baslatmak icin bu pencerede Enter'a bas.")
            sys.stdout.flush()
            while simulation_app.is_running():
                simulation_app.update()
                if msvcrt.kbhit() and msvcrt.getwch() in ("\r", "\n", " "):
                    break
            if not simulation_app.is_running():
                break
        row, _ = run_one(e, ref)
        new_file = not os.path.isfile(RESULTS_CSV)
        if not new_file:                       # basliklar farkliysa (eski surum) karistirma: eski dosyayi ayir
            with open(RESULTS_CSV, "r", encoding="utf-8") as f:
                _h = next(csv.reader(f), [])
            if _h != list(row.keys()):
                os.replace(RESULTS_CSV, RESULTS_CSV.replace(".csv", "_eski_%d.csv" % int(time.time())))
                new_file = True
        with open(RESULTS_CSV, "a", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                wr.writeheader()
            wr.writerow(row)
        n_ok += 1
        if not HEADLESS and not simulation_app.is_running():
            break
    status = "ok"
    print("  RESULT: OK - %d kosu ; kalan %d ; sonuclar %s" % (n_ok, len(PLAN) - len(done) - n_ok, RESULTS_CSV))
    sys.stdout.flush()
    if args.gui:
        while simulation_app.is_running():
            simulation_app.update()
except Exception as exc:
    print("%s EXCEPTION:" % T)
    traceback.print_exc()
    print("  RESULT: FAIL - exception %s: %s" % (type(exc).__name__, exc))
finally:
    print("%s closing SimulationApp (status %s)" % (T, status))
    sys.stdout.flush()
    simulation_app.close()
sys.exit(0 if status == "ok" else 1)
