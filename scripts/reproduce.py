#!/usr/bin/env python3
"""Recompute the paper's tables from the recorded runs (CPU only, no Isaac Sim) and check them.

    python scripts/reproduce.py                 everything (one evaluation at a time)
    python scripts/reproduce.py --only main     one group: main, obstacle, terrain, noise, sweeps, closed, figures
    python scripts/reproduce.py --check-only    no recomputation, only compare the existing out/ folder

Input : data/ (run tables + time series; the time series come from the Kaggle dataset), plans/, config/
Output: out/ (never touches data/ or results/). Two comparisons are printed at the end:
    1. out/ against results/  (the files behind the paper), value by value
    2. out/ against numbers typed from the paper
Folders can be moved with the environment variables DT_DATA and DT_OUT (Kaggle: DT_OUT=/kaggle/working/out).
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.setdefault("DT_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.setdefault("DT_OUT", os.path.join(ROOT, "out"))
PLANS, REF, CODE = os.path.join(ROOT, "plans"), os.path.join(ROOT, "results"), os.path.join(ROOT, "scripts", "analysis")
d = lambda n: os.path.join(DATA, n)
p = lambda n: os.path.join(PLANS, n)
o = lambda *n: os.path.join(OUT, *n)
GROUPS = ("main", "obstacle", "terrain", "noise", "sweeps", "closed", "figures")

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
ap.add_argument("--check-only", action="store_true")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
os.makedirs(OUT, exist_ok=True)


def run(script, *a, log):
    t = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with open(o(log + ".log"), "w", encoding="utf-8") as f:
        rc = subprocess.call([sys.executable, os.path.join(CODE, script)] + [str(x) for x in a], stdout=f, stderr=subprocess.STDOUT, env=env)
    print("%-28s %-26s %s  %.0f s" % (script, log, "ok" if rc == 0 else "FAILED (see %s.log)" % log, time.time() - t), flush=True)
    return rc


def evaluate(name, runs, plans, *extra):
    base = ["--runs"] + [d(r) for r in runs] + ["--plan"] + [p(q) for q in plans] + ["--stop-mode", "fren", "--out", o(name), "--no-figs"]
    return run("p1_evaluate.py", *base, *extra, log=name)


MAIN = (["plan_main_runs.csv"], ["plan_main.json"])
DOWN = ("--twin", "kin", "--h-ok", "28", "--h-safe", "23")
UP = ("--twin", "kin", "--direction", "up", "--h-ok", "15", "--h-safe", "12")
TERR = DOWN + ("--adapt-fr", "280", "--test-split")


def compute(g):
    if g == "main":
        evaluate("eval_fren_kin", *MAIN, *DOWN)
        evaluate("eval_zfa_kin", *MAIN, "--twin", "kin", "--thr-mode", "zfa")
        evaluate("eval_fren", *MAIN, "--twin", "tablo", "--h-ok", "28", "--h-safe", "23")      # phase-table twin (closed-loop control)
        run("p1_extra.py", o("eval_fren_kin"), p("plan_main.json"), log="sensitivity")
    if g == "obstacle":
        for n, x in (("eval_up_kin", ()), ("eval_up_kin_zfa", ("--thr-mode", "zfa"))):
            evaluate(n, ["plan_engel_runs.csv", "plan_main_runs.csv"], ["plan_engel.json", "plan_main_duz.json"], *UP, *x)
    if g == "terrain":
        for a, s in ((3, "_r3"), (6, "_r6"), (10, "")):
            evaluate("eval_zemin_rough%ds" % a, MAIN[0] + ["plan_zemin2%s_runs.csv" % s], MAIN[1] + ["plan_zemin2%s.json" % s], *TERR, "rough%ds" % a)
        for a in (5, 10, 15, 20, 30):
            evaluate("eval_zemin_ramp%d" % a, MAIN[0] + ["plan_zemin2_runs.csv"], MAIN[1] + ["plan_zemin2.json"], *TERR, "ramp%d" % a)
        run("p1_terrain_summary.py", log="terrain_summary")                                     # needs eval_fren_kin
    if g == "noise":
        run("p1_noise_dist.py", log="noise_generate")
        run("p1_noise_dist.py", "--check", log="noise_check")
        evaluate("eval_noised", MAIN[0] + ["plan_nds_runs.csv"], MAIN[1] + ["plan_nds.json"], *DOWN, "--test-split", "noised")
    if g == "sweeps":
        run("p1_inis_analiz.py", d("plan_inis_runs.csv"), o("eval_inis"), log="landing_test")
        run("p1_cikis_analiz.py", d("plan_cikis_runs.csv"), o("eval_cikis"), log="climbing_test")
    if g == "closed":                                                                          # needs main, obstacle, terrain, noise
        run("p1_validate.py", p("plan_val.json"), d("plan_val_runs.csv"), o("validation_freeze.json"), log="closed_freeze")
        for n, e, v in (("plan_val2", "eval_fren", "validation2.json"), ("plan_val3", "eval_fren_kin", "validation3.json")):
            run("p1_validate2.py", p(n + ".json"), d(n + "_runs.csv"), d("plan_main_runs.csv"), o(e, "inis.json"), "28", o(e, v), log="closed_" + n[5:])
        run("p1_validate_up.py", p("plan_val4_up.json"), d("plan_val4_up_runs.csv"), d("plan_engel_runs.csv"), o("eval_up_kin", "inis.json"), "15",
            o("eval_up_kin", "validation4.json"), log="closed_val4")
        run("p1_validate_s4.py", p("plan_cl_s4_all.json"), d("plan_cl_s4_all_runs.csv"), o("validation_s4.json"), log="closed_s4")
        closed_noise()
    if g == "figures":
        run("p1_paper_figs.py", o("eval_fren_kin"), o("figures"), log="figures_main")
        run("p1_obstacle_fig.py", o("figures", "fig_obstacle.png"), log="figure_obstacle")
        run("p1_terrain_fig.py", o("figures", "fig_terrain.png"), log="figure_terrain")


def closed_noise():
    """Closed-loop runs with distance-dependent noise against the offline prediction (CUSUM_D_h)."""
    plan = {e["tag"]: e for e in json.load(open(p("plan_cl_noised20.json"), encoding="utf-8"))}
    pred = {r["tag"]: r for r in json.load(open(o("eval_noised", "inis.json"), encoding="utf-8"))["inis"]["CUSUM_D_h"]}
    rows = []
    for r in csv.DictReader(open(d("plan_cl_noised20_runs.csv"), encoding="utf-8")):
        q = pred["nds_" + plan[r["tag"]]["src_tag"]]
        act = ("erken_durus" if r["label"] == "erken_durus" else "dustu" if r["fell"] == "1" else
               "indi" if r["front_foot_descended"] == "1" or r["stop_fi"] in ("", None) else "durdu")
        rows.append({"tag": r["tag"], "h": plan[r["tag"]]["h_mm"], "pred": q["oc"], "act": act, "h_on": r["h_est_mm"], "h_off": q["h_est"]})
    json.dump({"n": len(rows), "agree": sum(x["pred"] == x["act"] for x in rows), "rows": rows}, open(o("validation_noised.json"), "w"), indent=1)


# ---------------------------------------------------------------- comparison 1: out/ against results/
def diff(a, b, path=""):
    """Differences of b against the reference a (keys missing from the reference are ignored)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in a for x in (diff(a[k], b[k], path + "/" + k) if k in b else [path + "/" + k + " missing"])]
    if isinstance(a, list) and isinstance(b, list):
        return [path + " length"] if len(a) != len(b) else [x for i, (u, v) in enumerate(zip(a, b)) for x in diff(u, v, "%s[%d]" % (path, i))]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) else ["%s %r -> %r" % (path, a, b)]
    return [] if a == b else ["%s %r -> %r" % (path, a, b)]


# eval_fren (phase-table twin, only a closed-loop control in the paper) was computed before the standing offset changed from the
# plain to the upper median (the version used online). Thresholds move by about 1 %, every run keeps its outcome.
KNOWN = {"eval_fren/%s.json" % n for n in ("demo_params", "inis", "metrics")}


def compare_results():
    n_ok, bad, known = 0, [], []
    for dp, _, fs in os.walk(REF):
        for f in sorted(fs):
            rel = os.path.relpath(os.path.join(dp, f), REF).replace("\\", "/")
            if not f.endswith(".json") or f == "isaac_walk.json" or not os.path.isfile(o(rel)):
                continue
            x = diff(json.load(open(os.path.join(dp, f), encoding="utf-8")), json.load(open(o(rel), encoding="utf-8")))
            n_ok += not x
            if x:
                (known if rel in KNOWN else bad).append((rel, x))
    print("\nout/ against results/: %d JSON files identical, %d different, %d with the known offset difference (%s)" % (
        n_ok, len(bad), len(known), ", ".join(rel for rel, _ in known) or "-"))
    for rel, x in bad:
        print("  %s: %d differences, first: %s" % (rel, len(x), "; ".join(x[:3])))
    return len(bad)


# ---------------------------------------------------------------- comparison 2: out/ against the paper
def paper_checks():
    J = {}

    def j(*n):
        if n not in J:
            J[n] = json.load(open(o(*n), encoding="utf-8"))
        return J[n]
    M = lambda e: j(e, "metrics.json")
    I = lambda e: j(e, "inis.json")
    st = lambda e, m: (lambda x: "%d/%d, %d/%d, %.2f" % (x["safe_stop"], x["event_runs"], x["noevent_false_stop"], x["noevent_runs"], x["false_stop_total_per_m"]))(M(e)["test"][m])
    dos = lambda e, m: (lambda s: "%d/%d, %d/%d, %d/%d" % (s["tehlikeli"]["durdu"], s["tehlikeli"]["n"], s["inilebilir"]["indi"], s["inilebilir"]["n"],
                                                       s["duz"]["bosuna_durus"], s["duz"]["n"]))(I(e)["inis_sum"][m])
    he = lambda k: (lambda x: "%.1f / %.1f / %.1f" % (x["mae_mm"], x["sd_err_mm"], x["max_abs_mm"]))(I("eval_fren_kin")["h_err_split"][k])
    agree = lambda *n: (lambda x: "%d/%d" % (x["agree"], x["n"]))(j(*n))
    F, U, Z = "eval_fren_kin", "eval_up_kin", "eval_up_kin_zfa"
    C = [("Thresholds CUSUM_B / CUSUM_D (mm)", lambda: "%.0f / %.0f" % (M(F)["thresholds"]["CUSUM_B"], M(F)["thresholds"]["CUSUM_D"]), "725 / 2221"),
         ("Threshold CUSUM_D, zero-false-stop (mm)", lambda: "%.0f" % M("eval_zfa_kin")["thresholds"]["CUSUM_D"], "235"),
         ("Residual spread without / with twin (mm)", lambda: "%.1f / %.1f" % (M(F)["cusum"]["B"]["sigma"], M(F)["cusum"]["D"]["sigma"]), "14.8 / 5.8")]
    for m, v in (("B_fw", "35/60, 9/20, 1.15"), ("B_fw_k2", "35/60, 0/20, 0.00"), ("B_opt", "46/60, 9/20, 1.15"), ("D_6s", "48/60, 9/20, 1.15"),
                 ("D_6s_k2", "53/60, 0/20, 0.00"), ("D_opt", "48/60, 9/20, 1.15"), ("CUSUM_B", "58/60, 0/20, 0.00"), ("CUSUM_D", "60/60, 0/20, 0.00"),
                 ("LR_raw", "41/60, 12/20, 1.42"), ("LR_twin", "44/60, 12/20, 1.48")):
        C.append(("Stop decision %s: safe, flat, FS/m" % m, lambda m=m: st(F, m), v))
    C.append(("CUSUM_D vs B_fw discordant, p", lambda: (lambda x: "%d vs %d, %.0e" % (x["only_method"], x["only_ref"], x["mcnemar_p"]))(M(F)["paired_test"]["CUSUM_D_vs_B_fw"]), "25 vs 0, 6e-08"))
    for m, v in (("B_fw_k2", "34/34, 23/23, 0/20"), ("CUSUM_B_h", "31/34, 12/23, 0/20"), ("CUSUM_B_h_bekle", "34/34, 19/23, 0/20"), ("CUSUM_D_h", "34/34, 20/23, 0/20")):
        C.append(("Descend-or-stop %s: stopped, descended, flat" % m, lambda m=m: dos(F, m), v))
    C += [("Height error, twin at alarm: MAE / SD / max (mm)", lambda: he("D_test"), "2.0 / 2.5 / 6.7"),
          ("Height error, twin-less at alarm", lambda: he("B_test"), "10.1 / 14.0 / 62.1"),
          ("Height error, twin-less one cycle later", lambda: he("B_bekle_test"), "2.0 / 2.6 / 7.7")]
    for e, m, v in ((U, "B_fw", "26/34, 21/22, 0/20"), (U, "B_fw_k2", "23/34, 22/22, 0/20"), (U, "CUSUM_D", "34/34, 0/22, 0/20"), (U, "CUSUM_D_h", "34/34, 18/22, 0/20"),
                    (U, "CUSUM_B_h_bekle", "29/34, 20/22, 0/20"), (U, "CUSUM_D_h_bekle", "34/34, 16/22, 0/20"),
                    (Z, "CUSUM_B_h_bekle", "34/34, 18/22, 0/20"), (Z, "CUSUM_D_h_bekle", "34/34, 16/22, 0/20")):
        C.append(("Raised blocks %s%s: stopped, climbed, flat" % (m, " (ZFS)" if e == Z else ""), lambda e=e, m=m: dos(e, m), v))
    for a, v, w in ((3, "60/60, 0/20, 0.00", "35/35, 18/23, 0/20"), (6, "58/60, 5/20, 0.40", "35/35, 15/23, 0/20"), (10, "48/60, 7/20, 1.09", "29/36, 11/23, 0/20")):
        C.append(("Bumps %d mm, CUSUM_D: safe, flat, FS/m" % a, lambda a=a: st("eval_zemin_rough%ds" % a, "CUSUM_D"), v))
        C.append(("Bumps %d mm, CUSUM_D_h_wait" % a, lambda a=a: dos("eval_zemin_rough%ds" % a, "CUSUM_D_h_bekle"), w))
    C += [("Bumps 10 mm, online re-alignment: safe", lambda: "%d/60" % M("eval_zemin_rough10s")["test"]["CUSUM_A"]["safe_stop"], "55/60"),
          ("Distance-dependent noise, CUSUM_D", lambda: st("eval_noised", "CUSUM_D"), "60/60, 0/20, 0.00"),
          ("Distance-dependent noise, CUSUM_D_h", lambda: dos("eval_noised", "CUSUM_D_h"), "34/34, 20/23, 0/20"),
          ("Landing test: safe-descent height (mm)", lambda: "%g" % j("eval_inis", "inis_testi.json")["h_ok"], "28"),
          ("Closed loop: instant freeze", lambda: agree("validation_freeze.json"), "133/133"),
          ("Closed loop: phase-table twin + firmware", lambda: "%d/%d" % tuple(sum(x[k] for x in j("eval_fren", "validation2.json")["summary"].values()) for k in ("agree", "n")), "140/140"),
          ("Closed loop: kinematic twin", lambda: "%d/%d" % tuple(sum(x[k] for x in j(F, "validation3.json")["summary"].values()) for k in ("agree", "n")), "80/80"),
          ("Closed loop: raised blocks", lambda: (lambda x: "%d/%d" % (x["agree"], x["n"]))(j(U, "validation4.json")["summary"]), "60/60"),
          ("Closed loop: bumps and ramps", lambda: agree("validation_s4.json"), "200/200"),
          ("Closed loop: distance-dependent noise", lambda: agree("validation_noised.json"), "20/20")]
    bad = skipped = 0
    print("\nout/ against the paper:")
    for name, f, want in C:
        try:
            got = f()
        except (FileNotFoundError, KeyError):
            skipped += 1
            print("  --    %-52s not computed" % name)
            continue
        bad += got != want
        print("  %-5s %-52s %-22s paper: %s" % ("ok" if got == want else "DIFF", name, got, want))
    print("%d checks, %d different, %d not computed" % (len(C), bad, skipped))
    return bad


if __name__ == "__main__":
    if not args.check_only:
        if not os.path.isfile(d("P1_basamak_ts_ev001.csv")):
            sys.exit("Time series not found in %s. Download the Kaggle dataset first (see README.md)." % DATA)
        for g in GROUPS:
            if g in args.only:
                compute(g)
    sys.exit(1 if compare_results() + paper_checks() else 0)
