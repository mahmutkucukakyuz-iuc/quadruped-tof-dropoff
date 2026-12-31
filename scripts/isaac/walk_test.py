#!/usr/bin/env python3
"""Isaac Sim 5.1.0 standalone walk test: plays the firmware gait frames on the 8-DOF quadruped.

Frames: config/gait_forward.csv (exported from the real robot's
yuruyus.py / denge.py / kinematics.py). One row = 20 ms = one set of 8 joint position targets (deg).
Playback order = firmware (main.py _sira_surekli + yuruyus.sur_sira):
    stand -> duz -> hazirlik -> kaydir -> basla -> dongu x n (k = (kg+1+i) % N) -> fren -> kaydir_bitir -> bitir
The robot starts standing, settles 1 s, then the frames are applied at 50 Hz (physics 1/400 s, 8 steps/frame).

Run (from the repository root):
    python -u scripts/isaac/walk_test.py --headless
    python -u scripts/isaac/walk_test.py --headless --cycles 10
    python -u scripts/isaac/walk_test.py --gui     (window; repeats until closed)
Output: out/isaac_walk.json, out/isaac_walk.csv and a "RESULT:" line (do not trust the process exit code).

Scene / articulation / contact code follows drop_test.py (same verified rules: no RigidPrim on the root
link, sleepThreshold = 0 before reset, no USD authoring after world.reset(), Vulkan off).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

DEFAULT_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser(description="Isaac Sim walk test (firmware gait playback) for the 8-DOF quadruped")
ap.add_argument("--headless", action="store_true", help="run without a window")
ap.add_argument("--gui", action="store_true", help="window; after the measured run repeat the walk until the window is closed")
ap.add_argument("--cycles", type=int, default=6, help="number of gait cycles (firmware ileri(n)); >= 6 gives 5 full loop passes")
ap.add_argument("--pkg", default=DEFAULT_PKG)
ap.add_argument("--usd", default=None, help="default: <pkg>/usd/quadruped.usd")
ap.add_argument("--gait", default=None, help="default: <pkg>/config/gait_forward.csv")
ap.add_argument("--out", default=None, help="default: <pkg>/out/isaac_walk  (.json and .csv are appended)")
ap.add_argument("--no-finish", action="store_true", help="skip the kaydir_bitir + bitir frames")
ap.add_argument("--settle", type=float, default=1.0, help="standing time before the first frame [s]")
ap.add_argument("--clearance", type=float, default=0.01, help="foot clearance at spawn [m]")
ap.add_argument("--dt", type=float, default=1.0 / 400.0, help="physics step [s]")
ap.add_argument("--kp", type=float, default=20.0, help="drive stiffness [N*m/rad]")
ap.add_argument("--kv", type=float, default=0.5, help="drive damping [N*m*s/rad]")
ap.add_argument("--effort", type=float, default=3.9, help="max joint torque [N*m]")
ap.add_argument("--armature", type=float, default=0.005, help="joint armature [kg*m^2]")
ap.add_argument("--mu-static", type=float, default=0.8)
ap.add_argument("--mu-dynamic", type=float, default=0.7)
ap.add_argument("--speed", type=float, default=1.0, help="display speed-up in --gui, e.g. 4 (physics and results unchanged)")
ap.add_argument("--record", default=None, help="video recording: frames go to <folder>/frames (default off; use with --out)")
ap.add_argument("--cam", default=None, help="camera for --record: ex,ey,ez,tx,ty,tz")
args = ap.parse_args()
SPEED = max(0.25, float(args.speed))
RENDER_EVERY = max(1, int(round(SPEED)))
HEADLESS = bool(args.headless) and not args.gui
REC = None
if args.record:
    if args.gui or args.headless:
        print("  RESULT: FAIL - --record runs windowed, without --gui/--headless")
        sys.exit(2)
    if args.out is None:             # recording must not overwrite the measured out/isaac_walk.* files
        args.out = os.path.join(os.path.abspath(args.record), "isaac_walk")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from recorder import Recorder
    REC = Recorder(os.path.join(os.path.abspath(args.record), "frames"), args.cam)
    REC_STAND = Recorder(os.path.join(os.path.abspath(args.record), "stand_frames"), None)

USD_PATH = os.path.abspath(args.usd or os.path.join(args.pkg, "usd", "quadruped.usd"))
GAIT_PATH = os.path.abspath(args.gait or os.path.join(args.pkg, "config", "gait_forward.csv"))
OUT_BASE = os.path.abspath(args.out or os.path.join(args.pkg, "out", "isaac_walk"))

LEGS = ("fl", "fr", "rl", "rr")
JOINTS = ["%s_%s_joint" % (leg, j) for leg in LEGS for j in ("shoulder", "knee")]
ROBOT_PRIM = "/World/quadruped"
BASE_HEIGHT = 0.178
FRAME_S = 0.02
CONTACT_MIN_N = 0.05   # foot counts as "in contact" above this normal+friction force (robot weight 18.15 N)
CRIT = {"roll_pitch_abs_max_deg": 15.0, "min_advance_per_cycle_mm": 5.0}
T = "[walk_test]"

warnings_list = []


def warn(msg):
    warnings_list.append(msg)
    print("  WARNING: " + msg)


def rpy_deg(q):
    """Quaternion (w, x, y, z) -> roll, pitch, yaw in degrees (same formula as drop_test.py)."""
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def load_gait(path):
    """Returns (meta, header_lines, phases) ; phases[name] = list of (k, flag, [8 deg in JOINTS order])."""
    meta, head, phases = {}, [], {}
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    data = []
    for ln in lines:
        if ln.startswith("#"):
            head.append(ln)
            if ln.startswith("# meta:"):
                for tok in ln[7:].split():
                    k, v = tok.split("=")
                    meta[k] = float(v)
        elif ln.strip():
            data.append(ln)
    rd = csv.DictReader(data)
    for row in rd:
        phases.setdefault(row["phase"], []).append(
            (int(row["k"]), int(row["flag"]), [float(row[j]) for j in JOINTS]))
    return meta, head, phases


def build_sequence(meta, phases, n, finish):
    """Firmware playback order. Returns list of (phase, k, cycle_pass, [8 deg])."""
    N, kg = int(meta["N"]), int(meta["kg"])
    D = {k: a for k, _, a in phases["dongu"]}
    if len(D) != N:
        raise RuntimeError("dongu block has %d frames, meta says N=%d" % (len(D), N))
    seq = []
    for ph in ("duz", "hazirlik", "kaydir", "basla"):
        seq += [(ph, k, -1, a) for k, _, a in phases.get(ph, [])]
    for i in range(n * N - 2 * kg):                       # yuruyus.sur_sira: D from kg+1, n*N - 2*kg frames
        seq.append(("dongu", (kg + 1 + i) % N, i // N, D[(kg + 1 + i) % N]))
    seq += [("fren", k, -1, a) for k, _, a in phases.get("fren", [])]
    if finish:
        for ph in ("kaydir_bitir", "bitir"):
            seq += [(ph, k, -1, a) for k, _, a in phases.get(ph, [])]
    return seq


print("%s USD  : %s" % (T, USD_PATH))
print("%s gait : %s" % (T, GAIT_PATH))
print("%s out  : %s(.json|.csv)" % (T, OUT_BASE))
for p in (USD_PATH, GAIT_PATH):
    if not os.path.isfile(p):
        print("%s ERROR: file not found: %s" % (T, p))
        print("  RESULT: FAIL - input file missing")
        sys.exit(2)
os.makedirs(os.path.dirname(OUT_BASE), exist_ok=True)
META, GAIT_HEAD, PHASES = load_gait(GAIT_PATH)
SEQ = build_sequence(META, PHASES, args.cycles, not args.no_finish)
STAND_DEG = PHASES["stand"][0][2]
N_LOOP, KG = int(META["N"]), int(META["kg"])
EXP_ADV_MM = float(META["S_mm"])
EXP_SPEED = EXP_ADV_MM / (N_LOOP * FRAME_S)
print("%s gait meta: %s" % (T, META))
print("%s sequence: %d frames = %.2f s ; cycles %d ; N %d ; expected %.1f mm/cycle, %.2f mm/s" % (
    T, len(SEQ), len(SEQ) * FRAME_S, args.cycles, N_LOOP, EXP_ADV_MM, EXP_SPEED))

print("%s step 1/6: starting SimulationApp (headless=%s)" % (T, HEADLESS))
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": HEADLESS, "width": 1280, "height": 720,
                                "extra_args": ["--/app/vulkan=false"]})  # Vulkan backend crashes on driver 621.47

result = {"script": "walk_test.py", "status": "error", "pass": False}
exit_code = 1
try:
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    def to_np(v):
        if v is None:
            return None
        for attr in ("detach", "cpu", "numpy"):
            if hasattr(v, attr):
                try:
                    v = getattr(v, attr)()
                except Exception:
                    pass
        return np.asarray(v, dtype=float)

    # ---------------------------------------------------------------- scene (same as drop_test.py)
    print("%s step 2/6: scene" % T)
    world = World(physics_dt=args.dt, rendering_dt=FRAME_S, stage_units_in_meters=1.0)
    physics_dt = float(world.get_physics_dt())
    sub = int(round(FRAME_S / physics_dt))
    print("  physics dt %.6f s, %d physics steps per 20 ms frame" % (physics_dt, sub))
    stage = omni.usd.get_context().get_stage()
    add_reference_to_stage(usd_path=USD_PATH, prim_path=ROBOT_PRIM)
    z0 = BASE_HEIGHT + args.clearance
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath(ROBOT_PRIM)).SetTranslate(Gf.Vec3d(0.0, 0.0, z0))
    PhysicsSchemaTools.addGroundPlane(stage, "/World/groundPlane", "Z", 25.0, Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5))
    if not HEADLESS:
        UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(800.0)
        try:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=[0.35, -0.75, 0.35], target=[0.15, 0.0, 0.10])
        except Exception as e:
            print("  note: camera not set (%s)" % e)
    if REC:
        REC.set_camera()
        REC.ground_marks(stage, -0.30, 0.80)

    art_root, bodies = None, {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PRIM)):
        if art_root is None and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_root = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = str(prim.GetPath())
    if art_root is None:
        raise RuntimeError("no ArticulationRootAPI under %s" % ROBOT_PRIM)
    base_path = bodies.get("base_link")
    foot_paths = {leg: bodies["%s_foot" % leg] for leg in LEGS}
    print("  articulation root: %s ; feet: %s" % (art_root, foot_paths))

    # Friction material: ground colliders, robot root AND every foot collider directly (README item 9:
    # inheritance from the robot root binding was never verified, so the feet are bound explicitly).
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/contact")
    mat_api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mat_api.CreateStaticFrictionAttr(args.mu_static)
    mat_api.CreateDynamicFrictionAttr(args.mu_dynamic)
    mat_api.CreateRestitutionAttr(0.0)
    targets = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/groundPlane")) if p.HasAPI(UsdPhysics.CollisionAPI)]
    targets.append(stage.GetPrimAtPath(ROBOT_PRIM))
    # The importer puts the colliders in instanced sub-prims, so the foot LINK prims are bound as well
    # (stronger than descendants) and the resolved binding of every foot collider is read back from USD.
    targets += [stage.GetPrimAtPath(foot_paths[leg]) for leg in LEGS]
    bound = []
    for p in targets:
        try:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                mat, UsdShade.Tokens.strongerThanDescendants if p.GetName().endswith("_foot")
                else UsdShade.Tokens.weakerThanDescendants, "physics")
            bound.append(str(p.GetPath()))
        except Exception as e:
            warn("material not bound to %s (%s)" % (p.GetPath(), e))
    foot_colliders = {}
    for leg in LEGS:
        for p in Usd.PrimRange(stage.GetPrimAtPath(foot_paths[leg]), Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                try:
                    m = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
                    foot_colliders[str(p.GetPath())] = str(m.GetPath()) if m else None
                except Exception as e:
                    foot_colliders[str(p.GetPath())] = "error: %s" % e
    print("  friction mu_s %.2f mu_d %.2f bound to: %s" % (args.mu_static, args.mu_dynamic, bound))
    print("  foot colliders -> resolved physics material (USD): %s" % foot_colliders)
    if not foot_colliders or any(v != "/World/PhysicsMaterials/contact" for v in foot_colliders.values()):
        warn("foot collider friction material could not be confirmed from USD (see the line above)")

    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(art_root)).CreateSleepThresholdAttr().Set(0.0)

    # Foot contacts from the PhysX contact report (verified in drop_test.py).
    step_contacts = {}
    from omni.physx import get_physx_simulation_interface
    for path in foot_paths.values():
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr().Set(0.0)
    path_to_leg = {v: k for k, v in foot_paths.items()}

    def _on_contact(headers, data):
        for h in headers:
            if "LOST" in str(h.type):
                continue
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            for mine, other in ((a0, a1), (a1, a0)):
                leg = path_to_leg.get(mine)
                if leg is None or other.startswith(ROBOT_PRIM):
                    continue
                imp = np.zeros(3)
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    imp += np.array(data[i].impulse, dtype=float)
                step_contacts[leg] = step_contacts.get(leg, 0.0) + float(np.linalg.norm(imp)) / physics_dt

    contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(_on_contact)

    # ---------------------------------------------------------------- start physics
    print("%s step 3/6: world.reset() and articulation" % T)
    art = Articulation(prim_paths_expr=art_root, name="quadruped",
                       positions=np.array([[0.0, 0.0, z0]]), orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
    world.reset()
    art.initialize()
    dof_names = list(art.dof_names)
    n_dof = int(art.num_dof)
    print("  num_dof = %d, dof order = %s" % (n_dof, dof_names))
    missing = [j for j in JOINTS if j not in dof_names]
    if missing or n_dof != 8:
        raise RuntimeError("expected the 8 leg joints as DOFs; missing %s, num_dof %d" % (missing, n_dof))
    idx = np.array([int(art.get_dof_index(j)) for j in JOINTS])     # CSV column -> DOF index (by NAME)
    ones = np.ones((1, n_dof))
    art.set_gains(kps=ones * args.kp, kds=ones * args.kv)
    art.set_max_efforts(ones * args.effort)
    art.set_armatures(ones * args.armature)
    art.set_solver_position_iteration_counts(np.array([8]))
    kps1, kds1 = [to_np(v) for v in art.get_gains()]
    print("  gains in use: kp %s kd %s ; max effort %.2f N*m ; armature %.4f" % (
        np.round(kps1[0], 3), np.round(kds1[0], 4), args.effort, args.armature))

    def targets_rad(deg8):
        q = np.zeros((1, n_dof))
        q[0, idx] = np.radians(np.asarray(deg8, dtype=float))
        return q

    def base_pose():
        p, q = art.get_world_poses()
        return to_np(p)[0], to_np(q)[0]

    def spawn():
        q0 = targets_rad(STAND_DEG)
        art.set_world_poses(positions=np.array([[0.0, 0.0, z0]]), orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
        art.set_joint_positions(q0)
        art.set_joint_position_targets(q0)
        try:
            art.set_velocities(np.zeros((1, 6)))
            art.set_joint_velocities(np.zeros((1, n_dof)))
        except Exception as e:
            print("  note: could not zero the velocities (%s)" % e)
        for _ in range(int(round(args.settle / physics_dt))):
            world.step(render=False)
        if not HEADLESS:
            world.step(render=True)

    def play(record, realtime=False):
        """Plays SEQ once. Returns the log (list of dict) if record, else None. False if the window was closed."""
        log = [] if record else None
        t_wall = time.time()
        for fi, (ph, k, cyc, deg8) in enumerate(SEQ):
            q_t = targets_rad(deg8)
            art.set_joint_position_targets(q_t)
            for s in range(sub):
                if s == sub - 1:
                    step_contacts.clear()
                world.step(render=(not HEADLESS) and (REC is None) and s == sub - 1 and fi % RENDER_EVERY == 0)
            if REC and record:
                REC.grab(world, (fi + 1) * FRAME_S, ph)
            if not HEADLESS and not simulation_app.is_running():
                return False if not record else log
            if record:
                p_b, q_b = base_pose()
                r, pt, yw = rpy_deg(q_b)
                q_m = np.degrees(to_np(art.get_joint_positions())[0][idx])
                log.append({"t": round((fi + 1) * FRAME_S, 4), "phase": ph, "k": k, "cycle": cyc,
                            "x": float(p_b[0]), "y": float(p_b[1]), "z": float(p_b[2]),
                            "roll": r, "pitch": pt, "yaw": yw,
                            "tgt": [float(v) for v in deg8], "q": [float(v) for v in q_m],
                            # a contact header can persist with zero impulse while the foot is in the air
                            "contact": [1 if step_contacts.get(leg, 0.0) > CONTACT_MIN_N else 0 for leg in LEGS],
                            "force": [float(step_contacts.get(leg, 0.0)) for leg in LEGS]})
            if realtime:
                lag = (fi + 1) * FRAME_S / SPEED - (time.time() - t_wall)
                if lag > 0:
                    time.sleep(lag)
        return log if record else True

    # ---------------------------------------------------------------- measured run
    print("%s step 4/6: spawn in STAND (%s deg), settle %.1f s" % (T, [round(v, 2) for v in STAND_DEG[:2]], args.settle))
    spawn()
    p0, q0 = base_pose()
    r0, pt0, yw0 = rpy_deg(q0)
    print("  after settle: base x %.4f y %.4f z %.4f m ; roll %.2f pitch %.2f yaw %.2f deg ; feet in contact %d" % (
        p0[0], p0[1], p0[2], r0, pt0, yw0, len(step_contacts)))
    print("%s step 5/6: playing %d frames (%.1f s simulated)" % (T, len(SEQ), len(SEQ) * FRAME_S))
    if REC:                          # standing shot: camera moves on an arc, physics is not stepped
        REC.warmup(world)
        REC_STAND.orbit(world, [0.0, 0.0, 0.10], 0.62, 0.30, 160)
        REC_STAND.finish(world, 10)
        REC.set_camera()
        REC.warmup(world, 20)
    log = play(record=True, realtime=False)
    if REC:
        REC.finish(world)

    # ---------------------------------------------------------------- evaluate
    print("%s step 6/6: evaluating" % T)
    arr = lambda key: np.array([e[key] for e in log], dtype=float)   # noqa: E731
    X, Yy, Z, RO, PI, YA = arr("x"), arr("y"), arr("z"), arr("roll"), arr("pitch"), arr("yaw")
    YA = np.degrees(np.unwrap(np.radians(YA)))
    TG, QM = arr("tgt"), arr("q")
    CT = arr("contact")
    finite = bool(np.isfinite(np.concatenate([X, Yy, Z, RO, PI, YA, QM.ravel()])).all())
    ph_arr = [e["phase"] for e in log]

    def seg(name):
        ii = [i for i, p in enumerate(ph_arr) if p == name]
        return (ii[0], ii[-1]) if ii else None

    phase_report = {}
    for name in ("duz", "hazirlik", "kaydir", "basla", "dongu", "fren", "kaydir_bitir", "bitir"):
        s = seg(name)
        if s is None:
            continue
        a, b = s
        xa = X[a - 1] if a > 0 else float(p0[0])
        ya = Yy[a - 1] if a > 0 else float(p0[1])
        ywa = YA[a - 1] if a > 0 else yw0
        phase_report[name] = {
            "frames": b - a + 1, "duration_s": (b - a + 1) * FRAME_S,
            "dx_mm": 1000 * (X[b] - xa), "dy_mm": 1000 * (Yy[b] - ya), "dyaw_deg": float(YA[b] - ywa),
            "roll_min_deg": float(RO[a:b + 1].min()), "roll_max_deg": float(RO[a:b + 1].max()),
            "pitch_min_deg": float(PI[a:b + 1].min()), "pitch_max_deg": float(PI[a:b + 1].max()),
            "z_min_m": float(Z[a:b + 1].min()), "z_max_m": float(Z[a:b + 1].max()),
            "joint_err_max_deg": float(np.abs(QM[a:b + 1] - TG[a:b + 1]).max()),
        }

    # walking block = basla + dongu + fren = exactly n cycles of phase (firmware: n * S mm)
    wa = seg("basla")[0]
    wb = seg("fren")[1]
    x_w0, y_w0, yaw_w0 = X[wa - 1], Yy[wa - 1], YA[wa - 1]
    walk_dx = 1000 * (X[wb] - x_w0)
    walk_dy = 1000 * (Yy[wb] - y_w0)
    walk_dyaw = float(YA[wb] - yaw_w0)
    walk_T = (wb - wa + 1) * FRAME_S
    # heading-frame decomposition is not needed for small yaw; path length reported too
    da, db = seg("dongu")
    n_pass = (db - da + 1) // N_LOOP                  # full loop passes inside the D block
    pass_dx, pass_dy, pass_dyaw = [], [], []
    for m in range(n_pass):
        i0, i1 = da + m * N_LOOP - 1, da + (m + 1) * N_LOOP - 1
        pass_dx.append(1000 * (X[i1] - X[i0]))
        pass_dy.append(1000 * (Yy[i1] - Yy[i0]))
        pass_dyaw.append(float(YA[i1] - YA[i0]))
    if pass_dx:
        adv_mean, adv_source = float(np.mean(pass_dx)), "mean of full loop passes"
    else:                                             # --cycles < 2: no full pass inside the D block
        adv_mean, adv_source = walk_dx / args.cycles, "walk block (basla..fren) / cycles"
        pass_dx = [adv_mean]
        warn("no full loop pass in the D block (cycles %d): advance per cycle taken from the walk block" % args.cycles)
    speed = adv_mean / (N_LOOP * FRAME_S)

    # contact pattern over the loop (by phase index k)
    dsl = slice(da, db + 1)
    Kd = np.array([e["k"] for e in log[da:db + 1]])
    Cd = CT[dsl]
    duty = {leg: float(Cd[:, i].mean()) for i, leg in enumerate(LEGS)}
    nfeet = Cd.sum(axis=1)
    feet_hist = {str(n): float((nfeet == n).mean()) for n in range(5)}
    air_k = {}
    for i, leg in enumerate(LEGS):
        frac = np.array([Cd[Kd == k, i].mean() if (Kd == k).any() else 1.0 for k in range(N_LOOP)])
        air = np.where(frac < 0.5)[0]
        aset = set(air.tolist())
        runs = []                                   # circular runs of unloaded frames: (start k, length)
        for k0 in [int(k) for k in air if ((k - 1) % N_LOOP) not in aset]:
            n_run = 0
            while ((k0 + n_run) % N_LOOP) in aset and n_run < N_LOOP:
                n_run += 1
            runs.append((k0, n_run))
        runs.sort(key=lambda r: -r[1])
        if runs:                                    # longest run = the swing; the rest = brief unloading of a stance foot
            air_k[leg] = {"liftoff_k": [runs[0][0]], "liftoff_phase": [round(runs[0][0] / N_LOOP, 3)],
                          "swing_frames": runs[0][1], "swing_fraction": round(runs[0][1] / N_LOOP, 3),
                          "frames_in_air": int(len(air)),
                          "brief_unloading_runs_k_len": [list(r) for r in runs[1:]]}
        else:
            air_k[leg] = {"liftoff_k": [], "liftoff_phase": [], "swing_frames": 0, "swing_fraction": 0.0,
                          "frames_in_air": 0, "brief_unloading_runs_k_len": []}
    d_ = 1.0 - 5.0 / 6.0
    exp_lift = {"rl": 0.25 - d_, "fl": 0.25, "rr": 0.75 - d_, "fr": 0.75}
    order = sorted([leg for leg in LEGS if air_k[leg]["liftoff_k"]], key=lambda leg: air_k[leg]["liftoff_k"][0])

    max_roll, max_pitch = float(np.abs(RO).max()), float(np.abs(PI).max())
    i_mr, i_mp = int(np.abs(RO).argmax()), int(np.abs(PI).argmax())
    err = np.abs(QM - TG)
    checks = {
        "finite": finite,
        "no_tip_over": max_roll <= CRIT["roll_pitch_abs_max_deg"] and max_pitch <= CRIT["roll_pitch_abs_max_deg"],
        "body_stays_up": float(Z.min()) > 0.5 * BASE_HEIGHT,
        "net_forward": bool(pass_dx) and adv_mean >= CRIT["min_advance_per_cycle_mm"] and walk_dx > 0,
    }
    passed = all(checks.values())
    summary = {
        "cycles_commanded": args.cycles, "full_loop_passes_measured": n_pass,
        "advance_per_pass_mm": pass_dx, "advance_per_cycle_mean_mm": adv_mean, "advance_source": adv_source,
        "advance_per_cycle_std_mm": float(np.std(pass_dx)) if pass_dx else None,
        "speed_mean_mm_s": speed,
        "walk_block": {"frames": wb - wa + 1, "duration_s": walk_T, "dx_mm": walk_dx, "dy_mm": walk_dy, "dyaw_deg": walk_dyaw,
                       "dx_per_cycle_mm": walk_dx / args.cycles, "speed_mm_s": walk_dx / walk_T},
        "lateral_drift_per_pass_mm": pass_dy, "yaw_per_pass_deg": pass_dyaw,
        "yaw_per_cycle_mean_deg": float(np.mean(pass_dyaw)) if pass_dyaw else None,
        "total": {"dx_mm": 1000 * (X[-1] - float(p0[0])), "dy_mm": 1000 * (Yy[-1] - float(p0[1])), "dyaw_deg": float(YA[-1] - yw0),
                  "duration_s": len(log) * FRAME_S},
        "max_abs_roll_deg": max_roll, "max_abs_roll_at": {"t": log[i_mr]["t"], "phase": log[i_mr]["phase"], "k": log[i_mr]["k"]},
        "max_abs_pitch_deg": max_pitch, "max_abs_pitch_at": {"t": log[i_mp]["t"], "phase": log[i_mp]["phase"], "k": log[i_mp]["k"]},
        "loop_roll_range_deg": [float(RO[dsl].min()), float(RO[dsl].max())],
        "loop_pitch_range_deg": [float(PI[dsl].min()), float(PI[dsl].max())],
        "base_z_range_m": [float(Z.min()), float(Z.max())],
        "joint_tracking_err_max_deg": float(err.max()), "joint_tracking_err_rms_deg": float(np.sqrt((err ** 2).mean())),
        "joint_tracking_err_max_per_joint_deg": {j: float(err[:, i].max()) for i, j in enumerate(JOINTS)},
        "contact": {"duty_factor_loop": duty, "feet_on_ground_fraction_loop": feet_hist, "swing": air_k,
                    "swing_order_measured": order, "swing_order_firmware": ["rl", "fl", "rr", "fr"],
                    "liftoff_phase_firmware": exp_lift, "duty_factor_firmware": 5.0 / 6.0},
        "firmware_expectation": {"advance_per_cycle_mm": EXP_ADV_MM, "cycle_s": N_LOOP * FRAME_S, "speed_mm_s": EXP_SPEED,
                                 "step_left_mm": META.get("adim_sol_mm"), "step_right_mm": META.get("adim_sag_mm")},
        "ratio_advance_sim_over_firmware": adv_mean / EXP_ADV_MM if pass_dx else None,
    }
    result.update({"status": "ok", "pass": bool(passed), "checks": checks, "criteria": CRIT, "summary": summary,
                   "phases": phase_report, "start_after_settle": {"x": float(p0[0]), "y": float(p0[1]), "z": float(p0[2]),
                                                                    "roll": r0, "pitch": pt0, "yaw": yw0}})

    print("")
    print("  phase          frames   dx[mm]   dy[mm]  dyaw[deg]  roll[min,max]   pitch[min,max]  jerr[deg]")
    for name, v in phase_report.items():
        print("  %-13s %6d %8.1f %8.1f %9.2f  [%6.2f,%6.2f] [%6.2f,%6.2f] %7.2f" % (
            name, v["frames"], v["dx_mm"], v["dy_mm"], v["dyaw_deg"], v["roll_min_deg"], v["roll_max_deg"],
            v["pitch_min_deg"], v["pitch_max_deg"], v["joint_err_max_deg"]))
    print("  ----------------------------------------------------------------")
    print("  cycles commanded %d ; full loop passes measured %d" % (args.cycles, n_pass))
    print("  advance per pass [mm]      : %s" % [round(v, 2) for v in pass_dx])
    print("  advance per cycle (mean)   : %.2f mm   (firmware %.1f mm)  ratio %.3f" % (adv_mean, EXP_ADV_MM, adv_mean / EXP_ADV_MM))
    print("  mean speed                 : %.2f mm/s (firmware %.2f mm/s)" % (speed, EXP_SPEED))
    print("  walk block (basla..fren)   : dx %.1f mm (firmware %.0f), dy %.1f mm, dyaw %.2f deg, %.2f s" % (
        walk_dx, args.cycles * EXP_ADV_MM, walk_dy, walk_dyaw, walk_T))
    print("  lateral drift per pass [mm]: %s" % [round(v, 2) for v in pass_dy])
    print("  yaw per pass [deg]         : %s" % [round(v, 2) for v in pass_dyaw])
    print("  max |roll| %.2f deg at t=%.2f (%s k=%d) ; max |pitch| %.2f deg at t=%.2f (%s k=%d)" % (
        max_roll, log[i_mr]["t"], log[i_mr]["phase"], log[i_mr]["k"], max_pitch, log[i_mp]["t"], log[i_mp]["phase"], log[i_mp]["k"]))
    print("  loop roll range %s ; loop pitch range %s deg" % (
        [round(v, 2) for v in summary["loop_roll_range_deg"]], [round(v, 2) for v in summary["loop_pitch_range_deg"]]))
    print("  base z range %s m" % [round(v, 4) for v in summary["base_z_range_m"]])
    print("  joint tracking error: max %.2f deg, rms %.2f deg" % (err.max(), summary["joint_tracking_err_rms_deg"]))
    print("  duty factor (loop) %s (firmware 0.833)" % {k: round(v, 3) for k, v in duty.items()})
    print("  feet on ground (loop, fraction of frames) %s" % {k: round(v, 3) for k, v in feet_hist.items()})
    print("  swing order measured %s (firmware rl, fl, rr, fr)" % order)
    print("  swing liftoff phase %s (firmware %s) ; swing fraction %s (firmware 0.167)" % (
        {leg: air_k[leg]["liftoff_phase"] for leg in LEGS}, {k: round(v, 3) for k, v in exp_lift.items()},
        {leg: air_k[leg]["swing_fraction"] for leg in LEGS}))
    print("  brief unloading of stance feet (k, frames): %s" % {leg: air_k[leg]["brief_unloading_runs_k_len"] for leg in LEGS})
    for name, ok in checks.items():
        print("  check %-16s %s" % (name, "PASS" if ok else "FAIL"))
    print("  RESULT: %s" % ("PASS - robot walks forward without tipping (%.1f mm/cycle, %.1f mm/s; firmware %.0f mm/cycle, %.1f mm/s)" % (
        adv_mean, speed, EXP_ADV_MM, EXP_SPEED) if passed else "FAIL - see checks above"))
    exit_code = 0 if passed else 1

    result["parameters"] = {
        "usd": USD_PATH, "gait_csv": GAIT_PATH, "gait_header": GAIT_HEAD, "gait_meta": META, "cycles": args.cycles,
        "frame_s": FRAME_S, "physics_dt_s": physics_dt, "substeps_per_frame": sub, "settle_s": args.settle,
        "kp_Nm_per_rad": args.kp, "kv_Nms_per_rad": args.kv, "effort_Nm": args.effort, "armature_kgm2": args.armature,
        "mu_static": args.mu_static, "mu_dynamic": args.mu_dynamic, "headless": HEADLESS, "finish_played": not args.no_finish,
        "dof_order": dof_names, "joint_columns": JOINTS, "stand_deg": STAND_DEG,
        "friction_bound_prims": bound, "foot_collider_materials": foot_colliders, "contact_min_force_N": CONTACT_MIN_N,
    }
    result["log_columns"] = "see %s.csv (50 Hz)" % OUT_BASE

    # CSV log
    with open(OUT_BASE + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "phase", "k", "cycle_pass", "base_x_m", "base_y_m", "base_z_m", "roll_deg", "pitch_deg", "yaw_deg"]
                   + ["tgt_%s_deg" % j for j in JOINTS] + ["q_%s_deg" % j for j in JOINTS]
                   + ["contact_%s" % leg for leg in LEGS] + ["force_%s_N" % leg for leg in LEGS])
        for e, yw in zip(log, YA):
            w.writerow([e["t"], e["phase"], e["k"], e["cycle"], "%.6f" % e["x"], "%.6f" % e["y"], "%.6f" % e["z"],
                        "%.4f" % e["roll"], "%.4f" % e["pitch"], "%.4f" % yw]
                       + ["%.4f" % v for v in e["tgt"]] + ["%.4f" % v for v in e["q"]]
                       + e["contact"] + ["%.3f" % v for v in e["force"]])
    print("%s wrote %s.csv (%d rows)" % (T, OUT_BASE, len(log)))
    result["warnings"] = warnings_list
    with open(OUT_BASE + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print("%s wrote %s.json" % (T, OUT_BASE))
    sys.stdout.flush()

    # ---------------------------------------------------------------- GUI: repeat until the window is closed
    if args.gui:
        print("%s --gui: repeating the walk in real time; close the window to exit" % T)
        sys.stdout.flush()
        while simulation_app.is_running():
            spawn()
            if play(record=False, realtime=True) is False:
                break
except Exception as exc:
    print("%s EXCEPTION:" % T)
    traceback.print_exc()
    print("  RESULT: FAIL - exception %s: %s" % (type(exc).__name__, exc))
    result.update({"status": "exception", "pass": False, "error": "%s: %s" % (type(exc).__name__, exc),
                   "traceback": traceback.format_exc()})
    exit_code = 1
finally:
    if result.get("status") != "ok":
        result["warnings"] = warnings_list
        try:
            with open(OUT_BASE + ".json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, default=str)
            print("%s wrote %s.json" % (T, OUT_BASE))
        except Exception:
            traceback.print_exc()
    print("%s closing SimulationApp (exit code %d)" % (T, exit_code))
    sys.stdout.flush()
    simulation_app.close()
sys.exit(exit_code)
