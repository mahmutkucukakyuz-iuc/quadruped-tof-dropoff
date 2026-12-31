#!/usr/bin/env python3
"""Isaac Sim 5.1.0 standalone: convert urdf/quadruped.urdf to usd/quadruped.usd.

Run (Windows, pip-installed isaacsim in a venv):
    python scripts/isaac/import_urdf.py
    python scripts/isaac/import_urdf.py --gui     (keep a window, optional)

Import settings:
    moveable base (fix_base = False), merge_fixed_joints = False (foot links stay separate prims),
    self_collision = False, collision_from_visuals = False, density = 0 (URDF masses are used),
    position drive on the 8 revolute joints: 20 N*m/rad stiffness, 0.5 N*m*s/rad damping.

UNITS (important):
    USD (UsdPhysics.DriveAPI "angular") stores revolute drive gains PER DEGREE:
        stiffness [N*m/deg]   = 20  * pi/180 = 0.349066
        damping   [N*m*s/deg] = 0.5 * pi/180 = 0.00872665
    Whether the importer's ImportConfig.default_drive_strength / UrdfJoint.drive.strength are converted
    rad -> deg internally is NOT stated in the 5.1 docs (the docs tutorial uses 1047.19751 = 60000*pi/180
    without a unit comment). Therefore this script does NOT rely on the importer for the gains:
    after the import it opens the written USD, prints what the importer authored and then authors
    the per-degree values above on every revolute joint. The result is independent of importer behaviour.
    drop_test.py additionally reads the gains back through the physics tensor API (per radian) and
    warns on a 57.3x mismatch.

API sources (Isaac Sim 5.1.0 docs / repo):
    SimulationApp, enable_extension : python_scripting/manual_standalone_python.html
    URDFCreateImportConfig, URDFParseAndImportFile(urdf_path, import_config, dest_path,
        get_articulation_root), ImportConfig fields:
        py/source/extensions/isaacsim.asset.importer.urdf/docs/index.html and
        standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py (tag v5.1.0)
    USD authoring (UsdPhysics.DriveAPI etc.) is plain OpenUSD / UsdPhysics.
"""
import argparse
import math
import os
import sys
import traceback

DEFAULT_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser(description="URDF -> USD for the 8-DOF quadruped (Isaac Sim 5.1)")
ap.add_argument("--pkg", default=DEFAULT_PKG, help="package root (ASCII path, no spaces)")
ap.add_argument("--urdf", default=None, help="default: <pkg>/urdf/quadruped.urdf")
ap.add_argument("--usd", default=None, help="default: <pkg>/usd/quadruped.usd")
ap.add_argument("--stiffness", type=float, default=20.0, help="position drive stiffness [N*m/rad]")
ap.add_argument("--damping", type=float, default=0.5, help="position drive damping [N*m*s/rad]")
ap.add_argument("--max-force", type=float, default=3.9, help="drive max torque [N*m] (URDF effort)")
ap.add_argument("--gui", action="store_true", help="open a window (default: headless)")
ap.add_argument("--headless", action="store_true", help="accepted for symmetry; headless is the default")
args = ap.parse_args()

URDF_PATH = os.path.abspath(args.urdf or os.path.join(args.pkg, "urdf", "quadruped.urdf"))
USD_PATH = os.path.abspath(args.usd or os.path.join(args.pkg, "usd", "quadruped.usd"))
K_RAD, D_RAD = args.stiffness, args.damping
K_DEG, D_DEG = K_RAD * math.pi / 180.0, D_RAD * math.pi / 180.0

LEGS = ("fl", "fr", "rl", "rr")
JOINTS = ["%s_%s_joint" % (leg, j) for leg in LEGS for j in ("shoulder", "knee")]
FEET = ["%s_foot" % leg for leg in LEGS]

print("[import_urdf] URDF : %s" % URDF_PATH)
print("[import_urdf] USD  : %s" % USD_PATH)
print("[import_urdf] gains: %.3f N*m/rad = %.6f N*m/deg ; %.3f N*m*s/rad = %.8f N*m*s/deg" % (K_RAD, K_DEG, D_RAD, D_DEG))
if not os.path.isfile(URDF_PATH):
    print("[import_urdf] ERROR: URDF not found. Copy the package to %s first." % args.pkg)
    sys.exit(2)
os.makedirs(os.path.dirname(USD_PATH), exist_ok=True)

print("[import_urdf] step 1/5: starting SimulationApp (first start can take minutes: shader/extension cache)")
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui, "extra_args": ["--/app/vulkan=false"]})  # Vulkan backend crashes on driver 621.47; RTX runs on Direct3D 12

exit_code = 1
try:
    # Omniverse-level imports must come after SimulationApp is created.
    import omni.kit.commands
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Usd, UsdGeom, UsdPhysics

    print("[import_urdf] step 2/5: enabling isaacsim.asset.importer.urdf")
    enable_extension("isaacsim.asset.importer.urdf")
    simulation_app.update()

    print("[import_urdf] step 3/5: building ImportConfig")
    status, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    print("  URDFCreateImportConfig status=%s type=%s" % (status, type(cfg).__name__))

    def set_cfg(name, value):
        """Attribute assignment is what the official 5.1 example uses; set_<name>() is the documented setter."""
        try:
            setattr(cfg, name, value)
            print("  cfg.%s = %r" % (name, value))
            return True
        except Exception as e1:
            try:
                getattr(cfg, "set_" + name)(value)
                print("  cfg.set_%s(%r)" % (name, value))
                return True
            except Exception as e2:
                print("  WARNING: could not set %s (%s / %s)" % (name, e1, e2))
                return False

    set_cfg("merge_fixed_joints", False)      # keep *_foot (and sensor frame) links as separate prims
    set_cfg("fix_base", False)                # moveable (floating) base
    set_cfg("self_collision", False)          # thigh/shank boxes overlap by design in the SIT pose
    set_cfg("collision_from_visuals", False)  # URDF already has primitive colliders
    set_cfg("convex_decomp", False)
    set_cfg("import_inertia_tensor", True)    # use the URDF inertia tensors
    set_cfg("density", 0.0)                   # 0 = do not override: every link has a mass
    set_cfg("distance_scale", 1.0)            # stage in meters
    set_cfg("make_default_prim", True)
    set_cfg("create_physics_scene", False)    # drop_test.py / add_sensors.py create their own scene
    # Default gains: the unit expected here is not documented (see module docstring). The per-degree
    # value is passed as best guess; the USD is corrected after the import in any case.
    set_cfg("default_drive_strength", K_DEG)
    set_cfg("default_position_drive_damping", D_DEG)
    try:
        # UNVERIFIED: enum module path/name not found in the 5.1 docs pages that were checked
        # (default_drive_type is documented only as "takes an int").
        # Alternative: skip it; the post-import step below applies UsdPhysics.DriveAPI itself.
        from isaacsim.asset.importer.urdf import _urdf
        set_cfg("default_drive_type", _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION)
    except Exception as e:
        print("  NOTE: default_drive_type left at importer default (%s)" % e)

    print("[import_urdf] step 4/5: URDFParseAndImportFile -> %s" % USD_PATH)
    # Alternative (two-step, allows per-joint edits before import; kwarg 'urdf_robot' is UNVERIFIED):
    #   status, robot = omni.kit.commands.execute("URDFParseFile", urdf_path=URDF_PATH, import_config=cfg)
    #   robot.joints[name].drive.strength = ...; robot.joints[name].drive.damping = ...
    #   omni.kit.commands.execute("URDFImportRobot", urdf_path=URDF_PATH, urdf_robot=robot,
    #                             import_config=cfg, dest_path=USD_PATH)
    status, prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=URDF_PATH,
        import_config=cfg,
        dest_path=USD_PATH,
        get_articulation_root=True,
    )
    simulation_app.update()
    print("  status=%s returned prim path=%r" % (status, prim_path))
    if not os.path.isfile(USD_PATH):
        raise RuntimeError("importer did not write %s (status=%s)" % (USD_PATH, status))
    print("  USD written, %.1f kB (a 'configuration' folder with sub-layers may sit next to it)" % (os.path.getsize(USD_PATH) / 1e3))

    print("[import_urdf] step 5/5: verifying the USD and authoring per-degree drive gains")
    stage = Usd.Stage.Open(USD_PATH)
    if stage is None:
        raise RuntimeError("cannot open %s" % USD_PATH)
    print("  defaultPrim=%s  metersPerUnit=%s  upAxis=%s" % (
        stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None,
        UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)))

    art_roots, bodies, rev_joints, fixed_joints = [], {}, {}, []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_roots.append(prim)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = prim
        if prim.IsA(UsdPhysics.RevoluteJoint):
            rev_joints[prim.GetName()] = prim
        elif prim.IsA(UsdPhysics.FixedJoint):
            fixed_joints.append(prim)

    problems = []
    print("  articulation root(s): %s" % [str(p.GetPath()) for p in art_roots])
    if len(art_roots) != 1:
        problems.append("expected exactly 1 ArticulationRootAPI prim, found %d" % len(art_roots))
    for root in art_roots:
        # UNVERIFIED attribute name (PhysxArticulationAPI, written from memory, not checked in the docs).
        attr = root.GetAttribute("physxArticulation:enabledSelfCollisions")
        if attr and attr.IsValid():
            val = attr.Get()
            print("  %s physxArticulation:enabledSelfCollisions = %s" % (root.GetPath(), val))
            if val:
                attr.Set(False)
                print("    -> set to False")
        else:
            print("  %s: self-collision attribute not found -> COULD NOT CONFIRM that self-collision is off "
                  "(check 'Self Collisions' on the articulation root in the GUI)" % root.GetPath())
    print("  rigid bodies (%d): %s" % (len(bodies), sorted(bodies)))
    total_mass = 0.0
    for name, prim in sorted(bodies.items()):
        m = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
        total_mass += m or 0.0
    print("  total authored mass: %.4f kg (URDF: 1.850 kg)" % total_mass)
    if abs(total_mass - 1.850) > 0.01:
        problems.append("total mass %.4f kg differs from 1.850 kg" % total_mass)
    missing_feet = [f for f in FEET if f not in bodies]
    if missing_feet:
        problems.append("foot links missing as rigid bodies (merged?): %s -> contact sensors must go on *_lower_leg" % missing_feet)
    else:
        print("  foot links kept as separate rigid bodies: OK")
    if "base_link" not in bodies:
        problems.append("base_link rigid body not found")
    print("  fixed joints: %s" % [p.GetName() for p in fixed_joints])
    for p in fixed_joints:
        # a fixed joint with an empty body0 or body1 relationship pins the robot to the world
        b0 = UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
        b1 = UsdPhysics.Joint(p).GetBody1Rel().GetTargets()
        if not b0 or not b1:
            problems.append("fixed joint %s is attached to the world (fix_base seems ON)" % p.GetPath())

    missing_joints = [j for j in JOINTS if j not in rev_joints]
    if missing_joints:
        problems.append("revolute joints missing: %s" % missing_joints)
    print("  %-20s %-34s %-34s %s" % ("joint", "importer (stiff, damp, maxF)", "authored now (per degree)", "limits [deg]"))
    for name in JOINTS:
        prim = rev_joints.get(name)
        if prim is None:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or not prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            before = (None, None, None)
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        else:
            before = (drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get(), drive.GetMaxForceAttr().Get())
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(K_DEG))
        drive.CreateDampingAttr().Set(float(D_DEG))
        drive.CreateMaxForceAttr().Set(float(args.max_force))   # torque, N*m (not angle dependent)
        rj = UsdPhysics.RevoluteJoint(prim)
        lim = (rj.GetLowerLimitAttr().Get(), rj.GetUpperLimitAttr().Get())
        print("  %-20s %-34s %-34s %s" % (name, str(before), "(%.6f, %.8f, %.2f)" % (K_DEG, D_DEG, args.max_force), str(lim)))
        if before[0] is not None and before[0] > 0:
            ratio = before[0] / K_DEG
            if abs(ratio - 1.0) > 0.02:
                print("    note: importer stiffness / expected = %.3f (57.296 would mean a rad/deg mix-up)" % ratio)
    stage.GetRootLayer().Save()
    print("  saved root layer: %s" % stage.GetRootLayer().realPath)

    if problems:
        print("[import_urdf] RESULT: FINISHED WITH %d PROBLEM(S):" % len(problems))
        for p in problems:
            print("   - " + p)
        exit_code = 1
    else:
        print("[import_urdf] RESULT: OK -> %s" % USD_PATH)
        exit_code = 0
except Exception:
    print("[import_urdf] EXCEPTION:")
    traceback.print_exc()
    exit_code = 1
finally:
    print("[import_urdf] closing SimulationApp (exit code %d)" % exit_code)
    sys.stdout.flush()
    simulation_app.close()
sys.exit(exit_code)
