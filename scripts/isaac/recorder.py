"""Optional viewport recorder for the Isaac Sim scripts (used only with --record <folder>).

Physics is NOT stepped by the recorder: the caller runs its physics substeps with render=False and then
calls grab(), which renders once (world.render()) and asks the viewport for a PNG. One grab per 20 ms gait
frame -> frame_%05d.png ; frames.csv maps the frame number to the simulated time.
Visual helpers (ground marks, tint, beam) author prims WITHOUT collision, so sensors (PhysX raycasts) and
contacts are unchanged. Call them before world.reset().
"""
import math
import os


def parse_cam(text):
    """'ex,ey,ez,tx,ty,tz' -> (eye, target) or None."""
    if not text:
        return None
    v = [float(x) for x in text.replace(";", ",").split(",")]
    if len(v) != 6:
        raise ValueError("--cam needs 6 numbers: ex,ey,ez,tx,ty,tz")
    return v[:3], v[3:]


class Recorder:
    def __init__(self, folder, cam=None):
        self.folder = os.path.abspath(folder)
        os.makedirs(self.folder, exist_ok=True)
        self.cam = parse_cam(cam) if isinstance(cam, str) or cam is None else cam
        self.n = 0
        self._vp = None
        self._log = open(os.path.join(self.folder, "frames.csv"), "w", encoding="utf-8")
        self._log.write("frame,t_s,tag\n")

    # ---------------------------------------------------------------- visual-only scene helpers (before reset)
    @staticmethod
    def _color(gprim, rgb):
        from pxr import Gf
        gprim.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])

    def ground_marks(self, stage, x0, x1, z=0.0, step=0.05, half_w=0.45, rgb=(0.12, 0.12, 0.12)):
        """Thin dark lines across the walking direction every `step` m (no collision)."""
        from pxr import Gf, UsdGeom
        UsdGeom.Xform.Define(stage, "/World/rec_marks")
        n = int(round((x1 - x0) / step))
        for i in range(n + 1):
            x = x0 + i * step
            c = UsdGeom.Cube.Define(stage, "/World/rec_marks/m%03d" % i)
            c.CreateSizeAttr(1.0)
            xf = UsdGeom.XformCommonAPI(c.GetPrim())
            xf.SetTranslate(Gf.Vec3d(x, 0.0, z))
            thick = 0.006 if abs(round(x / 0.1) * 0.1 - x) < 1e-6 else 0.002
            xf.SetScale(Gf.Vec3f(thick, 2.0 * half_w, 0.001))
            self._color(c, rgb)

    def tint(self, stage, prim_path, rgb):
        from pxr import UsdGeom
        self._color(UsdGeom.Gprim(stage.GetPrimAtPath(prim_path)), rgb)

    def beam(self, stage, link_path, pitch_deg, length, rgb=(1.0, 0.1, 0.1)):
        """Visual-only line along the ToF ray (x forward, pitched down), child of the sensor link."""
        from pxr import Gf, UsdGeom
        c = UsdGeom.Cube.Define(stage, link_path + "/rec_beam")
        c.CreateSizeAttr(1.0)
        a = math.radians(pitch_deg)
        xf = UsdGeom.XformCommonAPI(c.GetPrim())
        xf.SetTranslate(Gf.Vec3d(0.5 * length * math.cos(a), 0.0, -0.5 * length * math.sin(a)))
        xf.SetRotate(Gf.Vec3f(0.0, pitch_deg, 0.0))
        xf.SetScale(Gf.Vec3f(length, 0.003, 0.003))
        self._color(c, rgb)

    # ---------------------------------------------------------------- camera / capture
    def set_camera(self, eye=None, target=None):
        from isaacsim.core.utils.viewports import set_camera_view
        if eye is None:
            if self.cam is None:
                return
            eye, target = self.cam
        set_camera_view(eye=list(eye), target=list(target))

    def warmup(self, world, n=60):
        for _ in range(n):
            world.render()

    def grab(self, world, t=0.0, tag=""):
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        if self._vp is None:
            self._vp = get_active_viewport()
        world.render()
        capture_viewport_to_file(self._vp, os.path.join(self.folder, "frame_%05d.png" % self.n))
        self._log.write("%d,%.4f,%s\n" % (self.n, t, tag))
        self.n += 1

    def orbit(self, world, center, radius, height, n, deg0=-60.0, deg_span=120.0, tag="orbit"):
        """n frames with the camera moving on an arc around `center` (physics not stepped)."""
        for i in range(n):
            a = math.radians(deg0 + deg_span * i / max(1, n - 1))
            self.set_camera([center[0] + radius * math.cos(a), center[1] + radius * math.sin(a), height], center)
            self.grab(world, 0.0, tag)

    def finish(self, world, n=30):
        for _ in range(n):
            world.render()
        self._log.close()
        print("[recorder] %d frames requested in %s" % (self.n, self.folder), flush=True)
