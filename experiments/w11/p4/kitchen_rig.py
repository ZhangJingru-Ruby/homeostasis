"""W11 Phase IV WP1/WP2: PrplLab3D kitchen render rig (replay + sensing configurations).

REPLAY semantics (labelled everywhere): the scene is set to a recorded/declared world state at a capture timestamp
(robot base + arm, household objects, resident proxy) and rendered. Robot motion between viewpoints is NOT executed by a
controller here; its cost is computed from declared kinematics (obs_configs.py). The resident proxy is the frozen G0.7
humanoid (visual only, not in KinDER's collision set) -> no collision/safety claim.

Cameras:
  onboard  base + wrist RGB-D at KinDER's own mounts (`simulator_camera_specs`, used only to place the virtual sensor);
           the robot-side K, T come from FK on whitelisted proprioception (`prpl_fk_cameras`, checked against the mount spec).
  external DECLARED fixed RGB-D (deployment infrastructure assumption): pose + intrinsics are a declared calibration,
           NOT simulator truth about the household; separate from the third-person visualisation camera.
Segmentation is EVALUATOR-ONLY (pixel counts per named body for geometric visibility); never passed to an observer.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W11 = HERE.parent
for _p in (W11.parents[1] / "src", W11 / "p2", W11 / "g0", W11 / "g1", W11 / "p3", W11 / "p3" / "hdvideo", W11 / "a4",
           W11 / "a5", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ARM_HOME = [0.0, -0.35, -math.pi, -2.5, 0.0, -0.87, math.pi / 2]      # PrplLab3D initial_joints (config)
HIDDEN = [6.0, -6.0, -3.0]                                             # off-scene parking for absent bodies


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """cam_to_world 4x4 in the A4/A5 convention (PyBullet camera: -Z forward, +Y up, +X right)."""
    e, t = np.asarray(eye, float), np.asarray(target, float)
    f = t - e
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, u, -f, e
    return T


def prpl_robot_fields(space) -> tuple[int, ...]:
    """ENV-SPECIFIC state encoding (D6): PrplLab3D-oN public vector = robot, prpl_lab, cube0..cube{N-1}. Verifies the
    schema by name (robot and cube feature tuples must equal the W09-pinned schema; prpl_lab has the shelf's pose
    schema) and returns the ten whitelisted robot indices. Nothing else is read."""
    from homeostasis.adapters.kinder_proprioception import EXPECTED_SCHEMA, ROBOT_FIELDS
    names = [o.name for o in space.constant_objects]
    n = len(names) - 2
    if n < 1 or names != ["robot", "prpl_lab"] + [f"cube{i}" for i in range(n)]:
        raise ValueError(f"unexpected PrplLab3D object ordering {names}")
    idx, k = {}, 0
    for o in space.constant_objects:
        feats = tuple(space.type_features[o.type])
        want = EXPECTED_SCHEMA["shelf" if o.name == "prpl_lab" else ("cube0" if o.name.startswith("cube") else o.name)]
        if feats != want:
            raise ValueError(f"unexpected PrplLab3D {o.name} feature schema")
        for f in feats:
            idx[(o.name, f)] = k
            k += 1
    return tuple(idx[("robot", f)] for f in ROBOT_FIELDS)


def prpl_fk_cameras(obs, space) -> dict:
    """Robot-side camera K, T from FK on the ten whitelisted proprioception fields (same PinnedRobotKinematics and
    mount constants as W09/T3-sg; the PrplLab3D config declares identical mounts)."""
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, SimulatedProprioception
    from homeostasis.adapters.kinder_rgbd import calibration_to_matrices
    if not hasattr(prpl_fk_cameras, "_k"):
        prpl_fk_cameras._k = PinnedRobotKinematics()
    v = [float(np.asarray(obs)[i]) for i in prpl_robot_fields(space)]
    v[2] = max(-math.pi, min(math.pi, v[2]))        # float32 vector: yaw = pi can round just above pi
    st = SimulatedProprioception(*v[:3], tuple(v[3:]))
    return {c.camera_id: calibration_to_matrices(c) for c in prpl_fk_cameras._k.camera_calibration(st)}


def intrinsics(fov_deg: float, w: int, h: int) -> np.ndarray:
    f = h / (2 * math.tan(math.radians(fov_deg) / 2))
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


class KitchenScene:
    """PrplLab3D-o<n> scene for replay renders. Wraps hh2.prpl_env.PrplWorld (same env factory, same proxy)."""

    def __init__(self, binding, objects: list[str], seed: int = 100, egl: bool = True) -> None:
        if not hasattr(prpl_fk_cameras, "_k"):       # FK client BEFORE the EGL patch (a 2nd EGL client breaks the
            from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics   # first client's visuals)
            prpl_fk_cameras._k = PinnedRobotKinematics()
        if egl:
            import render as hdr
            hdr.enable_egl()
        from hh2.prpl_env import PrplWorld
        self.b, self.objects = binding, list(objects)
        self.w = PrplWorld(binding, objects, seed)
        self.inner, self.cid = self.w.inner, self.w.cid
        self.extra_bodies: dict[str, int] = {}
        self.set_proxy(None)

    # ------------------------------------------------------------------ state (replay)
    def set_robot(self, base_xyyaw, joints=None, finger: float = 0.0) -> None:
        from pybullet_helpers.geometry import SE2Pose
        self.inner._grasped_object = None
        self.inner._grasped_object_transform = None
        self.inner._set_robot_and_held_object(SE2Pose(*base_xyyaw), list(joints or ARM_HOME), finger)

    def set_object(self, obj: str, xyz, quat=(0.0, 0.0, 0.0, 1.0)) -> None:
        import pybullet as p
        bid = self.inner._cubes[self.w.cube_of[obj]]
        p.resetBasePositionAndOrientation(bid, list(map(float, xyz)), list(quat), physicsClientId=self.cid)

    def set_proxy(self, xyyaw) -> None:
        """xyyaw None = resident not in the kitchen (proxy parked off-scene)."""
        import pybullet as p
        if xyyaw is None:
            p.resetBasePositionAndOrientation(self.w.proxy.body, HIDDEN, [0, 0, 0, 1], physicsClientId=self.cid)
        else:
            self.w.place_proxy_xy(*xyyaw)

    def add_box(self, name: str, center, half, rgba=(0.75, 0.72, 0.66, 1.0)) -> int:
        """Render-only box (e.g. island candidate). Not added to KinDER's collision set: visibility study only."""
        import pybullet as p
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half), rgbaColor=list(rgba), physicsClientId=self.cid)
        bid = p.createMultiBody(0, -1, vis, list(center), physicsClientId=self.cid)
        self.extra_bodies[name] = bid
        return bid

    # ------------------------------------------------------------------ cameras
    def eval_bodies(self) -> dict:
        return {"resident": self.w.proxy.body, **{o: self.inner._cubes[c] for o, c in self.w.cube_of.items()},
                **self.extra_bodies}

    def _render(self, pos, quat, w, h, fov):
        from homeostasis.adapters.kinder_rgbd import render_camera_rgbd
        return render_camera_rgbd(self.cid, pos, quat, w, h, fov, segmentation=True)

    def _pix(self, seg) -> dict:
        ids = seg & ((1 << 24) - 1)
        return {n: int((ids == b).sum()) for n, b in self.eval_bodies().items()}

    def onboard_views(self, tag: str) -> list[dict]:
        """Robot base + wrist RGB-D. K, T from FK on proprioception (robot-side); segmentation counts EVALUATOR-ONLY."""
        import prpl_audit as pa
        from homeostasis.adapters.kinder_rgbd import simulator_camera_specs
        obs = pa.obs_now(self.w.env)
        cams = prpl_fk_cameras(obs, self.w.env.observation_space)
        out = []
        for cam, s in simulator_camera_specs(self.inner).items():
            rgb, depth, seg = self._render(s["position"], s["quat_xyzw"], s["width"], s["height"], s["fov"])
            K, T = cams[cam]
            out.append({"view": f"{tag}_{cam}", "kind": "onboard", "rgb": rgb, "depth": depth.astype(float), "K": K,
                        "T": T, "_eval_pixels": self._pix(seg), "_eval_T_spec": s})
        return out

    def external_view(self, name: str, ext: dict) -> dict:
        """Declared fixed external RGB-D: ext = {eye, target, fov, w, h}."""
        from scipy.spatial.transform import Rotation
        T = look_at(ext["eye"], ext["target"])
        w, h = int(ext.get("w", 640)), int(ext.get("h", 360))
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        rgb, depth, seg = self._render(T[:3, 3], q, w, h, float(ext["fov"]))
        return {"view": f"ext-{name}", "kind": "external", "rgb": rgb, "depth": depth.astype(float),
                "K": intrinsics(float(ext["fov"]), w, h), "T": T, "_eval_pixels": self._pix(seg)}

    def overview(self, cam_cfg: dict, w: int = 1280, h: int = 720):
        import render as hdr
        return hdr.cam(self.cid, cam_cfg, w, h)

    def close(self) -> None:
        self.w.close()
