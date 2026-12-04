"""W11 Phase IV WP2: sensor-derived observation + reconstructed planning for hh2 on KinDER PrplLab3D (tier T3-prpl-sg).

Shared mechanisms (hh2.perception_core, D6): A5 humans over declared zone volumes; A4 depth instances + time-based identity
continuity seeded at the declared public S0 (lookalikes -> ambiguity sets); positive-evidence absence; sensed placement.
PrplLab3D-specific (this module): the rig and its calibration, the state encoding, the planning-state encoder.
  observation   mode "external" = declared fixed external RGB-D ("corner": pantry-side wall, 1.95 m; WP1 O3), or
                "combined" = external + the robot's own base + wrist RGB-D at its declared park pose P_back (WP1 O4).
                The robot PARKS at P_back between MOVEs (real env motion via household.robot.goto).
  local look    before a MOVE: wrist + base RGB-D from P_back (the park pose doubles as the declared local-look pose;
                WP2 fit test: 1.0-1.7 mm / 0.0 deg with the resident absent); the target instance within 0.15 m of
                its sensed position is fitted (W09 fit_cube on its own masks). Not found -> refusal (no fallback).
  calibration   DECLARED empty-scene background per view, captured once before the episode with every movable object
                removed and the resident proxy away, robot at P_back (as T3-sg; a privileged setup step, listed).
Planning (build_prpl_planning_obs): vector built from NaN --
  robot.*        the ten whitelisted proprioception fields + finger/grasp fields of the robot (robot's own state)
  prpl_lab.pose  declared fixture prior (env config lab_pose)
  cube model     declared (config block_half_extents, cuboid type, grasp_active 0)
  target pose    local-look fit (+ declared support height)
  non-target     detected now -> fitted from the current views; NOT detected ->
                   occupancy "exclude" (legacy unknown-as-absent: parked outside the room; may omit a real obstacle)
                   occupancy "conservative" (P4 candidate): last-known perceived pose kept as an obstacle while younger
                   than occ_s; REFUSE if an unknown-state object's last-known placement is the MOVE destination
Remaining privileged inputs (listed): background calibration, S0 identity seed, declared geometry/model/camera mounts,
evaluator-side strict MOVE scoring on simulator truth. Not read: segmentation (evaluator shadow only), body ids,
simulator object poses, world.slot / held, resident private state.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .perception_core import PerceptionCore, declared_zone_volumes
from .prpl_env import PrplCounterWorld
from .sensor import OFF_POSE, instance_points

TIER = ("T3-prpl-sg (PrplLab3D; A5 humans + A4 depth instances on declared external RGB-D [+ robot base/wrist at the "
        "park pose]; identity seeded at declared S0; planning reconstructed from perception + declared priors)")
EXT_CORNER = {"eye": (-0.12, 1.05, 1.95), "target": (0.30, 1.60, 0.83), "fov": 60, "w": 640, "h": 360}   # = WP1 O3
P_BACK = ((0.30, 0.20, math.pi / 2), (0.0, -0.35, -math.pi, -1.3, 0.0, -0.87, math.pi / 2))             # = WP1 O0
GATE_M = 0.15
NEAR_M, MARGIN_M = 0.06, 0.05      # repair 1 (2026-12-04): nearest-neighbour association with a margin test


# ------------------------------------------------------------------ env-specific state encoding (PrplLab3D-oN)
def prpl_robot_fields(space) -> tuple[int, ...]:
    """Public vector = robot, prpl_lab, cube0..cube{N-1}; schema verified by name; returns the ten whitelisted robot
    indices (base x, y, yaw + 7 joints)."""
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
    """Robot-side camera K, T by FK on the whitelisted proprioception (PinnedRobotKinematics; same mounts as KinDER)."""
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, SimulatedProprioception
    from homeostasis.adapters.kinder_rgbd import calibration_to_matrices
    if not hasattr(prpl_fk_cameras, "_k"):
        prpl_fk_cameras._k = PinnedRobotKinematics()
    v = [float(np.asarray(obs)[i]) for i in prpl_robot_fields(space)]
    v[2] = max(-math.pi, min(math.pi, v[2]))          # float32 vector: yaw = pi can round just above pi
    st = SimulatedProprioception(*v[:3], tuple(v[3:]))
    return {c.camera_id: calibration_to_matrices(c) for c in prpl_fk_cameras._k.camera_calibration(st)}


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    e, t = np.asarray(eye, float), np.asarray(target, float)
    f = (t - e) / np.linalg.norm(t - e)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, u, -f, e
    return T


def intrinsics(fov_deg: float, w: int, h: int) -> np.ndarray:
    f = h / (2 * math.tan(math.radians(fov_deg) / 2))
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------ observer
class PrplSensorObserver:
    tier = TIER

    def __init__(self, world, s0: dict, mode: str = "combined", ext: dict = EXT_CORNER, cont_s: float = 90.0) -> None:
        from household.robot import StepCounter
        assert mode in ("external", "combined")
        if not hasattr(prpl_fk_cameras, "_k"):
            from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
            prpl_fk_cameras._k = PinnedRobotKinematics()
        self.w, self.b, self.mode, self.ext = world, world.b, mode, dict(ext)
        self.counter = StepCounter()
        self.motion: list[dict] = []
        self.park()
        self.bg = self._calibrate()
        zones = declared_zone_volumes(self.b, [self.b.roles["workspace_zone"]])
        self.core = PerceptionCore(self.b, s0, zones, self.bg, TIER, cont_s=cont_s)
        self.last: dict = {}
        self.views_last: list[dict] = []
        self.eval: list[dict] = []
        self.last_known: dict = {o: {"placement": pl, "t": 0.0, "xyz": list(self.b.resting_pose(pl, s)[:3])}
                                 for o, (pl, s) in s0.items()}

    # ---- robot motion (real env steps)
    def park(self, tag: str = "park") -> dict:
        from household.robot import goto, robot_config
        w = self.w
        base, arm = P_BACK
        cur = robot_config(w.inner)
        t0, n0 = time.time(), self.counter.n
        w.obs, r1 = goto(w.env, self.counter, base, cur["arm"], None)       # base first (arm as is) ...
        w.obs, r2 = goto(w.env, self.counter, base, list(arm), None)        # ... then the observe arm configuration
        rep = {"tag": tag, "steps": self.counter.n - n0, "reached": bool(r2.get("reached", False)) or
               max(abs(a - b) for a, b in zip(robot_config(w.inner)["base"][:2], base[:2])) < 0.01,
               "wall_s": round(time.time() - t0, 2)}
        self.motion.append(rep)
        return rep

    def _render(self, pos, quat, w, h, fov):
        from homeostasis.adapters.kinder_rgbd import render_camera_rgbd
        return render_camera_rgbd(self.w.cid, pos, quat, w, h, fov, segmentation=True)

    def _eval_px(self, seg) -> dict:
        ids = seg & ((1 << 24) - 1)
        bodies = {"resident": self.w.proxy.body, **{o: self.w.inner._cubes[c] for o, c in self.w.cube_of.items()}}
        return {n: int((ids == b).sum()) for n, b in bodies.items()}

    def _ext_views(self) -> list[dict]:
        from scipy.spatial.transform import Rotation
        T = look_at(self.ext["eye"], self.ext["target"])
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        rgb, depth, seg = self._render(T[:3, 3], q, self.ext["w"], self.ext["h"], float(self.ext["fov"]))
        return [{"view": "ext-corner", "rgb": rgb, "depth": depth.astype(float),
                 "K": intrinsics(float(self.ext["fov"]), self.ext["w"], self.ext["h"]), "T": T,
                 "_eval_px": self._eval_px(seg)}]

    def _onboard_views(self) -> list[dict]:
        import prpl_audit as pa
        from homeostasis.adapters.kinder_rgbd import simulator_camera_specs
        obs = pa.obs_now(self.w.env)
        cams = prpl_fk_cameras(obs, self.w.env.observation_space)
        out = []
        for cam, s in simulator_camera_specs(self.w.inner).items():
            rgb, depth, seg = self._render(s["position"], s["quat_xyzw"], s["width"], s["height"], s["fov"])
            K, T = cams[cam]
            out.append({"view": f"P_back_{cam}", "rgb": rgb, "depth": depth.astype(float), "K": K, "T": T,
                        "_eval_px": self._eval_px(seg)})
        return out

    def _calibrate(self) -> dict:
        import pybullet as p
        w = self.w
        saved = {c: list(p.getBasePositionAndOrientation(w.inner._cubes[c], physicsClientId=w.cid)[0]) +
                 list(p.getBasePositionAndOrientation(w.inner._cubes[c], physicsClientId=w.cid)[1]) for c in w.inner._cubes}
        w.guard.set_cube_poses("scenario_setup", {c: OFF_POSE for c in w.inner._cubes}, tick=-1)
        z0 = w.zone
        w.set_resident_zone("AWAY")
        bgs = {v["view"]: v["depth"] for v in self._ext_views() + self._onboard_views()}
        w.guard.set_cube_poses("scenario_setup", saved, tick=-1)
        if z0:
            w.set_resident_zone(z0)
        return bgs

    def views(self) -> list[dict]:
        return self._ext_views() + (self._onboard_views() if self.mode == "combined" else [])

    def observe(self, t: float, world, resident_zone: str, tag: str = "obs") -> dict:
        t0 = time.time()
        views = self.views()
        obs = self.core.observe(views, t, tag)
        self.views_last = views
        self.last = dict(self.core.last)
        for o, pl in obs["objects"].items():
            if pl is not None:
                self.last_known[o] = {"placement": pl, "t": float(t), "xyz": self.last["identified"][o]["xyz"]}
        px = {}
        for v in views:
            for k, n in v["_eval_px"].items():
                px[k] = max(px.get(k, 0), n)
        self.eval.append({"t": round(float(t), 3), "tag": tag, "eval_px": px,
                          "truth_placement": {o: self.w.placement_of(o) for o in self.w.objects},
                          "truth_zone": resident_zone, "obs_objects": dict(obs["objects"]),
                          "state": dict(obs["object_state"]), "human": dict(obs["human"]),
                          "wall_s": round(time.time() - t0, 3)})
        return obs

    def local_look(self, target: str) -> dict:
        """Robot parks (if displaced) and looks with its own base + wrist cameras; one instance within GATE_M of the
        target's sensed position -> masks for the fit. None found / several -> refusal."""
        import cube_tracker as ct
        idf = (self.last.get("identified") or {}).get(target)
        if idf is None:
            return {"found": False, "why": "target_not_identified"}
        mv = self.park("local_look")
        views = self._onboard_views()
        inst = ct.fuse([d for v in views for d in ct.detect_view(v, self.bg[v["view"]])])
        d = sorted((float(np.linalg.norm(np.asarray(i["xyz"][:2]) - np.asarray(idf["xyz"][:2]))), k)
                   for k, i in enumerate(inst))
        d = [x for x in d if x[0] < GATE_M]
        # repair 1: objects 0.13 m apart both fell inside the 0.15 m gate (refusal). Associate the NEAREST instance iff
        # it is within NEAR_M of the sensed position and every other candidate is at least MARGIN_M farther.
        if not d or d[0][0] >= NEAR_M or (len(d) > 1 and d[1][0] - d[0][0] < MARGIN_M):
            return {"found": False, "n_near": len(d), "dists": [round(x[0], 3) for x in d],
                    "why": "local_look_target_not_unique", "motion": mv}
        it = inst[d[0][1]]
        self.views_last = self.views_last + views
        return {"found": True, "xyz": [float(x) for x in it["xyz"]], "views": sorted({d["view"] for d in it["dets"]}),
                "_masks": [(d["view"], d["_mask"]) for d in it["dets"]], "placement": idf["placement"], "motion": mv}


# ------------------------------------------------------------------ reconstruction
def _fit(views, masks, z_sup, hz):
    from homeostasis.perception.scene import SceneParams, fit_cube
    pts = instance_points(views, masks)
    pts = pts[pts[:, 2] > z_sup + 0.003] if len(pts) else pts
    if len(pts) < 10:
        return None, len(pts)
    f = fit_cube(pts, (np.array([0.0, 0.0, 1.0]), -z_sup), SceneParams())
    return ([*f["pose"]["position"][:2], z_sup + hz], list(f["pose"]["quat_xyzw"])), len(pts)


def build_prpl_planning_obs(world, sensor: PrplSensorObserver, target: str, dest: str, look: dict,
                            occupancy: str = "exclude", occ_s: float = 600.0, t: float = 0.0):
    """Returns (plan_obs | None, ledger). Reads from the TRUE vector only the robot's own fields."""
    from homeostasis.perception.perceived_state import CUBOID_OBJECT_TYPE, field_index
    assert occupancy in ("exclude", "conservative")
    space = world.env.observation_space
    idx = field_index(space)
    out = np.full(space.shape, np.nan, dtype=np.float64)
    led = {"fields": {}, "excluded": [], "last_known_obstacles": [], "target": target, "occupancy": occupancy}
    true_obs = np.asarray(world.obs, dtype=np.float64)
    for (o, f), i in idx.items():
        if o == "robot":
            out[i] = true_obs[i]
    led["fields"]["robot.*"] = "robot proprioception + gripper state (true vector, robot fields only)"
    if out[idx[("robot", "grasp_active")]] != 0:
        led["refusal"] = "robot_grasping_at_planning_time"
        return None, led
    lp = world.inner.config.lab_pose
    for k, v in zip(("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"),
                    list(lp.position) + list(lp.orientation)):
        out[idx[("prpl_lab", k)]] = v
    led["fields"]["prpl_lab.pose"] = "declared fixture prior (env config lab_pose)"
    hx, hy, hz = world.inner.config.block_half_extents
    last = sensor.last
    for o, c in sorted(world.cube_of.items()):
        for k, v in (("grasp_active", 0.0), ("object_type", CUBOID_OBJECT_TYPE), ("half_extent_x", hx),
                     ("half_extent_y", hy), ("half_extent_z", hz)):
            out[idx[(c, k)]] = v
        led["fields"][f"{c}.model"] = "declared object model (config block_half_extents, cuboid, not grasped)"
        pose, how = None, None
        if o == target:
            pl = look["placement"]
            pose, n = _fit(sensor.views_last, look["_masks"], world.b.placements[pl].z_top, hz)
            how = f"LOCAL LOOK fit ({n} pts, own masks; placement {pl})"
        elif last.get("state", {}).get(o) == "detected":
            inst = last["identified"][o]
            pl = inst["placement"]
            pose, n = _fit(sensor.views_last, inst["_masks"], world.b.placements[pl].z_top, hz)
            how = f"perceived now ({n} pts; placement {pl})"
            if pose is None:
                pose = ([float(inst["xyz"][0]), float(inst["xyz"][1]), world.b.placements[pl].z_top + hz], [0, 0, 0, 1])
                how = "perceived now (instance median; too few points)"
        else:
            lk = sensor.last_known.get(o)
            st = last.get("state", {}).get(o, "unknown")
            if occupancy == "conservative" and lk is not None:
                if lk["placement"] == dest:
                    led["refusal"] = f"unknown_occupancy_at_destination({o} {st}; last known at {dest})"
                    return None, led
                if t - lk["t"] <= occ_s and lk["placement"] in world.b.placements:
                    pose = ([float(lk["xyz"][0]), float(lk["xyz"][1]), world.b.placements[lk["placement"]].z_top + hz],
                            [0.0, 0.0, 0.0, 1.0])
                    how = f"LAST-KNOWN obstacle ({st}; seen {t - lk['t']:.0f} s ago at {lk['placement']})"
                    led["last_known_obstacles"].append(c)
            if pose is None:
                pose = (OFF_POSE[:3], OFF_POSE[3:])
                how = f"NOT PERCEIVED ({st}) -> excluded from the planning world (unknown-as-absent; declared risk)"
                led["excluded"].append(c)
        if pose is None:
            led["refusal"] = f"target_fit_failed({how})"
            return None, led
        for k, v in zip(("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"), pose[0] + pose[1]):
            out[idx[(c, k)]] = v
        led["fields"][f"{c}.pose"] = how
    if np.isnan(out).any():
        led["refusal"] = "unfilled_fields"
        return None, led
    return out.astype(space.dtype), led


class PrplSensorCounterWorld(PrplCounterWorld):
    """PrplCounterWorld whose MOVEs plan on the reconstructed vector (perceived source placement for the capability
    check; local look; NaN-built planning input). Execution (CounterPick + BilevelPlanningAgent, open-loop) and strict
    MOVE scoring on truth are unchanged."""
    tier = "T3-prpl-sg (PrplLab3D-o2; observation sensor-derived; planning RECONSTRUCTED; counter->counter CounterPick)"
    sensor: PrplSensorObserver | None = None
    occupancy = "exclude"

    def capability_check(self, obj: str, dest: str) -> str | None:
        st = (self.sensor.last.get("state") or {}).get(obj) if self.sensor else None
        if st != "detected":
            return f"refused_target_{st or 'unknown'}"
        src = self.sensor.last["identified"][obj]["placement"]
        if src not in self.b.robot["sources"]:
            return f"unsupported_source:{src}"
        if dest not in self.b.robot["destinations"]:
            return f"unsupported_destination:{dest}"
        return None

    def robot_move(self, obj: str, dest: str, t: float, frame=None) -> dict:
        base = {"target": obj, "dest": dest, "t": t, "tier": self.tier, "cube": self.cube_of[obj], "placed": False,
                "robot_time_s": 0.0, "planning_input": "reconstructed (sensor-derived + declared priors)"}
        why = self.capability_check(obj, dest)
        if why:
            return {**base, "source": None, "completion": why, "outcome_class": "reconstruction_refusal"
                    if why.startswith("refused_target") else "capability_refusal"}
        look = self.sensor.local_look(obj)
        if not look.get("found"):
            return {**base, "source": None, "completion": f"refused_{look.get('why')}", "outcome_class":
                    "perception_refusal", "local_look": {k: v for k, v in look.items() if not k.startswith("_")}}
        plan_obs, led = build_prpl_planning_obs(self, self.sensor, obj, dest, look, self.occupancy, t=t)
        if plan_obs is None:
            return {**base, "source": None, "completion": f"refused_{led.get('refusal')}",
                    "outcome_class": "reconstruction_refusal", "planning_ledger": led}
        from homeostasis.perception.perceived_state import field_index    # EVALUATOR-ONLY error bookkeeping
        idx = field_index(self.env.observation_space)
        import prpl_audit as pa
        tv = np.asarray(pa.obs_now(self.env), dtype=float)
        evals = {}
        for c in sorted(self.inner._cubes):
            if c in led["excluded"]:
                continue
            e = [float(plan_obs[idx[(c, k)]] - tv[idx[(c, k)]]) for k in ("pose_x", "pose_y", "pose_z")]
            dyaw = (2 * math.atan2(plan_obs[idx[(c, "pose_qz")]], plan_obs[idx[(c, "pose_qw")]]) -
                    2 * math.atan2(tv[idx[(c, "pose_qz")]], tv[idx[(c, "pose_qw")]]) + math.pi) % (2 * math.pi) - math.pi
            evals[c] = {"xyz_err_mm": [round(1000 * x, 1) for x in e], "yaw_err_deg": round(math.degrees(dyaw), 1)}
        rep = super().robot_move(obj, dest, t, frame=frame, plan_obs=plan_obs)
        rep["source"] = look["placement"]
        rep["planning_ledger"] = led
        rep["_eval_planning_pose_error"] = evals
        rep["planning_input"] = base["planning_input"]
        rep["local_look_motion"] = look.get("motion")
        rep["outcome_class"] = ("executed" if rep.get("placed") else "planning_failure" if
                                rep.get("completion") in ("planning_failed",) else "execution_failure")
        back = self.sensor.park("return")                     # robot returns to its park / observation pose
        rep["return_to_park"] = back
        return rep
