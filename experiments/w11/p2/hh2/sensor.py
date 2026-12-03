"""W11 Phase III WP3: sensor-derived observation + reconstructed planning for hh2 on KinDER Shelf3D+ (tier T3-sg).

Observation (SensorObserver, same fixed poses as the vf EmbodiedObserver: [S2,6], [S2,1]):
  human channel   frozen A5 detector (experiments/w11/a5/human_detector.py, a5_v1_params.json) on the robot's own
                  RGB-D frames; K and cam_to_world from FK on whitelisted proprioception. AWAY -> unobserved.
  object channel  A4 background-depth clusters (experiments/w11/a4/cube_tracker.py: detect_view + fuse) against a
                  DECLARED empty-scene depth per view (calibration captured once before the episode with every movable
                  object removed and the resident proxy away) -> instances (xyz, chroma) -> A4 Tracker (position
                  continuity, then appearance; lookalikes -> explicit ambiguity sets; missing vs unobserved by depth
                  visibility). Tracks are SEEDED with the household objects' names at the DECLARED public reset S0
                  (shared third-party reset, identical for all households). Placement = declared binding geometry
                  applied to the instance position (sensor tolerance). Never read: segmentation, body ids, pixel counts,
                  simulator object poses, world.slot/held, the resident's private state.
  output          the hh2 observation schema + `object_state` per object:
                  detected | ambiguous | not_detected_covered | unobserved  (an ambiguous / unseen object is None in
                  `objects`, never "absent"); held objects are NOT inferred in this tier (a cube next to the resident
                  usually merges with the resident's depth cluster) -> None + state.
Planning (build_planning_obs): the observation vector is built from NaN —
  robot fields        robot proprioception (the only fields read from the true observation vector)
  shelf pose          declared fixture prior (env config `shelf_pose`, the same declaration W09 D3a used)
  object model        declared (config block_half_extents, cuboid type, grasp_active 0)
  household objects   perceived pose (top-face centre + declared support height + top-face yaw) iff identified
                      (`detected`) in the current observation; otherwise EXCLUDED (parked far outside the room)
  unidentified insts  perceived obstacles in the remaining cube slots
and a per-field provenance ledger is returned. A MOVE whose target is not `detected` now is REFUSED (no fallback to
truth). Privileged fields still used in this tier (listed, evaluator side only): MOVE scoring (MC-v1 monitor on truth),
the guard/bookkeeping `world.slot` used by the RESIDENT, and the binding's placement geometry (declared).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .shelf_env import ShelfWorld

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "a4", HERE.parents[1] / "a5", HERE.parents[1] / "g1", HERE.parents[1] / "g0",
           HERE.parents[3] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SG_TIER = ("T3-sg (robot RGB-D at 2 fixed poses; A5 human detector; A4 depth clusters + continuity/appearance identity "
           "seeded at declared S0; declared priors: empty-scene depth, placement geometry, object model)")
OFF_POSE = [6.0, 6.0, -3.0, 0.0, 0.0, 0.0, 1.0]
STATES = ("detected", "ambiguous", "not_detected_covered", "unobserved")


LOCAL_LOOK_D, LOCAL_LOOK_RAISE = 0.6, 0.45   # declared (WP3 local-look test: ~1 mm / 0 deg at all WORKTOP slots)


def local_look_pose(b, placement: str):
    """Declared local observation pose for a robot source placement: base LOCAL_LOOK_D from the placement's rect
    centre on the line from the robot's reset origin, facing it; arm = reset arm with the wrist raised."""
    import math
    from household.robot import ARM_HOME, WRIST_JOINT
    r = b.placements[placement].rect
    cx, cy = (r[0] + r[1]) / 2, (r[2] + r[3]) / 2
    yaw = math.atan2(cy, cx)
    arm = list(ARM_HOME)
    arm[WRIST_JOINT] += LOCAL_LOOK_RAISE
    return [cx - LOCAL_LOOK_D * math.cos(yaw), cy - LOCAL_LOOK_D * math.sin(yaw), yaw], arm


def fk_cameras(obs, space) -> dict:
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, extract_simulated_proprioception
    from homeostasis.adapters.kinder_rgbd import calibration_to_matrices
    if not hasattr(fk_cameras, "_k"):
        fk_cameras._k = PinnedRobotKinematics()
    st = extract_simulated_proprioception(obs, space)
    return {c.camera_id: calibration_to_matrices(c) for c in fk_cameras._k.camera_calibration(st)}


def sensed_placement(b, xyz, tol_lo=0.012, tol_hi=0.085) -> str:
    """Declared placement geometry applied to a SENSED instance position (instance z is a surface median, so the
    tolerance band is asymmetric above the support top). Returns the placement name or OTHER."""
    x, y, z = map(float, xyz[:3])
    for p in b.placements.values():
        if p.rect[0] <= x <= p.rect[1] and p.rect[2] <= y <= p.rect[3] and p.z_top - tol_lo <= z <= p.z_top + tol_hi:
            return p.name
    return "OTHER"


class SemanticTracker:
    """A4 Tracker with tracks seeded by name (declared S0). Unknown appearance at seed time matches any instance."""

    def __init__(self, seeds: dict):
        import cube_tracker as ct
        self.ct = ct
        self.tr = ct.Tracker()
        for o, xyz in seeds.items():
            self.tr.tracks[o] = {"xyz": np.asarray(xyz, float), "app": None, "last_seen": -1, "status": "tracked"}

    def step(self, views, bgs, gap=False):
        for k, v in self.tr.tracks.items():
            if v["app"] is None:
                v["app"] = np.array([np.inf, np.inf, np.inf])        # unknown appearance -> never matches by app
        out = self.tr.step(views, bgs, gap)
        for r in out:
            lab = r["label"]
            if lab in self.tr.tracks and r["how"] in ("position", "appearance"):
                if not np.isfinite(self.tr.tracks[lab]["app"]).all():
                    self.tr.tracks[lab]["app"] = np.asarray(r["_dets"][0]["app"])
        return out


class SensorObserver:
    tier = SG_TIER

    def __init__(self, world: ShelfWorld, s0: dict, poses=(("S2", 6), ("S2", 1)), cov_file: str | None = None):
        import human_detector as hd
        self.w, self.b, self.hd = world, world.b, hd
        self.poses = [tuple(p) for p in poses]
        pj = json.loads((HERE.parents[1] / "a5" / "configs" / "a5_v1_params.json").read_text())
        self.params, self.det_zones = pj["params"], pj["meta"]["zones"]
        self.h_cov = set(self.b.observation["human_zones"])
        self._eval_px: dict = {}
        self.shadow = False
        self.local_poses = {pl: local_look_pose(self.b, pl) for pl in self.b.robot["sources"]}
        self.bg = self._calibrate()
        self.shadow = True
        self.tracker = SemanticTracker({o: self.b.resting_pose(pl, s)[:3] for o, (pl, s) in s0.items()})
        self.objects = list(s0)
        self.last: dict = {}
        self.diag: list[dict] = []
        self.views_last: list[dict] = []

    # ---- declared calibration: empty-scene depth per view (objects removed, proxy away), before the episode
    def _calibrate(self) -> dict:
        import pybullet as p
        w = self.w
        saved = {c: list(p.getBasePositionAndOrientation(w.inner._cubes[c], physicsClientId=w.cid)[0]) +
                 list(p.getBasePositionAndOrientation(w.inner._cubes[c], physicsClientId=w.cid)[1])
                 for c in w.inner._cubes}
        w.guard.set_cube_poses("scenario_setup", {c: OFF_POSE for c in w.inner._cubes}, tick=-1)
        w.set_resident_zone("AWAY")
        bgs = {v["view"]: v["depth"] for v in self._views()}
        for pl, (base, arm) in self.local_poses.items():
            bgs.update({v["view"]: v["depth"] for v in self._views_at(base, arm, f"local-{pl}")})
        w.guard.set_cube_poses("scenario_setup", saved, tick=-1)
        w.obs = w.refresh_obs(w.env) if hasattr(w, "refresh_obs") else w.obs
        return bgs

    def _views_at(self, base, arm, tag) -> list[dict]:
        import g07_proxy as gp
        from household.robot import goto
        w = self.w
        w.obs, rep = goto(w.env, w.counter, base, arm, w.mon)
        cams = fk_cameras(w.obs, w.env.observation_space)
        v = gp.render_views(w.inner, {})
        return [{"view": f"{tag}_{cam}", "rgb": np.asarray(f["rgb"])[..., :3], "depth": np.asarray(f["depth"], float),
                 "K": cams[cam][0], "T": cams[cam][1]} for cam, f in v.items()]

    def local_look(self, target: str, gate_m: float = 0.15) -> dict | None:
        """One local observation before a MOVE (Mentor Lens 5): drive to the declared local pose of the target's
        sensed placement, detect against that pose's declared empty-scene depth, take the single instance within
        gate_m of the target's sensed position, and return its masks (+ views) for the planning-pose fit. None if the
        target is not found there (-> refusal; no fallback)."""
        import cube_tracker as ct
        idf = (self.last.get("identified") or {}).get(target)
        if idf is None or idf["placement"] not in self.local_poses:
            return None
        base, arm = self.local_poses[idf["placement"]]
        views = self._views_at(base, arm, f"local-{idf['placement']}")
        inst = ct.fuse([d for v in views for d in ct.detect_view(v, self.bg[v["view"]])])
        near = [i for i in inst if np.linalg.norm(np.asarray(i["xyz"][:2]) - np.asarray(idf["xyz"][:2])) < gate_m]
        if len(near) != 1:
            return {"found": False, "n_near": len(near)}
        it = near[0]
        self.views_last = self.views_last + views
        return {"found": True, "xyz": [float(x) for x in it["xyz"]], "views": sorted({d["view"] for d in it["dets"]}),
                "_masks": [(d["view"], d["_mask"]) for d in it["dets"]], "placement": idf["placement"]}

    def _views(self) -> list[dict]:
        import g07_proxy as gp
        from household.robot import goto, pose_target
        w, out = self.w, []
        for ph, k in self.poses:
            tg = pose_target(ph, k)
            w.obs, rep = goto(w.env, w.counter, tg["base"], tg["arm"], w.mon)
            cams = fk_cameras(w.obs, w.env.observation_space)
            v = gp.render_views(w.inner, self._eval_bodies())  # pixel counts: EVALUATOR-ONLY shadow (never read)
            for cam, f in v.items():
                K, T = cams[cam]
                out.append({"view": f"{ph}-{k}_{cam}", "rgb": np.asarray(f["rgb"])[..., :3],
                            "depth": np.asarray(f["depth"], float), "K": K, "T": T})
                for n, c in f["pixels"].items():
                    self._eval_px[n] = max(self._eval_px.get(n, 0), int(c))
        return out

    def _seen_empty(self, xyz, views) -> bool:
        """Positive evidence of absence: in >= 1 view the last-known position projects inside the image and the
        measured depth there equals the DECLARED empty-scene depth (nothing in front, nothing there). Anything nearer
        (resident, other object, merged cluster) or no covering view -> not evidence of absence (-> unobserved)."""
        import cube_tracker as ct
        if xyz is None:
            return False
        X = np.asarray(xyz, float)[None]
        for v in views:
            u, vv, d, ok = ct.project(X, v["K"], v["T"], v["depth"].shape)
            if not ok[0]:
                continue
            r0, c0 = int(vv[0]), int(u[0])
            win = v["depth"][max(0, r0 - 2):r0 + 3, max(0, c0 - 2):c0 + 3]
            bgw = self.bg[v["view"]][max(0, r0 - 2):r0 + 3, max(0, c0 - 2):c0 + 3]
            if np.all(np.abs(win - bgw) < ct.P["bg_delta_m"]):
                return True
        return False

    def _eval_bodies(self) -> dict:
        if not getattr(self, "shadow", False):
            return {}
        w = self.w
        return {"proxy": w.proxy.body, **{o: w.inner._cubes[c] for o, c in w.cube_of.items()}}

    def vf_shadow(self, resident_zone: str, tau: int = 50) -> dict:
        """EVALUATOR-ONLY: what the vf EmbodiedObserver would have reported from the same renders (seg-pixel gating +
        truth placement). Stored in diag for agreement statistics; never part of the robot's observation."""
        from .world import HELD
        px, w = self._eval_px, self.w
        h_vis = px.get("proxy", 0) >= tau
        human = {z: ("detected" if (h_vis and z == resident_zone) else "not_detected_covered" if z in self.h_cov
                     else "unobserved") for z in self.b.zones}
        objs = {}
        for o in w.objects:
            pl = w.placement_of(o)
            objs[o] = None if px.get(o, 0) < tau else ("WITH_RESIDENT" if pl == HELD else
                                                       (pl if pl in self.b.placements else None))
        return {"human": human, "objects": objs}

    def observe(self, t: float, world, resident_zone: str, tag: str = "obs") -> dict:
        t0 = time.time()
        self._eval_px = {}
        views = self._views()
        self.views_last = views
        feats = [self.hd.detect_view(v["rgb"], v["depth"], v["K"], v["T"], self.det_zones, self.params) for v in views]
        agg = self.hd.aggregate(feats, self.det_zones, self.params)
        human = {z: (agg[z]["value"] if z in agg else "unobserved") for z in self.b.zones}
        res = self.tracker.step(views, self.bg, gap=False)
        tracks = self.tracker.tr.tracks
        objs, state, amb, inst = {}, {}, [], []
        for r in res:
            pl = sensed_placement(self.b, r["xyz"])
            inst.append({"label": r["label"], "how": r["how"], "xyz": r["xyz"], "placement": pl,
                         "views": sorted(set(r["views"])),
                         "_masks": [(d["view"], d["_mask"]) for d in r.get("_dets", [])]})
            if r["how"] == "ambiguous":
                amb.append({"candidates": r["label"].split("|"), "xyz": r["xyz"], "placement": pl})
        identified = {i["label"]: i for i in inst if i["how"] in ("position", "appearance") and i["label"] in self.objects}
        for o in self.objects:
            if o in identified and identified[o]["placement"] != "OTHER":
                objs[o], state[o] = identified[o]["placement"], "detected"
            elif any(o in a["candidates"] for a in amb):
                objs[o], state[o] = None, "ambiguous"
            else:
                objs[o] = None
                state[o] = "not_detected_covered" if self._seen_empty(tracks.get(o, {}).get("xyz"), views) \
                    else "unobserved"
        self.last = {"t": float(t), "instances": inst, "identified": identified, "ambiguous": amb, "state": state}
        d = {"t": t, "tag": tag, "n_instances": len(inst), "ambiguous": amb, "state": dict(state),
             "objects": dict(objs), "human": dict(human), "wall_s": round(time.time() - t0, 3)}
        if getattr(self, "shadow", False):
            d["_eval_vf_shadow"] = self.vf_shadow(resident_zone)
        self.diag.append(d)
        return {"t": round(float(t), 3), "tag": tag, "tier": self.tier, "human": human, "objects": objs,
                "object_state": state}


# ------------------------------------------------------------------ reconstructed planning input
def _top_face_pose(view_pts: np.ndarray, z_support: float, half_z: float):
    top = view_pts[view_pts[:, 2] > view_pts[:, 2].max() - 0.01]
    xy = top[:, :2].mean(0)
    c = top[:, :2] - xy
    if len(c) >= 5:
        w_, v_ = np.linalg.eigh(np.cov(c.T))
        yaw = float(np.arctan2(v_[1, -1], v_[0, -1]))
    else:
        yaw = 0.0
    q = [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]
    return [float(xy[0]), float(xy[1]), float(z_support + half_z)], q


def instance_points(obs_views: list[dict], masks: list) -> np.ndarray:
    """Back-projected points of the instance's OWN A4 cluster masks (one per contributing view; robot-side).
    (Repair 2026-12-03: the first version took every foreground point within 9 cm of the instance, which mixed in an
    adjacent object on the worktop -> 38 mm / 45 deg target pose error -> no grasp.)"""
    import cube_tracker as ct
    vb = {v["view"]: v for v in obs_views}
    pts = [ct.backproject(vb[vn]["depth"], vb[vn]["K"], vb[vn]["T"])[m] for vn, m in masks if vn in vb]
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def build_planning_obs(world, sensor: SensorObserver, target: str) -> tuple[np.ndarray | None, dict]:
    """Returns (plan_obs, ledger). plan_obs None = refusal (ledger['refusal'] says why). Reads from the TRUE
    observation vector ONLY the robot's own fields (proprioception)."""
    from homeostasis.perception.perceived_state import CUBOID_OBJECT_TYPE, field_index
    space = world.env.observation_space
    idx = field_index(space)
    out = np.full(space.shape, np.nan, dtype=np.float64)
    led = {"fields": {}, "excluded": [], "obstacles": [], "target": target}
    last = sensor.last
    if sensor.last.get("state", {}).get(target) != "detected":
        led["refusal"] = f"target_{sensor.last.get('state', {}).get(target, 'unknown')}"
        return None, led
    true_obs = np.asarray(world.obs, dtype=np.float64)
    for (o, f), i in idx.items():
        if o == "robot":
            out[i] = true_obs[i]
    led["fields"]["robot.*"] = "robot proprioception (true obs vector, robot fields only)"
    if out[idx[("robot", "grasp_active")]] != 0:
        led["refusal"] = "robot_grasping_at_planning_time"
        return None, led
    cfg = world.inner.config
    sp = cfg.shelf_pose
    for k, v in zip(("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"),
                    list(sp.position) + list(sp.orientation)):
        out[idx[("shelf", k)]] = v
    led["fields"]["shelf.pose"] = "declared fixture prior (env config shelf_pose)"
    hx, hy, hz = cfg.block_half_extents
    cubes = sorted(world.inner._cubes)
    cube_of = world.cube_of
    assigned = {}
    for o, inst in last["identified"].items():
        if o in cube_of and last["state"].get(o) == "detected":
            assigned[cube_of[o]] = (o, inst)
    others = [i for i in last["instances"] if i["how"] not in ("position", "appearance") or i["label"] not in cube_of]
    free = [c for c in cubes if c not in assigned]
    for c, i in zip([c for c in free if c not in cube_of.values()] + [c for c in free if c in cube_of.values()], others):
        assigned[c] = (f"instance:{i['label']}", i)
    for c in cubes:
        base = {("grasp_active",): 0.0, ("object_type",): CUBOID_OBJECT_TYPE, ("half_extent_x",): hx,
                ("half_extent_y",): hy, ("half_extent_z",): hz}
        for (k,), v in base.items():
            out[idx[(c, k)]] = v
        if c in assigned:
            name, inst = assigned[c]
            pl = inst["placement"]
            z_sup = world.b.placements[pl].z_top if pl in world.b.placements else float(inst["xyz"][2]) - hz
            pts = instance_points(sensor.views_last, inst.get("_masks", []))
            pts = pts[pts[:, 2] > z_sup + 0.003] if len(pts) else pts            # drop support-surface points
            if len(pts) < 10:
                pos, q, meth = [float(inst["xyz"][0]), float(inst["xyz"][1]), z_sup + hz], [0.0, 0.0, 0.0, 1.0], \
                    "instance median (too few points)"
            else:
                from homeostasis.perception.scene import SceneParams, fit_cube   # W09 validated estimator (RECON)
                f = fit_cube(pts, (np.array([0.0, 0.0, 1.0]), -z_sup), SceneParams())
                pos, q, meth = [*f["pose"]["position"][:2], z_sup + hz], list(f["pose"]["quat_xyzw"]), \
                    "W09 fit_cube (top-face min-area rect) + declared support z"
            led["fields"][f"{c}.pose"] = f"perceived ({name}; placement {pl}; {len(pts)} pts; {meth})"
            if name.startswith("instance:"):
                led["obstacles"].append(c)
        else:
            pos, q = OFF_POSE[:3], OFF_POSE[3:]
            led["fields"][f"{c}.pose"] = "NOT PERCEIVED -> excluded from the planning world (declared risk)"
            led["excluded"].append(c)
        for k, v in zip(("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"), pos + q):
            out[idx[(c, k)]] = v
        led["fields"][f"{c}.model"] = "declared object model (config block_half_extents, cuboid, not grasped)"
    if np.isnan(out).any():
        led["refusal"] = "unfilled_fields:" + ",".join(f"{k}" for k, i in idx.items() if np.isnan(out[i]))[:200]
        return None, led
    return out.astype(space.dtype), led


class ShelfSensorWorld(ShelfWorld):
    """ShelfWorld whose robot MOVEs plan on the reconstructed observation (build_planning_obs) and whose capability
    check uses the PERCEIVED source placement. Execution and MOVE scoring (MC-v1 on truth) are unchanged."""
    tier = "T3-sg (Shelf3D+ o5; observation sensor-derived; planning RECONSTRUCTED from perception + declared priors)"
    sensor: SensorObserver | None = None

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

    glance = False      # pre-execution glance (A6 idea): re-observe just before planning; off in the turn-based loop
    local_look = True   # one local observation of the target before planning (WP3 repair 2, Mentor Lens 5)

    def robot_move(self, obj: str, dest: str, t: float, frame=None) -> dict:
        if self.glance:
            before = (self.sensor.last.get("identified") or {}).get(obj, {}).get("placement")
            self.sensor.observe(t, self, self.zone or "AWAY", tag="glance")
            now = self.sensor.last["state"].get(obj)
            pl = (self.sensor.last.get("identified") or {}).get(obj, {}).get("placement")
            if now != "detected" or pl != before:
                return {"target": obj, "dest": dest, "source": None, "t": t, "tier": self.tier,
                        "cube": self.cube_of[obj], "completion": f"cancelled_stale_belief({before}->{pl or now})",
                        "placed": False, "robot_time_s": 0.0, "outcome_class": "stale_belief_cancellation"}
        why = self.capability_check(obj, dest)
        if why:
            return {"target": obj, "dest": dest, "source": None, "t": t, "tier": self.tier, "cube": self.cube_of[obj],
                    "completion": why, "placed": False, "robot_time_s": 0.0, "outcome_class": "reconstruction_refusal"
                    if why.startswith("refused_target") else "capability_refusal"}
        look = None
        if self.local_look:
            look = self.sensor.local_look(obj)
            if not look or not look.get("found"):
                return {"target": obj, "dest": dest, "source": None, "t": t, "tier": self.tier,
                        "cube": self.cube_of[obj], "completion": "refused_local_look_target_not_found",
                        "placed": False, "robot_time_s": 0.0, "outcome_class": "perception_failure",
                        "local_look": {k: v for k, v in (look or {}).items() if not k.startswith("_")}}
            self.sensor.last["identified"][obj] = {**self.sensor.last["identified"][obj], "_masks": look["_masks"],
                                                   "views": look["views"], "local_look_xyz": look["xyz"]}
        plan_obs, led = build_planning_obs(self, self.sensor, obj)
        if look:
            led["fields"][f"{self.cube_of[obj]}.pose"] += " · LOCAL LOOK (declared local pose)"
        if plan_obs is None:
            return {"target": obj, "dest": dest, "source": None, "t": t, "tier": self.tier, "cube": self.cube_of[obj],
                    "completion": f"refused_{led.get('refusal')}", "placed": False, "robot_time_s": 0.0,
                    "outcome_class": "reconstruction_refusal", "planning_ledger": led}
        true_obs = self.obs
        from homeostasis.perception.perceived_state import field_index   # EVALUATOR-ONLY error bookkeeping below
        idx = field_index(self.env.observation_space)
        tv = np.asarray(true_obs, dtype=float)
        evals = {}
        for c in sorted(self.inner._cubes):
            if c in led["excluded"]:
                continue
            e = [float(plan_obs[idx[(c, k)]] - tv[idx[(c, k)]]) for k in ("pose_x", "pose_y", "pose_z")]
            qz_p, qw_p = float(plan_obs[idx[(c, "pose_qz")]]), float(plan_obs[idx[(c, "pose_qw")]])
            qz_t, qw_t = float(tv[idx[(c, "pose_qz")]]), float(tv[idx[(c, "pose_qw")]])
            dyaw = (2 * np.arctan2(qz_p, qw_p) - 2 * np.arctan2(qz_t, qw_t) + np.pi) % (2 * np.pi) - np.pi
            evals[c] = {"xyz_err_mm": [round(1000 * x, 1) for x in e], "yaw_err_deg": round(float(np.degrees(dyaw)), 1)}
        self.obs = plan_obs
        try:
            rep = super().robot_move(obj, dest, t, frame=frame)
        except BaseException:
            self.obs = true_obs
            raise
        if self.obs is plan_obs:                      # MOVE refused/failed before executing: restore the true vector
            self.obs = true_obs
        rep["source"] = self.sensor.last["identified"][obj]["placement"]
        rep["planning_ledger"] = led
        rep["_eval_planning_pose_error"] = evals
        rep["planning_input"] = "reconstructed (sensor-derived + declared priors)"
        comp = rep.get("completion")
        rep["outcome_class"] = ("executed" if rep.get("placed") else "planning_failure" if comp in
                                ("planning_failed", "no_plan") or not rep.get("plan_length") else "execution_failure")
        return rep

    def capability_check_truth(self, obj, dest):
        return ShelfWorld.capability_check(self, obj, dest)
