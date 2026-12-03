"""ShelfWorld + EmbodiedObserver (components 5-8, 12 for Shelf3D+; tier T2-embodied).

ShelfWorld implements the hh2 WorldPort on one persistent KinDER `KinematicShelf3D-o5` instance per episode:
  * household objects -> cubes (semantic proxies; mapping recorded), one extra cube = static distractor (not in O);
  * resident writes go through the G1 StateWriteGuard (callers scenario_setup / resident_executor; robot untouched);
  * the visible proxy (G0.7 humanoid, visual-only, NOT in the collision set) is moved by the embodiment hook;
  * robot MOVE = G1 `robot.move` -> G0 `shelfplus.execute_move` (P1 layer place + P2 per-object goal + GDR), new
    planner per MOVE, PRIVILEGED planning (true obs vector); evaluator MC-v1 windows recorded.
EmbodiedObserver: the robot drives (env.step) to the G1 fixed observation poses [S2,6], [S2,1] and renders base + wrist
views; an entity is detected iff its evaluator-segmentation pixel count >= tau in some view (visibility_filtered:
identity and placement label from simulator truth -> NOT perception). Same output schema as SymbolicObserver.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from .world import HELD, WorldPort

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[3] / "src", HERE.parents[1] / "g0", HERE.parents[1] / "g1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DT_STEP_S = 0.1          # declared simulated duration of one KinDER env step for robot-time accounting (assumption)
HELD_OFFSET_M, HELD_Z_M = 0.35, 1.0   # G1 g1_v1 values


class ShelfWorld(WorldPort):
    tier = "T2-embodied(KinDER Shelf3D+ o5; planning privileged)"

    def __init__(self, binding, objects: list[str], seed: int, distractor_pose=(2.20, 2.4, "L2")) -> None:
        super().__init__(binding, objects)
        import shelfplus as sp
        import g07_proxy as gp
        from household.guard import StateWriteGuard, refresh_obs
        from household.robot import StepCounter
        self.sp, self.refresh_obs = sp, refresh_obs
        self.seed = int(seed)
        self.patch = sp.apply_layer_place_patch()
        self.env = sp.make_env(5, allow_state_access=True)
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.inner = sp.inner_env(self.env)
        self.cid = self.inner.physics_client_id
        cubes = sp.cube_names(self.env)
        self.cube_of = {o: c for o, c in zip(objects, cubes)}
        self.distractor = cubes[len(objects)]
        self.obj_of = {c: o for o, c in self.cube_of.items()}
        self.guard = StateWriteGuard(self.inner)
        for z, v in binding.zones.items():
            gp.ZONES[z] = tuple(v)
        self.proxy = gp.HumanProxy(self.cid)
        self.zone = None
        self.mon = sp.MultiObjectMonitor(self.env)
        self.counter = StepCounter()
        self.moves_full: list[dict] = []
        dx, dy, dpl = distractor_pose
        self._distractor_rest = [dx, dy, binding.placements[dpl].z_top + binding.half[2] + 0.001, 0, 0, 0, 1]

    # -------------------------------------------------- truth
    def pose(self, obj: str) -> list[float]:
        import pybullet as p
        pos, q = p.getBasePositionAndOrientation(self.inner._cubes[self.cube_of[obj]], physicsClientId=self.cid)
        return [*pos, *q]

    def footprint(self, obj: str):
        from .binding import footprint
        import pybullet as p
        x, y, _, qx, qy, qz, qw = self.pose(obj)
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return footprint((x, y), self.b.half, yaw)

    def _write(self, caller: str, poses: dict, t) -> None:
        self.guard.set_cube_poses(caller, {self.cube_of.get(o, o): v for o, v in poses.items()}, tick=t)
        self.obs = self.refresh_obs(self.env)

    # -------------------------------------------------- embodiment
    def set_resident_zone(self, zone: str, t: float = 0.0) -> None:
        self.zone = zone
        self.proxy.set_zone(zone)

    def place_proxy_xy(self, x: float, y: float, yaw: float) -> None:
        import pybullet as p
        import g07_proxy as gp
        q = p.getQuaternionFromEuler([np.pi / 2, 0, yaw])
        p.resetBasePositionAndOrientation(self.proxy.body, [x, y, gp.HUMANOID_Z], q, physicsClientId=self.cid)

    def held_pose(self, zone: str, k: int = 0) -> list[float]:
        x, y, _ = self.b.zones[zone]
        d = math.hypot(x, y) or 1.0
        return [x - HELD_OFFSET_M * x / d + 0.12 * k, y - HELD_OFFSET_M * y / d, HELD_Z_M, 0, 0, 0, 1]

    # -------------------------------------------------- writes
    def setup(self, arrangement: dict, t: float = 0.0) -> None:
        self.held.clear()
        poses = {o: self.b.resting_pose(pl, s) for o, (pl, s) in arrangement.items() if o in self.cube_of}
        poses[self.distractor] = self._distractor_rest
        self.guard.set_cube_poses("scenario_setup", {self.cube_of.get(o, o): v for o, v in poses.items()}, tick=-1)
        self.obs = self.refresh_obs(self.env)
        for o, (pl, s) in arrangement.items():
            if o in self.cube_of:
                self.slot[o] = (pl, s)
                self._log(t, o, "setup")

    def resident_take(self, obj: str, t: float) -> None:
        self.held.add(obj)
        self.slot[obj] = None
        self._write("resident_executor", {obj: self.held_pose(self.zone or "DESK", len(self.held) - 1)}, t)
        self._log(t, obj, "resident")

    def resident_put(self, obj: str, placement: str, slot: str, t: float) -> None:
        self.held.discard(obj)
        self._write("resident_executor", {obj: self.b.resting_pose(placement, slot)}, t)
        self.slot[obj] = (placement, slot)
        self._log(t, obj, "resident")

    def resident_carry(self, obj: str, zone: str, t: float) -> None:
        k = sorted(self.held).index(obj) if obj in self.held else 0
        self._write("resident_executor", {obj: self.held_pose(zone, k)}, t)

    def robot_move(self, obj: str, dest: str, t: float, frame=None) -> dict:
        from household.robot import move
        why = self.capability_check(obj, dest)
        rep = {"target": obj, "dest": dest, "source": self.placement_of(obj), "t": t, "tier": self.tier,
               "cube": self.cube_of[obj]}
        if why:
            rep.update(completion=why, placed=False, robot_time_s=0.0)
            return rep
        before = {o: self.pose(o)[:3] for o in self.objects if o != obj}
        # Evaluator bookkeeping: the monitor's non-target baseline is its last recorded row, written only on env
        # steps; guarded resident writes do not step the env, so record the current poses as the MOVE baseline.
        self.mon.record(self.counter.n, None, None)
        mrec, self.obs, self.info = move(self.env, self.obs, self.info, self.mon, self.counter, self.cube_of[obj],
                                         dest, self.seed, gdr=True, frame=frame)
        self.moves_full.append(mrec)
        after = self.placement_of(obj)
        moved_others = {o: round(1000 * float(np.linalg.norm(np.subtract(self.pose(o)[:3], p0))), 2)
                        for o, p0 in before.items() if o not in self.held}
        steps = int(mrec.get("last_step", mrec.get("step0", 0)) or 0) - int(mrec.get("step0", 0) or 0)
        rep.update(completion=mrec["completion"], placed=bool(after == dest),
                   final_placement=after, placement_success=mrec["placement_success"],
                   full_move_strict=mrec["full_move_strict"], plan_length=mrec.get("plan_length"),
                   env_steps=steps, robot_time_s=round(steps * DT_STEP_S, 1),
                   planning_time_s=mrec.get("planning_time_s"), exec_time_s=mrec.get("exec_time_s"),
                   nontarget_displacement_mm=moved_others, outcome=mrec.get("outcome"))
        if after not in (dest,):
            rep["placed"] = False
        if rep["placed"]:
            self.slot[obj] = (dest, None)
        self._log(t, obj, "robot")
        return rep

    def close(self) -> None:
        self.env.close()


class EmbodiedObserver:
    tier = "T2 visibility_filtered (robot RGB-D views at 2 fixed poses; seg-pixel gating; sim identity = privileged)"

    def __init__(self, world: ShelfWorld, tau: int = 50, poses=(("S2", 6), ("S2", 1))) -> None:
        self.w, self.tau, self.poses = world, int(tau), [tuple(p) for p in poses]
        self.b = world.b
        self.h_cov = set(world.b.observation["human_zones"])
        self.o_cov = set(world.b.observation["object_placements"])
        self.diag: list[dict] = []

    def observe(self, t: float, world, resident_zone: str, tag: str = "obs") -> dict:
        import g07_proxy as gp
        from household.robot import goto, pose_target
        w = self.w
        t0 = time.time()
        bodies = {"proxy": w.proxy.body, **{o: w.inner._cubes[c] for o, c in w.cube_of.items()}}
        px, unreached = {}, []
        for ph, k in self.poses:
            tg = pose_target(ph, k)
            w.obs, rep = goto(w.env, w.counter, tg["base"], tg["arm"], w.mon)
            if not rep["reached"]:
                unreached.append([ph, k])
            v = gp.render_views(w.inner, bodies)
            for cam in v.values():
                for n, c in cam["pixels"].items():
                    px[n] = max(px.get(n, 0), int(c))
        h_vis = px.get("proxy", 0) >= self.tau
        human = {z: ("detected" if (h_vis and z == resident_zone) else
                     "not_detected_covered" if z in self.h_cov else "unobserved") for z in self.b.zones}
        objs = {}
        for o in w.objects:
            if px.get(o, 0) < self.tau:
                objs[o] = None
                continue
            pl = w.placement_of(o)
            objs[o] = "WITH_RESIDENT" if pl == HELD else (pl if pl in self.b.placements else None)
        self.diag.append({"t": t, "tag": tag, "px": px, "unreached": unreached, "wall_s": round(time.time() - t0, 3)})
        return {"t": round(float(t), 3), "tag": tag, "tier": self.tier, "human": human, "objects": objs}
