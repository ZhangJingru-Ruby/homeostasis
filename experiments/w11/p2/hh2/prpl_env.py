"""PrplWorld (components 5-8, 12 for the PrplLab3D vertical slice; tier T2-prpl).

Same WorldPort interface as SymbolicWorld / ShelfWorld, so the hh2 resident, programs, history, belief, policies and
meter run unchanged. Robot MOVE uses ONLY the transitions verified strict in G1-A: floor (STAGING) -> COUNTER_LEFT /
COUNTER_RIGHT, via the application-side region place models of `prpl_audit.py` (upstream pick + sub-range place;
privileged planning on the true observation vector). Each MOVE is scored on executed truth: plan completed, final
region, grasp identity (only the target), other-object displacement < 5 mm, hand empty, collision-reverted steps.
Observation is PRIVILEGED in this slice (no calibrated PrplLab3D observation poses yet): labelled so everywhere.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from .history import SymbolicObserver
from .world import HELD, WorldPort

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[3] / "src", HERE.parents[1] / "g0", HERE.parents[1] / "g1", HERE.parents[0]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DT_STEP_S = 0.1


class PrplWorld(WorldPort):
    tier = "T2-prpl(KinDER PrplLab3D-o2; planning privileged; floor->counter only)"

    def __init__(self, binding, objects: list[str], seed: int) -> None:
        super().__init__(binding, objects)
        import prpl_audit as pa
        import g07_proxy as gp
        from household.guard import StateWriteGuard
        self.pa, self.seed = pa, int(seed)
        self.env = pa.make_env(len(objects))
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.inner = pa.inner_of(self.env)
        self.cid = self.inner.physics_client_id
        self.cube_of = {o: f"cube{i}" for i, o in enumerate(objects)}
        self.guard = StateWriteGuard(self.inner)
        for z, v in binding.zones.items():
            gp.ZONES[z] = tuple(v)
        self.proxy = gp.HumanProxy(self.cid)
        self.zone = None
        self.moves_full: list[dict] = []

    def pose(self, obj: str) -> list[float]:
        import pybullet as p
        pos, q = p.getBasePositionAndOrientation(self.inner._cubes[self.cube_of[obj]], physicsClientId=self.cid)
        return [*pos, *q]

    def _write(self, caller, poses, t) -> None:
        self.guard.set_cube_poses(caller, {self.cube_of[o]: v for o, v in poses.items()}, tick=t)
        self.obs = self.pa.obs_now(self.env)

    def set_resident_zone(self, zone: str, t: float = 0.0) -> None:
        self.zone = zone
        self.proxy.set_zone(zone)

    def place_proxy_xy(self, x, y, yaw) -> None:
        import pybullet as p
        import g07_proxy as gp
        p.resetBasePositionAndOrientation(self.proxy.body, [x, y, gp.HUMANOID_Z],
                                          p.getQuaternionFromEuler([np.pi / 2, 0, yaw]), physicsClientId=self.cid)

    def held_pose(self, zone, k=0):
        x, y, yaw = self.b.zones[zone]
        return [x + 0.3 * math.cos(yaw) + 0.12 * k, y + 0.3 * math.sin(yaw), 1.0, 0, 0, 0, 1]

    def setup(self, arrangement: dict, t: float = 0.0) -> None:
        self.held.clear()
        self.guard.set_cube_poses("scenario_setup", {self.cube_of[o]: self.b.resting_pose(pl, s)
                                                     for o, (pl, s) in arrangement.items()}, tick=-1)
        self.obs = self.pa.obs_now(self.env)
        for o, (pl, s) in arrangement.items():
            self.slot[o] = (pl, s)
            self._log(t, o, "setup")

    def resident_take(self, obj, t) -> None:
        self.held.add(obj)
        self.slot[obj] = None
        self._write("resident_executor", {obj: self.held_pose(self.zone or "STAGING_SIDE", len(self.held) - 1)}, t)
        self._log(t, obj, "resident")

    def resident_put(self, obj, placement, slot, t) -> None:
        self.held.discard(obj)
        self._write("resident_executor", {obj: self.b.resting_pose(placement, slot)}, t)
        self.slot[obj] = (placement, slot)
        self._log(t, obj, "resident")

    def resident_carry(self, obj, zone, t) -> None:
        k = sorted(self.held).index(obj) if obj in self.held else 0
        self._write("resident_executor", {obj: self.held_pose(zone, k)}, t)

    def robot_move(self, obj: str, dest: str, t: float, frame=None, plan_obs=None) -> dict:
        """plan_obs (P4 WP2): planner input vector; None = the true observation (privileged, p2-v1 default). The
        BilevelPlanningAgent is open-loop (plans once in reset; update() is not used for replanning), so execution
        feedback does not re-enter the plan."""
        from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
        pa = self.pa
        why = self.capability_check(obj, dest)
        rep = {"target": obj, "dest": dest, "source": self.placement_of(obj), "t": t, "tier": self.tier,
               "cube": self.cube_of[obj], "placed": False, "robot_time_s": 0.0}
        if why:
            rep["completion"] = why
            return rep
        before = {o: self.pose(o)[:3] for o in self.objects}
        t0 = time.time()
        m, P = self._models()
        models = pa.with_goal(m, P, self.cube_of[obj], dest)
        agent = BilevelPlanningAgent(models, seed=self.seed, **pa.AGENT_KWARGS)
        self.obs = pa.obs_now(self.env)
        try:
            agent.reset(self.obs if plan_obs is None else plan_obs, self.info)
        except BaseException as e:  # noqa: BLE001
            rep.update(completion="planning_failed", exception=f"{type(e).__name__}: {e}"[:200],
                       planning_time_s=round(time.time() - t0, 2))
            self.moves_full.append(rep)
            return rep
        rep["planning_time_s"] = round(time.time() - t0, 2)
        plan_len = len(agent._planned_actions)
        grasped, reverts, n, exit_ = [], 0, 0, "budget"
        for n in range(1, pa.STEP_BUDGET + 1):
            try:
                a = agent.step()
            except AgentFailure as e:
                exit_ = "plan_exhausted" if "Ran out" in str(e) else "agent_failure"
                n -= 1
                break
            sig = pa.robot_sig(self.inner)
            self.obs, _, term, trunc, self.info = self.env.step(a)
            agent.update(self.obs, 0.0, term or trunc, self.info)
            if float(np.max(np.abs(a[:-1]))) > 1e-4 and float(np.max(np.abs(pa.robot_sig(self.inner) - sig))) < 1e-7:
                reverts += 1
            g = self.inner._grasped_object
            if g and (not grasped or grasped[-1] != g):
                grasped.append(g)
            if frame is not None:
                frame()
            if trunc:
                exit_ = "truncated"
                break
        final = self.placement_of(obj)
        disp = {o: round(1000 * float(np.linalg.norm(np.subtract(self.pose(o)[:3], p0))), 2)
                for o, p0 in before.items() if o != obj}
        completed = exit_ == "plan_exhausted" and n == plan_len
        selective = grasped == [self.cube_of[obj]] and all(v < 5.0 for v in disp.values())
        rep.update(completion="plan_completed" if completed else exit_, plan_length=plan_len, env_steps=n,
                   robot_time_s=round(n * DT_STEP_S, 1), final_placement=final, placed=final == dest,
                   grasped_sequence=grasped, nontarget_displacement_mm=disp, reverted_steps=reverts,
                   hand_empty=self.inner._grasped_object is None,
                   full_move_strict=bool(completed and final == dest and selective and reverts == 0
                                         and self.inner._grasped_object is None),
                   exec_time_s=round(time.time() - t0 - rep["planning_time_s"], 2))
        if rep["placed"]:
            self.slot[obj] = (dest, None)
        self._log(t, obj, "robot")
        self.moves_full.append(rep)
        return rep

    def _models(self):
        """Planning models for a MOVE (p2-v1: G1-A region models, floor -> counter only)."""
        return self.pa.region_models(self.env, len(self.objects))

    def close(self) -> None:
        self.env.close()


class PrplCounterWorld(PrplWorld):
    """W11 Phase III WP1: PrplLab3D with countertop-sourced MOVEs (application-side CounterPick skill,
    experiments/w11/p3/counter_skill.py; verified strict 30/30 in the WP1 matrix at the binding's source offsets).
    Same WorldPort; non-target displacement is the MAXIMUM over the whole MOVE trajectory (strict contract)."""
    tier = "T2-prpl-counter(KinDER PrplLab3D-o2; planning privileged; counter->counter via CounterPick)"

    def _models(self):
        p3 = str(HERE.parents[1] / "p3")
        if p3 not in sys.path:
            sys.path.insert(0, p3)
        from counter_skill import counter_models
        return counter_models(self.env, len(self.objects))

    def robot_move(self, obj: str, dest: str, t: float, frame=None, **kw) -> dict:
        others = [o for o in self.objects if o != obj]
        p0 = {o: self.pose(o)[:3] for o in others}
        maxd = {o: 0.0 for o in others}
        orig = self.env.step

        def step(a):
            out = orig(a)
            for o in others:
                maxd[o] = max(maxd[o], 1000 * float(np.linalg.norm(np.subtract(self.pose(o)[:3], p0[o]))))
            return out
        self.env.step = step
        try:
            rep = super().robot_move(obj, dest, t, frame=frame, **kw)
        finally:
            self.env.step = orig
        if "full_move_strict" in rep:
            rep["max_nontarget_disp_mm"] = {o: round(v, 2) for o, v in maxd.items()}
            rep["full_move_strict"] = bool(rep["full_move_strict"] and all(v < 5.0 for v in maxd.values()))
        return rep


class PrplPrivilegedObserver(SymbolicObserver):
    tier = "T2-prpl PRIVILEGED observation (sim truth, full coverage; no calibrated observation poses)"


OVERVIEW_PRPL = {"eye": (-2.2, -1.2, 2.3), "target": (0.0, 1.0, 0.5), "fov": 62}
CLOSEUPS_PRPL = {"staging": {"eye": (-0.4, 0.0, 1.1), "target": (-0.4, 0.75, 0.0), "fov": 60},
                 "counter": {"eye": (0.3, 0.6, 1.5), "target": (0.3, 1.6, 0.8), "fov": 55}}
