"""W11 Phase III WP1: application-side countertop pick skill for KinDER PrplLab3D (pinned upstream untouched).

Why a new skill (evidence, upstream code read 2026-12-03): the upstream PrplLab3D `Pick` is a FLOOR skill —
  * base pose = cube - d (cos, sin)(yaw + rot), d in [0.45, 0.6]: for a countertop cube this lies inside the counter;
  * pre-grasp / descent arm paths are planned with `collision_ids=set()` (no arm-vs-counter checking), top-down;
  * only the retract to HOME is collision-checked.
The upstream `Place` (verified 9/9 strict, G1-A) reaches the counter from the FRONT: base 0.9 m in front of the target
facing +y (`get_target_robot_pose_from_parameters(target, 0.9, pi/2)`), EE orientation (-pi/2, pi, 0), pre-place 0.1 m
toward the robot, every arm segment collision-checked.

CounterPick mirrors that verified geometry (mechanism, not per-pose coordinates):
  1 navigate   base target = target_xy - d * (0, 1) + lateral * (1, 0), facing +y; collision-checked base planning
  2 approach   collision-checked plan to a front pre-grasp (target - approach_dy in y, + pre_dz in z), target included
               as an obstacle; then a straight collision-checked EE slide to the grasp pose with the target excluded
  3 close      gripper close (env grasps iff exactly one object is in the EE marker zone)
  4 lift       straight EE path up by lift_dz with the held object, collision-checked against counter + other objects
  5 retreat    straight EE path back (-y) by retreat_dy with the held object, collision-checked
  6 retract    collision-checked joint plan to HOME with the held object
Declared geometric priors: counter top height and the counter's open (-y) side, both from the fixture model (the same
constants the upstream place skill uses); no per-object coordinates. Orientation mode "front" = the upstream place EE
orientation; "top" = the upstream floor-pick orientation with a collision-checked plan (diagnostic alternative).
"""

from __future__ import annotations

import numpy as np

PHASES = ("navigate", "approach", "close", "lift", "retreat", "retract", "done")
ORI = {"front": (-np.pi / 2, np.pi, 0.0), "top": (np.pi, 0.0, np.pi / 2)}
# (base distance d [m], lateral offset [m]) per mode; derived from the IK + collision reachability scan of
# 2026-12-03 (top-down reachable collision-free only for d <= 0.65 at counter height; front at 0.55-0.95)
PARAM_RANGE = {"top": (np.array([0.53, -0.10]), np.array([0.62, 0.10])),
               "front": (np.array([0.80, -0.10]), np.array([0.95, 0.10]))}


def make_counter_pick_cls(PickCls, mode: str = "top", approach_dy: float = 0.10, pre_dz: float | None = None,
                          grasp_dz: float = 0.005, lift_dz: float = 0.06, retreat_dy: float = 0.15):
    """Subclass the upstream (closure-bound) PrplLab3D pick controller class: reuses its sim handle, joint infos and
    gripper logic; replaces base-pose sampling and the arm phases."""
    from bilevel_planning.trajectory_samplers.trajectory_sampler import TrajectorySamplingFailure
    from kinder_models.kinematic3d.constants import GRIPPER_CLOSE_THRESHOLD, HOME_JOINT_POSITIONS
    from kinder_models.kinematic3d.utils import step_toward_se2_waypoint
    from pybullet_helpers.geometry import Pose, SE2Pose
    from pybullet_helpers.inverse_kinematics import InverseKinematicsError
    from pybullet_helpers.joint import get_jointwise_difference
    from pybullet_helpers.motion_planning import (create_joint_distance_fn, remap_joint_position_plan_to_constant_distance,
                                                  remap_se2_pose_plan_to_constant_distance, run_motion_planning,
                                                  run_single_arm_mobile_base_motion_planning,
                                                  run_smooth_motion_planning_to_pose, smoothly_follow_end_effector_path)

    rpy = ORI[mode]
    lo, hi = PARAM_RANGE[mode]
    if pre_dz is None:
        pre_dz = 0.04 if mode == "top" else 0.02

    class CounterPick(PickCls):
        skill_name = f"CounterPick[{mode}]"

        def __init__(self, objects):
            super().__init__(list(objects)[:2])
            self.phase = "navigate"
            self.log: list[dict] = []

        def sample_parameters(self, x, rng):
            """Geometry-derived approach region: rejection-sample (d, lateral) so the base goal pose, with the arm in
            its current configuration, is collision-free in the planning sim (counter, lab structure, other objects).
            Falls back to an unchecked sample after 60 rejections (the planner then fails/resamples as usual)."""
            from pybullet_helpers.geometry import SE2Pose as _SE2
            from pybullet_helpers.inverse_kinematics import check_mobile_base_collisions
            self._sim.set_state(x)
            tp = x.get_object_pose(self._target.name).position
            j = list(self._sim._robot_arm.get_joint_positions()[:7])
            f = self._sim._robot_arm.get_finger_state()
            prm = None
            for _ in range(60):
                prm = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
                self._sim._set_robot_and_held_object(_SE2(tp[0] + prm[1], tp[1] - prm[0], np.pi / 2), j, f)
                if not (self._sim._robot_or_held_object_collision_exists() or
                        check_mobile_base_collisions(self._sim.robot.base, self._sim._get_collision_object_ids(),
                                                     self._sim.physics_client_id)):
                    break
            self._sim.set_state(x)
            return prm

        def reset(self, x, params):
            super().reset(x, params)
            self.phase, self.log = "navigate", []
            self._plan = None

        def terminated(self):
            return self.phase == "done"

        # ---- helpers
        def _ids(self, exclude=()):
            return self._sim._get_collision_object_ids() - set(exclude)

        def _arm_action(self, plan_name):
            target = self._plan.pop(0)
            if not self._plan:
                self._advance()
            d = get_jointwise_difference(self._joint_infos, target[:7], self._current_state.joint_positions)
            return np.array([0.0] * 3 + d + [0.0], dtype=np.float32)

        def _advance(self):
            i = PHASES.index(self.phase)
            self.log.append({"phase_done": self.phase})
            self.phase, self._plan = PHASES[i + 1], None

        def _fail(self, why):
            self.log.append({"phase_failed": self.phase, "why": why})
            raise TrajectorySamplingFailure(f"{self.skill_name} {self.phase}: {why}")

        def _remap(self, plan):
            return remap_joint_position_plan_to_constant_distance(plan, self._sim.robot.arm,
                                                                  max_distance=self._sim.config.max_action_mag / 2)

        def _exec_valid(self, plan) -> tuple[bool, int]:
            """Execution-consistent validation in the PLANNING sim: replay the remapped joint plan exactly as the env
            steps it (jointwise delta, clip to max_action_mag and joint limits, per-step interpolation at
            max_collision_check_step, robot + held-object collision test). Returns (ok, first bad index)."""
            import math
            sim, arm = self._sim, self._sim.robot.arm
            base = sim.robot.get_base()
            q = np.asarray(arm.get_joint_positions()[:7], dtype=float)
            q0, f0 = q.copy(), sim._robot_arm.get_finger_state()
            m, step = sim.config.max_action_mag, sim.config.max_collision_check_step
            lo_l, hi_l = sim._robot_arm.joint_lower_limits[:7], sim._robot_arm.joint_upper_limits[:7]
            ok, bad = True, -1
            for k, target in enumerate(plan):
                d = np.clip(np.asarray(get_jointwise_difference(self._joint_infos, list(target[:7]), list(q))), -m, m)
                nq = np.clip(q + d, lo_l, hi_l)
                n = 1 if step is None else max(1, math.ceil(float(np.max(np.abs(nq - q))) / step))
                for i in range(1, n + 1):
                    sim._set_robot_and_held_object(base, list(q + i / n * (nq - q)), f0)
                    if sim._robot_or_held_object_collision_exists():
                        ok, bad = False, k
                        break
                if not ok:
                    break
                q = nq
            sim._set_robot_and_held_object(base, list(q0), f0)
            return ok, bad

        def _plan_valid(self, make, what):
            """Try planner seeds 0..4; accept the first plan whose remapped form passes execution-consistent
            validation. Rejections are logged (mechanism: path-check resolution mismatch planner vs env)."""
            rej = []
            for seed in range(5):
                self._sim.set_state(self._current_state)
                raw = make(seed)
                if raw is None:
                    rej.append({"seed": seed, "why": "no plan"})
                    continue
                plan = self._remap(raw)[1:]
                self._sim.set_state(self._current_state)
                ok, bad = self._exec_valid(plan)
                if ok:
                    if rej:
                        self.log.append({"validated_after_rejections": what, "rejected": rej})
                    return plan
                rej.append({"seed": seed, "why": f"collision at step {bad}/{len(plan)}"})
            self.log.append({"validation_failed": what, "rejected": rej})
            self._fail(f"{what}: no execution-valid plan in 5 seeds")

        def _ee_path(self, poses, held, seed=0):
            arm = self._sim.robot.arm
            kw = {}
            if held:
                kw = dict(held_object=self._sim._grasped_object_id,
                          base_link_to_held_obj=self._sim._grasped_object_transform)
            excl = {self._sim._grasped_object_id} if held else {self._sim._object_name_to_pybullet_id(self._target.name)}
            try:
                return smoothly_follow_end_effector_path(
                    arm, poses, initial_joints=arm.get_joint_positions(), collision_ids=self._ids(excl), seed=seed,
                    joint_distance_fn=create_joint_distance_fn(arm), max_smoothing_iters_per_step=1,
                    include_start=False, **kw)
            except InverseKinematicsError:
                return None

        # ---- controller
        def step(self):
            x = self._current_state
            if self.phase == "navigate":
                if self._plan is None:
                    self._sim.set_state(x)
                    tp = x.get_object_pose(self._target.name).position
                    d, lat = float(self.params_[0]), float(self.params_[1])
                    goal = SE2Pose(tp[0] + lat, tp[1] - d, np.pi / 2)
                    plan = None
                    for seed in range(5):
                        self._sim.set_state(x)
                        plan = run_single_arm_mobile_base_motion_planning(
                            self._sim.robot, self._sim.robot.base.get_pose(), goal,
                            collision_bodies=self._ids(), seed=seed)
                        if plan is not None:
                            break
                    if plan is None:
                        self._fail("base motion planning failed")
                    self._plan = remap_se2_pose_plan_to_constant_distance(
                        plan, max_distance=self._sim.config.max_action_mag)[1:]
                    self.log.append({"base_goal": [round(goal.x, 3), round(goal.y, 3), round(goal.rot, 3)]})
                    if not self._plan:
                        self._advance()
                        return np.zeros(11, dtype=np.float32)
                delta, exhausted = step_toward_se2_waypoint(x.base_pose, self._plan, self._sim.config.max_action_mag)
                if exhausted:
                    self._advance()
                return np.array(delta + [0.0] * 7 + [0.0], dtype=np.float32)

            if self.phase == "approach":
                if self._plan is None:
                    self._sim.set_state(x)
                    cp = x.get_object_pose(self._target.name).position
                    dy = approach_dy if mode == "front" else 0.0
                    dz = pre_dz
                    pre = Pose.from_rpy((cp[0], cp[1] - dy, cp[2] + grasp_dz + dz), rpy)
                    grasp = Pose.from_rpy((cp[0], cp[1], cp[2] + grasp_dz), rpy)
                    arm = self._sim.robot.arm

                    def make(seed):
                        try:
                            p1 = run_smooth_motion_planning_to_pose(pre, arm, collision_ids=self._ids(), seed=seed,
                                                                    end_effector_frame_to_plan_frame=Pose.identity(),
                                                                    max_candidate_plans=1, max_time=10.0)
                        except InverseKinematicsError:
                            return None
                        if p1 is None:
                            return None
                        arm.set_joints(p1[-1])
                        p2 = self._ee_path([pre, grasp], held=False, seed=seed)
                        return None if p2 is None else p1 + p2
                    self._plan = self._plan_valid(make, "approach")
                    self.log.append({"pre_grasp": [round(v, 3) for v in pre.position],
                                     "grasp": [round(v, 3) for v in grasp.position]})
                return self._arm_action("approach")

            if self.phase == "close":
                g = self._get_current_gripper_state()
                if g > GRIPPER_CLOSE_THRESHOLD and np.isclose(g, self._last_gripper_state, atol=0.02):
                    self._advance()
                self._last_gripper_state = g
                return np.array([0.0] * 10 + [-1.0], dtype=np.float32)

            if self.phase in ("lift", "retreat"):
                if self._plan is None:
                    self._sim.set_state(x)
                    if self._sim._grasped_object_id is None:
                        self._fail("nothing grasped after close")
                    ee = self._sim.robot.arm.get_end_effector_pose()
                    p0 = np.array(ee.position)
                    off = np.array([0.0, 0.0, lift_dz]) if self.phase == "lift" else np.array([0.0, -retreat_dy, 0.0])
                    q_start = self._sim.robot.arm.get_joint_positions()

                    def make(seed):
                        self._sim.robot.arm.set_joints(q_start)
                        p = self._ee_path([ee, Pose(tuple(p0 + off), ee.orientation)], held=True, seed=seed)
                        return None if p is None else [q_start] + p
                    if self.phase == "retreat":
                        try:
                            self._plan = self._plan_valid(make, "retreat")
                        except TrajectorySamplingFailure:
                            # straight back-off blocked (e.g. elbow vs counter): the validated collision-checked
                            # retract to HOME below is the retreat (logged; strict contract unchanged)
                            self.log.append({"retreat": "straight path invalid -> validated retract only"})
                            self._advance()
                            return np.zeros(11, dtype=np.float32)
                    else:
                        self._plan = self._plan_valid(make, self.phase)
                    if not self._plan:
                        self._advance()
                        return np.zeros(11, dtype=np.float32)
                return self._arm_action(self.phase)

            if self.phase == "retract":
                if self._plan is None:
                    self._sim.set_state(x)
                    gid, gtf = self._sim._grasped_object_id, self._sim._grasped_object_transform
                    q_start = self._sim.robot.arm.get_joint_positions()

                    def make(seed):
                        return run_motion_planning(self._sim.robot.arm, initial_positions=q_start,
                                                   target_positions=HOME_JOINT_POSITIONS.tolist(),
                                                   collision_bodies=self._ids({gid}), seed=seed,
                                                   physics_client_id=self._sim.physics_client_id, held_object=gid,
                                                   base_link_to_held_obj=gtf)
                    self._plan = self._plan_valid(make, "retract")
                    if not self._plan:
                        self._advance()
                        return np.zeros(11, dtype=np.float32)
                return self._arm_action("retract")
            raise ValueError(f"invalid phase {self.phase}")

        @property
        def params_(self):
            return self._current_params

    CounterPick.__name__ = f"CounterPick_{mode}"
    return CounterPick


def counter_models(env, n_cubes: int, mode: str = "top"):
    """G1-A application-side region models (prpl_audit.region_models: OnCounterLeft/Right, PlaceLeft/Right,
    PickCounterLeft/Right) with the PickCounter controllers replaced by CounterPick. Symbolic operators unchanged."""
    import dataclasses

    import prpl_audit as pa
    from bilevel_planning.structs import LiftedParameterizedController, LiftedSkill
    from gymnasium.spaces import Box
    from kinder_bilevel_planning.env_models.kinematic3d import prpl3d as pm

    m, P = pa.region_models(env, n_cubes)
    base = pm.create_bilevel_planning_models(env.observation_space, env.action_space, num_objects=n_cubes)
    PickCls = {s.operator.name: s for s in base.skills}["Pick"].controller.controller_cls
    CP = make_counter_pick_cls(PickCls, mode=mode)
    lo, hi = PARAM_RANGE[mode]
    skills = set()
    for s in m.skills:
        if s.operator.name.startswith("PickCounter"):
            c = s.controller
            s = LiftedSkill(s.operator, LiftedParameterizedController(c.variables, CP, Box(lo, hi)))
        skills.add(s)
    return dataclasses.replace(m, skills=skills), P
