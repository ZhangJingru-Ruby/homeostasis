"""W11 Phase II G1-A: PrplLab3D source -> destination capability audit (privileged planning diagnostic, $0).

Upstream (pinned, read-only) facts read from code before this script was written:
  * kinder_bilevel_planning prpl3d models: Pick pre = {HandEmpty, OnGround(target)}; Place targets ONE countertop region
    (x = fixture_x + 1.3 + U(-0.3, 0.3), y = fixture_y - 0.4 + U(-0.1, 0.1), z = Countertop1 top); OnFixture = z > 0.5
    and not grasped (region-agnostic); goal = every cube OnFixture.
  * kinder PrplLab3D: `_get_surfaces_supporting_object` always allows release (no placement validity check).
Application-side additions (process-scoped, no upstream edit): predicates OnCounterLeft / OnCounterRight (x relative to
the counter centre, as seen from the robot home facing +y), PlaceLeft / PlaceRight (upstream place controller with the
x-offset sampled in a sub-range), PickCounterLeft / PickCounterRight (upstream pick controller, precondition OnFixture +
region instead of OnGround). The evaluator below reads simulator truth only to SCORE attempts.

Transitions (cube0 = target, cube1 = other object):
  T1 floor -> counter (upstream models, targeted goal)    T2L / T2R floor -> counter LEFT / RIGHT
  T3a counter LEFT -> RIGHT (other cube on the floor)     T3b counter LEFT -> RIGHT (other cube on counter RIGHT)
  T3c counter RIGHT -> LEFT                                T4 counter LEFT -> floor (no floor-place operator: expected fail)
  python experiments/w11/p2/prpl_audit.py --out <dir> --seeds 100 101 102 [--frames]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parents[0] / "g0"), str(HERE)]

AGENT_KWARGS = dict(max_abstract_plans=10, samples_per_step=3, max_skill_horizon=1000, heuristic_name="hff",
                    planning_timeout=60.0)  # == W09 / G0
STEP_BUDGET = 800
LEFT_X, RIGHT_X = (-0.30, -0.10), (0.10, 0.30)     # x-offset sub-ranges from the counter centre (upstream: +-0.3)
COUNTER_DX, COUNTER_DY = 1.3, -0.4                 # upstream parameterized_skills constants (counter centre)
TRANSITIONS = ("T1", "T2L", "T2R", "T3a", "T3b", "T3c", "T4")


# ------------------------------------------------------------------ env helpers
def make_env(n: int = 2):
    import kinder
    kinder.register_all_environments()
    return kinder.make(f"kinder/PrplLab3D-o{n}-v0", render_mode="rgb_array", allow_state_access=True)


def inner_of(env):
    return env.unwrapped._object_centric_env


def obs_now(env):
    return np.asarray(env.observation_space.vectorize(inner_of(env)._get_obs()), dtype=np.float32)


def counter_frame(inner) -> dict:
    import pybullet as p
    pos, _ = p.getBasePositionAndOrientation(inner._lab_id, physicsClientId=inner.physics_client_id)
    cx, cy = pos[0] + COUNTER_DX, pos[1] + COUNTER_DY
    return {"cx": cx, "cy": cy, "top_z": float(inner._counter_top_z)}


def cube_pose(inner, name):
    import pybullet as p
    pos, q = p.getBasePositionAndOrientation(inner._cubes[name], physicsClientId=inner.physics_client_id)
    return list(pos), list(q)


def set_cube(inner, name, xyz):
    from pybullet_helpers.geometry import Pose, set_pose
    inner._check_state_access()
    set_pose(inner._cubes[name], Pose(tuple(map(float, xyz)), (0.0, 0.0, 0.0, 1.0)), inner.physics_client_id)


def region_of(inner, name) -> str:
    """Evaluator-only region classifier on simulator truth."""
    (x, y, z), _ = cube_pose(inner, name)
    cf = counter_frame(inner)
    hz = inner.config.block_half_extents[2]
    if inner._grasped_object == name:
        return "HELD"
    if abs(z - hz) < 0.01:
        return "FLOOR"
    if abs(z - (cf["top_z"] + hz)) < 0.02 and abs(y - cf["cy"]) <= 0.2:
        if cf["cx"] - 0.35 <= x < cf["cx"]:
            return "COUNTER_LEFT"
        if cf["cx"] <= x <= cf["cx"] + 0.35:
            return "COUNTER_RIGHT"
        return "COUNTER_OTHER"
    return "OTHER"


def robot_sig(inner):
    b = inner.robot.get_base()
    return np.array([b.x, b.y, b.rot, *inner._robot_arm.get_joint_positions()[:7]], dtype=float)


# ------------------------------------------------------------------ application-side region models
def region_models(env, n_cubes: int):
    from bilevel_planning.structs import LiftedSkill, RelationalAbstractGoal, RelationalAbstractState
    from gymnasium.spaces import Box
    from kinder.envs.kinematic3d.object_types import Kinematic3DCuboidType, Kinematic3DFixtureType
    from kinder.envs.kinematic3d.prpl3d import Kinematic3DRobotType
    from kinder_bilevel_planning.env_models.kinematic3d import prpl3d as pm
    from bilevel_planning.structs import LiftedParameterizedController
    from relational_structs import GroundAtom, LiftedAtom, LiftedOperator, Predicate, Variable

    base = pm.create_bilevel_planning_models(env.observation_space, env.action_space, num_objects=n_cubes)
    preds = {p.name: p for p in base.predicates}
    OnFixture, OnGround, Holding, HandEmpty = (preds[k] for k in ("OnFixture", "OnGround", "Holding", "HandEmpty"))
    OnLeft = Predicate("OnCounterLeft", [Kinematic3DCuboidType])
    OnRight = Predicate("OnCounterRight", [Kinematic3DCuboidType])
    skills = {s.operator.name: s for s in base.skills}
    pick_lpc, place_lpc = skills["Pick"].controller, skills["Place"].controller
    PickCls, PlaceCls = pick_lpc.controller_cls, place_lpc.controller_cls

    def place_sub(lo_hi):
        class PlaceSub(PlaceCls):
            def sample_parameters(self, x, rng):
                return np.array([rng.uniform(*lo_hi), rng.uniform(-0.1, 0.1)])
        PlaceSub.__name__ = f"Place_{lo_hi[0]:+.2f}_{lo_hi[1]:+.2f}"
        return PlaceSub

    class PickCounterCls(PickCls):
        """Upstream pick controller; operator carries the fixture variable, the controller uses (robot, target)."""
        def __init__(self, objects):
            super().__init__(list(objects)[:2])

        def sample_parameters(self, x, rng):
            """Repair R1 (application-side): upstream samples rot in yaw +- pi/4, i.e. the base stands along the
            object's own x axis, which for a countertop object puts the base inside the counter. Here the approach
            line points from the open floor (-y side of the counter run) to the object, for any object yaw."""
            yaw = x.get_object_pose(self.objects[1].name).to_se2().rot
            rot = (np.pi / 2 - yaw) + rng.uniform(-np.pi / 8, np.pi / 8)
            return np.array([rng.uniform(0.45, 0.6), (rot + np.pi) % (2 * np.pi) - np.pi])

    def abstractor(x):
        a = base.state_abstractor(x)
        atoms = set(a.atoms)
        lab = x.get_objects(Kinematic3DFixtureType)[0]
        cx = x.get(lab, "pose_x") + COUNTER_DX
        for c in x.get_objects(Kinematic3DCuboidType):
            if c.name != x.grasped_object and x.get(c, "pose_z") > 0.5:
                atoms.add(GroundAtom(OnLeft if x.get(c, "pose_x") < cx else OnRight, [c]))
        return RelationalAbstractState(atoms, a.objects)

    r, t, f = (Variable("?robot", Kinematic3DRobotType), Variable("?target", Kinematic3DCuboidType),
               Variable("?fixture", Kinematic3DFixtureType))
    ops = [LiftedSkill(skills["Pick"].operator, pick_lpc)]   # floor pick, upstream
    for nm, reg, lo_hi in (("Left", OnLeft, LEFT_X), ("Right", OnRight, RIGHT_X)):
        ops.append(LiftedSkill(
            LiftedOperator(f"Place{nm}", [r, t, f], preconditions={LiftedAtom(Holding, [r, t])},
                           add_effects={LiftedAtom(HandEmpty, [r]), LiftedAtom(OnFixture, [t, f]), LiftedAtom(reg, [t])},
                           delete_effects={LiftedAtom(Holding, [r, t])}),
            LiftedParameterizedController([r, t, f], place_sub(lo_hi), Box(np.array([lo_hi[0], -0.1]),
                                                                            np.array([lo_hi[1], 0.1])))))
        ops.append(LiftedSkill(
            LiftedOperator(f"PickCounter{nm}", [r, t, f],
                           preconditions={LiftedAtom(HandEmpty, [r]), LiftedAtom(OnFixture, [t, f]), LiftedAtom(reg, [t])},
                           add_effects={LiftedAtom(Holding, [r, t])},
                           delete_effects={LiftedAtom(HandEmpty, [r]), LiftedAtom(OnFixture, [t, f]),
                                           LiftedAtom(reg, [t])}),
            LiftedParameterizedController([r, t, f], PickCounterCls, pick_lpc.params_space)))
    m = dataclasses.replace(base, predicates=set(base.predicates) | {OnLeft, OnRight}, state_abstractor=abstractor,
                            skills=set(ops))
    return m, {"OnLeft": OnLeft, "OnRight": OnRight, "OnGround": OnGround, "OnFixture": OnFixture,
               "HandEmpty": HandEmpty, "RelationalAbstractGoal": RelationalAbstractGoal, "GroundAtom": GroundAtom}


def with_goal(models, P, target: str, goal: str, keep: dict | None = None):
    """keep {cube: region}: repair R2 (application-side) — frame conditions so the planner may not leave a non-target
    object anywhere else (the upstream goal constrains only the target)."""
    GA, RAG = P["GroundAtom"], P["RelationalAbstractGoal"]
    region_pred = {"FLOOR": "OnGround", "COUNTER_LEFT": "OnLeft", "COUNTER_RIGHT": "OnRight"}

    def goal_deriver(x):
        robot, cube = x.get_object_from_name("robot"), x.get_object_from_name(target)
        lab = x.get_object_from_name("prpl_lab")
        atoms = {GA(P["HandEmpty"], [robot])}
        for other, reg in (keep or {}).items():
            atoms.add(GA(P[region_pred[reg]], [x.get_object_from_name(other)]))
        if goal == "COUNTER":
            atoms.add(GA(P["OnFixture"], [cube, lab]))
        elif goal == "COUNTER_LEFT":
            atoms.add(GA(P["OnLeft"], [cube]))
        elif goal == "COUNTER_RIGHT":
            atoms.add(GA(P["OnRight"], [cube]))
        elif goal == "FLOOR":
            atoms.add(GA(P["OnGround"], [cube]))
        return RAG(atoms, models.state_abstractor)
    return dataclasses.replace(models, goal_deriver=goal_deriver)


def upstream_targeted(env, target: str):
    from kinder_bilevel_planning.env_models.kinematic3d import prpl3d as pm
    base = pm.create_bilevel_planning_models(env.observation_space, env.action_space, num_objects=len(inner_of(env)._cubes))
    P = {p.name: p for p in base.predicates}
    from bilevel_planning.structs import RelationalAbstractGoal
    from relational_structs import GroundAtom
    return with_goal(base, {"OnFixture": P["OnFixture"], "HandEmpty": P["HandEmpty"], "OnGround": P["OnGround"],
                            "GroundAtom": GroundAtom, "RelationalAbstractGoal": RelationalAbstractGoal}, target, "COUNTER")


# ------------------------------------------------------------------ one attempt
SPEC = {  # transition: (source setup, goal, other-cube setup, model family)
    "T1": ("FLOOR", "COUNTER", "FLOOR", "upstream"),
    "T2L": ("FLOOR", "COUNTER_LEFT", "FLOOR", "region"),
    "T2R": ("FLOOR", "COUNTER_RIGHT", "FLOOR", "region"),
    "T3a": ("COUNTER_LEFT", "COUNTER_RIGHT", "FLOOR", "region"),
    "T3b": ("COUNTER_LEFT", "COUNTER_RIGHT", "COUNTER_RIGHT", "region"),
    "T3c": ("COUNTER_RIGHT", "COUNTER_LEFT", "FLOOR", "region"),
    "T4": ("COUNTER_LEFT", "FLOOR", "FLOOR", "region"),
}


def setup_xyz(inner, region: str, slot: float) -> list[float] | None:
    cf, hz = counter_frame(inner), inner.config.block_half_extents[2]
    if region == "COUNTER_LEFT":
        return [cf["cx"] - slot, cf["cy"], cf["top_z"] + hz + 0.001]
    if region == "COUNTER_RIGHT":
        return [cf["cx"] + slot, cf["cy"], cf["top_z"] + hz + 0.001]
    return None  # FLOOR: keep the env's sampled floor pose


def attempt(tr: str, seed: int, out: Path, frames: bool = False, keep_others: bool = False) -> dict:
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    src, goal, other, fam = SPEC[tr]
    rec = {"transition": tr, "seed": seed, "source": src, "destination": goal, "other_cube": other, "models": fam,
           "repair_R2_keep_others": keep_others,
           "provenance": "privileged planning (true obs vector); evaluator reads sim truth"}
    env = make_env(2)
    t_all = time.time()
    try:
        obs, info = env.reset(seed=seed)
        inner = inner_of(env)
        if setup_xyz(inner, src, 0.2):
            set_cube(inner, "cube0", setup_xyz(inner, src, 0.2))
        if setup_xyz(inner, other, 0.22):
            set_cube(inner, "cube1", setup_xyz(inner, other, 0.22))
        obs = obs_now(env)
        rec["setup"] = {"cube0": region_of(inner, "cube0"), "cube1": region_of(inner, "cube1"),
                        "counter": counter_frame(inner)}
        pose_before = {c: cube_pose(inner, c)[0] for c in ("cube0", "cube1")}
        if fam == "upstream":
            models = upstream_targeted(env, "cube0")
        else:
            m, P = region_models(env, 2)
            models = with_goal(m, P, "cube0", goal, keep={"cube1": rec["setup"]["cube1"]} if keep_others else None)
        x0 = models.observation_to_state(obs)
        g = models.goal_deriver(x0)
        rec["goal_atoms"] = sorted(str(a) for a in g.atoms)
        rec["goal_true_at_start"] = bool(g.check_state(x0))
        rec["start_atoms"] = sorted(str(a) for a in models.state_abstractor(x0).atoms)
        agent = BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)
        t = time.time()
        try:
            agent.reset(obs, info)
            rec.update(plan_found=True, planning_s=round(time.time() - t, 2), plan_length=len(agent._planned_actions),
                       abstract_plan=[str(s) for s in getattr(agent, "_current_plan_abstract", [])][:6])
        except BaseException as e:  # noqa: BLE001
            rec.update(plan_found=False, planning_s=round(time.time() - t, 2), failure=f"planning: {type(e).__name__}: {e}"[:300])
            return rec
        grasped, reverts, n, exit_ = [], 0, 0, "budget"
        fr = []
        t = time.time()
        for n in range(1, STEP_BUDGET + 1):
            try:
                a = agent.step()
            except AgentFailure as e:
                exit_ = "plan_exhausted" if "Ran out" in str(e) else f"agent_failure: {e}"[:120]
                n -= 1
                break
            before = robot_sig(inner)
            obs, _, term, trunc, info = env.step(a)
            agent.update(obs, 0.0, term or trunc, info)
            moved = float(np.max(np.abs(robot_sig(inner) - before)))
            if float(np.max(np.abs(a[:-1]))) > 1e-4 and moved < 1e-7:
                reverts += 1
            if inner._grasped_object and (not grasped or grasped[-1] != inner._grasped_object):
                grasped.append(inner._grasped_object)
            if frames and n % 6 == 0:
                fr.append(np.asarray(inner.render())[..., :3])
            if trunc:
                exit_ = "truncated"
                break
        rec.update(exec_s=round(time.time() - t, 2), executed=n, loop_exit=exit_, reverted_steps=reverts,
                   grasped_sequence=grasped)
        after = {c: cube_pose(inner, c)[0] for c in ("cube0", "cube1")}
        rec["final_region"] = {c: region_of(inner, c) for c in ("cube0", "cube1")}
        rec["other_displacement_mm"] = round(1000 * float(np.linalg.norm(np.subtract(after["cube1"], pose_before["cube1"]))), 2)
        rec["target_displacement_m"] = round(float(np.linalg.norm(np.subtract(after["cube0"], pose_before["cube0"]))), 3)
        rec["hand_empty_end"] = inner._grasped_object is None
        rec["env_goal_flag"] = bool(inner.goal_reached())
        completed = exit_ == "plan_exhausted" and n == rec["plan_length"]
        placed = rec["final_region"]["cube0"] == goal or (goal == "COUNTER" and rec["final_region"]["cube0"].startswith("COUNTER"))
        rec["plan_completed"] = completed
        rec["placement_ok"] = bool(placed)
        rec["selective"] = grasped == ["cube0"] and rec["other_displacement_mm"] < 5.0
        rec["full_move_strict"] = bool(completed and placed and rec["selective"] and rec["hand_empty_end"] and reverts == 0)
        rec["failure"] = None if rec["full_move_strict"] else (
            "not_completed" if not completed else "wrong_placement" if not placed else
            "not_selective" if not rec["selective"] else "hand_not_empty" if not rec["hand_empty_end"] else
            "reverted_steps")
        if fr:
            import imageio.v2 as imageio
            imageio.mimsave(out / f"{tr}_s{seed}.gif", [f[::2, ::2] for f in fr], duration=0.12, loop=0)
    except BaseException as e:  # noqa: BLE001
        rec["failure"] = f"exception: {type(e).__name__}: {e}"[:300]
        rec["traceback"] = traceback.format_exc()[-1500:]
    finally:
        rec["wall_s"] = round(time.time() - t_all, 2)
        env.close()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--transitions", nargs="+", default=list(TRANSITIONS))
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--keep-others", action="store_true", help="repair R2: frame conditions for non-target objects")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for tr in a.transitions:
        for s in a.seeds:
            r = attempt(tr, s, a.out, frames=a.frames and s == a.seeds[0], keep_others=a.keep_others)
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("transition", "seed", "plan_found", "plan_length", "loop_exit",
                                                    "final_region", "selective", "reverted_steps", "full_move_strict",
                                                    "failure", "goal_true_at_start", "wall_s")}), flush=True)
            (a.out / "attempts.jsonl").write_text("\n".join(json.dumps(x, default=float) for x in rows) + "\n")


if __name__ == "__main__":
    main()
