"""S2-smoke G2-lite(d) (homeostasis .venv): static grasp-zone diagnostic, no env.step after the replay.

Replays dev seed 0 (scan + patched R1 agent, as in g2a) up to the observation just BEFORE the KinDER grasp step,
i.e. the robot at KinDER's own pick base pose with the cube untouched. Then, for each candidate arm config, the
robot is placed via the env's own `_set_robot_and_held_object` (which also moves the EE grasp marker), and we report:
  - which movable objects overlap the EE marker (KinDER grasps iff exactly one object overlaps on close),
  - whether robot-world collision exists (env's own `_robot_or_held_object_collision_exists`),
  - EE (tool_frame) position in the cube frame.
Candidates: KinDER's own grasp config (positive control) and cuTAMP q_grasp per seed (from g2bc.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pybullet as p

W09 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(W09)]
import p3_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3_root", type=Path, required=True)
    ap.add_argument("--pick_state", type=Path, required=True)
    ap.add_argument("--g2bc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import kinder
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from pybullet_helpers.geometry import get_pose, multiply_poses
    from pybullet_helpers.inverse_kinematics import check_body_collisions
    from p3_planner_patch import apply

    pick = json.loads(args.pick_state.read_text())["pick"]
    apply()
    kinder.register_all_environments()
    env = kinder.make(p3_run.ENV_ID)
    obs, info = env.reset(seed=0)
    for a in np.load(args.p3_root / "data" / "seed0" / "scan_actions.npy"):
        obs, *_ = env.step(a)
    models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                            num_objects=p3_run.NUM_OBJECTS)
    agent = BilevelPlanningAgent(models, seed=0, **p3_run.AGENT_KWARGS)
    agent.reset(obs, info)
    for _ in range(pick["step"] - 1):  # stop before the grasp step
        obs, _, term, trunc, info = env.step(agent.step())
        agent.update(obs, 0.0, term or trunc, info)
    assert np.allclose(obs, np.array(pick["pre_grasp_obs"]), atol=1e-6), "replay diverged from g2a pre-grasp obs"

    inner = env.unwrapped._object_centric_env
    cid = inner.physics_client_id
    base = inner.robot.get_base()
    finger = inner._robot_arm.get_finger_state()
    f = pick["pre_grasp_fields"]
    candidates = {"kinder_own_grasp_q (positive control)": [f[f"robot.joint_{i}"] for i in range(1, 8)]}
    for r in json.loads(args.g2bc.read_text()):
        if r.get("q_grasp"):
            candidates[f"cutamp_seed{r['seed']}_q_grasp"] = r["q_grasp"]
    rows = {}
    for name, q in candidates.items():
        inner._set_robot_and_held_object(base, list(q), finger)
        p.performCollisionDetection(physicsClientId=cid)
        overlap = sorted(o for o in inner._get_movable_object_names()
                         if check_body_collisions(inner._object_name_to_pybullet_id(o), inner.end_effector_viz_id,
                                                  cid, perform_collision_detection=False))
        ee = inner._robot_arm.get_end_effector_pose()
        cube = get_pose(inner._object_name_to_pybullet_id("cube0"), cid)
        ee_in_cube = multiply_poses(cube.invert(), ee)
        rows[name] = {"q": list(map(float, q)), "marker_overlaps": overlap,
                      "kinder_would_grasp": overlap == ["cube0"],
                      "robot_world_collision": bool(inner._robot_or_held_object_collision_exists()),
                      "ee_pos_world": list(map(float, ee.position)), "cube_pos_world": list(map(float, cube.position)),
                      "ee_minus_cube_world_m": list(map(float, np.subtract(ee.position, cube.position))),
                      "ee_in_cube": list(map(float, ee_in_cube.position))}
    args.out.write_text(json.dumps({"base": [base.x, base.y, base.rot], "finger_state": float(finger), "rows": rows},
                                   indent=1))
    for k, v in rows.items():
        print(k, "| overlaps", v["marker_overlaps"], "| grasp", v["kinder_would_grasp"],
              "| collision", v["robot_world_collision"], "| ee-cube", np.round(v["ee_minus_cube_world_m"], 4))


if __name__ == "__main__":
    main()
