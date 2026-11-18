"""S2-smoke G2-lite(a) (homeostasis .venv): replay P3 arm R1 (privileged, D1-patched KinDER bilevel) on dev seed 0
and record the KinDER pick state: the observation just before the step where `robot.grasp_active` first becomes 1
(base SE2, arm q, cube pose, shelf pose), plus the full plan_actions_sha256 (must equal P3's).
Mirrors experiments/w09/p3_run.py::run_arm for R1 (same AGENT_KWARGS, scan replay, patch), minus the video.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

W09 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(W09)]
import p3_run  # noqa: E402  (sets sys.path to this worktree's src/ and experiments/w09)

P3_SHA = "8fe33a4f954773ca855df5a0ad21fd0c63ff730409754134bc1ad9520a553438"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3_root", type=Path, required=True, help="experiments/P3/dev")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import kinder
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from homeostasis.perception.perceived_state import field_index
    from p3_planner_patch import apply

    patch = apply()
    kinder.register_all_environments()
    env = kinder.make(p3_run.ENV_ID)
    obs, info = env.reset(seed=args.seed)
    for a in np.load(args.p3_root / "data" / f"seed{args.seed}" / "scan_actions.npy"):
        obs, _, term, trunc, info = env.step(a)
        assert not (term or trunc)
    idx = field_index(env.observation_space)
    models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                            num_objects=p3_run.NUM_OBJECTS)
    agent = BilevelPlanningAgent(models, seed=args.seed, **p3_run.AGENT_KWARGS)
    agent.reset(obs, info)

    def fields(o: np.ndarray) -> dict:
        return {f"{a}.{b}": float(o[i]) for (a, b), i in idx.items()}

    pick, terminated, n, reason = None, False, 0, "max_eval_steps"
    for n in range(1, p3_run.MAX_EVAL_STEPS + 1):
        try:
            action = agent.step()
        except AgentFailure as e:
            reason = f"plan_exhausted: {e}"
            break
        prev = obs
        obs, _, terminated, truncated, info = env.step(action)
        agent.update(obs, 0.0, terminated or truncated, info)
        if pick is None and obs[idx[("robot", "grasp_active")]] > 0.5:
            pick = {"step": n, "pre_grasp_obs": prev.tolist(), "pre_grasp_fields": fields(prev),
                    "at_grasp_fields": fields(obs)}
        if terminated or truncated:
            reason = "terminated" if terminated else "truncated"
            break
    sha = hashlib.sha256(np.stack(agent._planned_actions).tobytes()).hexdigest()
    res = {"seed": args.seed, "arm": "R1 (privileged, D1 patch)", "planner_patch": patch, "steps": n,
           "loop_exit": reason, "success": bool(terminated), "plan_actions_sha256": sha,
           "sha_matches_p3": sha == P3_SHA, "pick": pick}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    f = pick["pre_grasp_fields"] if pick else {}
    print(json.dumps({"sha_matches_p3": res["sha_matches_p3"], "success": res["success"], "steps": n,
                      "grasp_step": pick and pick["step"],
                      "base": [f.get("robot.pos_base_x"), f.get("robot.pos_base_y"), f.get("robot.pos_base_rot")],
                      "cube": [f.get("cube0.pose_x"), f.get("cube0.pose_y"), f.get("cube0.pose_z")],
                      "shelf": [f.get("shelf.pose_x"), f.get("shelf.pose_y"), f.get("shelf.pose_z")]}))


if __name__ == "__main__":
    main()
