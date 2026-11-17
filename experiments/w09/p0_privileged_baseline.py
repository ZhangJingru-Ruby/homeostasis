"""W09 P0-c privileged KinDER bilevel-planner baseline (spec 2026-11-17 p0-unblock, task 6).

PRIVILEGED reference row of the W09 2x2 table: the planner receives KinDER's full
object-centric observation vector (true cube + shelf poses). Logic ported from
W07 experiments/E0B/run_e0b.py; public kinder / kinder-bilevel-planning APIs only,
no planner changes. Differences from W07: seeds 0-2 with agent seed = env seed;
success = env `terminated` (goal_reached) only (W07 also counted `truncated`);
records an overview | base | wrist video for visualization.

Usage (from code/homeostasis):
  .venv/bin/python experiments/w09/p0_privileged_baseline.py --out <dir> [--seeds 0 1 2]
"""

import argparse
import json
import subprocess
import time
import traceback
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
NUM_OBJECTS = 1
MAX_EVAL_STEPS = 500
AGENT_KWARGS = dict(max_abstract_plans=10, samples_per_step=3, max_skill_horizon=1000,
                    heuristic_name="hff", planning_timeout=60.0)  # identical to W07 E0-B
VIDEO_FPS = 20


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def camera_strip(env) -> np.ndarray:
    inner = env.unwrapped._object_centric_env  # visualization only
    return np.concatenate([inner.render(), inner.render_base_camera(),
                           inner.render_ee_camera()], axis=1)


def run_seed(seed: int, out: Path) -> dict:
    import kinder
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models

    res = {"seed": seed, "env_id": ENV_ID, "agent": {**AGENT_KWARGS, "seed": seed},
           "state_source": "privileged_object_centric_observation"}
    env, writer, t0 = None, None, time.time()
    try:
        kinder.register_all_environments()
        env = kinder.make(ENV_ID, render_mode="rgb_array")
        models = create_bilevel_planning_models("shelf3d", env.observation_space,
                                                env.action_space, num_objects=NUM_OBJECTS)
        agent = BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)
        obs, info = env.reset(seed=seed)
        writer = imageio.get_writer(out / f"seed{seed}_overview_base_wrist.mp4", fps=VIDEO_FPS,
                                    codec="libx264", quality=7, macro_block_size=8)
        frame = camera_strip(env)
        writer.append_data(frame)
        imageio.imwrite(out / f"seed{seed}_reset.png", frame)
        t_plan = time.time()
        try:
            agent.reset(obs, info)
            res["plan_found"] = True
        except BaseException as e:  # noqa: BLE001 - AgentFailure derives from BaseException
            res.update(plan_found=False, outcome="planner_failure",
                       exception=f"{type(e).__name__}: {e}")
            return res
        finally:
            res["planning_time_s"] = round(time.time() - t_plan, 3)
        terminated = truncated = False
        reason, n = "max_eval_steps", 0
        t_exec = time.time()
        for n in range(1, MAX_EVAL_STEPS + 1):
            try:
                action = agent.step()
            except AgentFailure as e:
                reason = f"agent_plan_exhausted: {e}"
                break
            obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, reward, terminated or truncated, info)
            writer.append_data(camera_strip(env))
            if terminated or truncated:
                reason = "terminated" if terminated else "truncated"
                break
        final = camera_strip(env)
        imageio.imwrite(out / f"seed{seed}_final.png", final)
        res.update(steps=n, execution_time_s=round(time.time() - t_exec, 3),
                   terminated=bool(terminated), truncated=bool(truncated),
                   loop_exit_reason=reason, success=bool(terminated),
                   outcome="success" if terminated else "execution_or_step_limit_failure")
    except BaseException as e:  # noqa: BLE001
        res.update(outcome="env_error", exception=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc())
    finally:
        res["wall_clock_s"] = round(time.time() - t0, 3)
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    results = []
    for seed in args.seeds:
        r = run_seed(seed, args.out)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "traceback"}), flush=True)
    meta = {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p0-unblock.md",
            "w07_reference": "seed 0: success, 210 steps, 41.6 s planning (Mac arm64)",
            "homeostasis_head": git_head(root),
            "kindergarden_head": git_head(root.parent / "kindergarden"),
            "kinder_baselines_head": git_head(root.parent / "kinder-baselines")}
    (args.out / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))


if __name__ == "__main__":
    main()
