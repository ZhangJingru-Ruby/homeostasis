"""W09 E1 KinDER planner tolerance map (spec 2026-11-18 e1-tolerance-map, approved: Q1 R1, Q2 yes, Q3 yes).

The real env always holds the TRUE default shelf. Only the planner's belief is perturbed:
  z, x, y  -> obs shelf pose_{x,y,z} += d AND planner-sim config shelf_pose += d (as a perception error would)
  s, h, w, d, support -> planner-sim Shelf3DEnvConfig field += d (the obs has no shelf-dimension features)
Arm = P3 R1 protocol: reset(seed) -> replay cached D6r2 scan actions -> privileged obs -> plan -> execute,
D1 place-z patch on, AGENT_KWARGS unchanged. Evaluator-only instrumentation counts reverted (colliding)
motion steps in the real env and logs grasp / release / release gap; it does not change behavior.

Usage (venv):
  python experiments/w09/e1_tolerance.py run --out <E1> --grid A1|A2 [--seeds 0 1 2] [--workers 12]
  python experiments/w09/e1_tolerance.py video --out <E1> --cells z+5 s-2 ... [--seeds 0]
  python experiments/w09/e1_tolerance.py summarize --out <E1>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "w09")]

from p3_run import AGENT_KWARGS, ENV_ID, MAX_EVAL_STEPS, NUM_OBJECTS, VIDEO_FPS  # noqa: E402

P3_DEV = ROOT.parents[1] / "weeks" / "W09_2026-11-23_perception-integration" / "experiments" / "P3" / "dev"
POSE_AXES = {"x": 0, "y": 1, "z": 2}
CFG_FIELDS = {"s": "shelf_spacing", "h": "shelf_height", "w": "shelf_width", "d": "shelf_depth",
              "support": "shelf_support_width"}
CUBE_AXES = {"hx": 0, "hy": 1, "hz": 2}  # E1b: cube half extents (obs cube0.half_extent_* and config.block_half_extents)
PARAMS = ("z", "s", "h", "x", "y", "w", "d", "support", "hx", "hy", "hz")
DZ_GAIN = {"z": 1.0, "s": 2.0, "h": 2.5, "hx": 1.0}  # place-height error per unit belief error (spec fact 3 H1; E1b H4)
VERT_MM = (1, 2, 3, 5, 10)
LAT_MM = (10, 20, 50)
CUBE_MM = (1, 2, 3)
GRIDS = {
    "A1": [{}] + [{p: sg * m} for p in ("z", "s", "h") for m in VERT_MM for sg in (-1, 1)]
          + [{p: sg * m} for p in ("w", "d", "x", "y") for m in LAT_MM for sg in (-1, 1)]
          + [{"support": sg * 5} for sg in (-1, 1)],
    "A2": [{"s": 5, "z": -10}, {"h": 4, "z": -10}, {"s": -5, "z": 10}],  # predicted dz = 0 each
    "E1b": [{p: sg * m} for p in ("hx", "hy", "hz") for m in CUBE_MM for sg in (-1, 1)] + [{"z": -3, "hx": 3}],
}
P3_DEV_R1 = {0: ("8fe33a4f9547", 208), 1: ("7e168c7f18cb", 210), 2: ("05fa1589dbea", 185)}  # runs_v2


def cell_name(cell: dict) -> str:
    if not cell:
        return "ctrl"
    return "_".join(f"{p}{v:+g}" for p, v in sorted(cell.items(), key=lambda kv: PARAMS.index(kv[0])))


def parse_cell(name: str) -> dict:
    if name == "ctrl":
        return {}
    out = {}
    for tok in name.split("_"):
        i = next(k for k, ch in enumerate(tok) if ch in "+-")
        out[tok[:i]] = float(tok[i:])
    return out


def predicted_dz_mm(cell: dict) -> float | None:
    """H1: place-height error in the real env; None if the cell has a non-vertical factor."""
    if any(p not in DZ_GAIN for p in cell):
        return None
    return float(sum(DZ_GAIN[p] * v for p, v in cell.items()))


def planner_belief(cell: dict, obs: np.ndarray, space):
    """(plan_obs, planner-sim config, diff) for a cell. The real env is never touched here."""
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from pybullet_helpers.geometry import Pose
    from homeostasis.perception.perceived_state import field_index

    base = Shelf3DEnvConfig()
    idx = field_index(space)
    plan_obs = np.array(obs, copy=True)
    pos = list(base.shelf_pose.position)
    half = list(base.block_half_extents)
    repl: dict = {}
    for p, mm in cell.items():
        d = mm / 1000.0
        if p in POSE_AXES:
            pos[POSE_AXES[p]] += d
            plan_obs[idx[("shelf", f"pose_{p}")]] += d
        elif p in CUBE_AXES:
            half[CUBE_AXES[p]] += d
            plan_obs[idx[("cube0", f"half_extent_{'xyz'[CUBE_AXES[p]]}")]] += d
        elif p in CFG_FIELDS:
            repl[CFG_FIELDS[p]] = getattr(base, CFG_FIELDS[p]) + d
        else:
            raise KeyError(p)
    if any(p in POSE_AXES for p in cell):
        repl["shelf_pose"] = Pose(tuple(pos), base.shelf_pose.orientation)
    if any(p in CUBE_AXES for p in cell):
        repl["block_half_extents"] = tuple(half)
    config = dataclasses.replace(base, **repl)
    diff = {f.name: [repr(getattr(base, f.name)), repr(getattr(config, f.name))]
            for f in dataclasses.fields(base) if getattr(base, f.name) != getattr(config, f.name)}
    obs_diff = {f"{o}.{k}": [float(obs[i]), float(plan_obs[i])] for (o, k), i in idx.items() if plan_obs[i] != obs[i]}
    return plan_obs, config, {"config": diff, "obs": obs_diff}


def run_cell(job) -> dict:
    import kinder
    import pybullet as p
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from homeostasis.perception.perceived_state import field_index
    from p3_planner_patch import apply

    seed, cell, out = job["seed"], parse_cell(job["cell"]), Path(job["out"])
    adir = out / job.get("runs", "runs") / f"{job['cell']}_seed{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    res = {"seed": seed, "cell": job["cell"], "delta_mm": cell, "pred_dz_mm": predicted_dz_mm(cell),
           "arm": "R1 (P3 protocol, privileged after scan) + D1", "agent": {**AGENT_KWARGS, "seed": seed}}
    res["planner_patch"] = apply()
    env, writer, t0 = None, None, time.time()
    try:
        kinder.register_all_environments()
        env = kinder.make(ENV_ID, render_mode="rgb_array")
        counter = {"phase": "scan", "step": 0, "reverts": []}
        inner = env.unwrapped._object_centric_env  # evaluator-only access (instrumentation + truth)
        assert inner.config == Shelf3DEnvConfig(), "real env must hold the true default shelf"
        res["real_env_config_is_default"] = True
        orig = inner._robot_or_held_object_collision_exists

        def counted() -> bool:  # same return value; only records reverted steps
            r = orig()
            if r:
                counter["reverts"].append([counter["phase"], counter["step"]])
            return r

        inner._robot_or_held_object_collision_exists = counted
        obs, info = env.reset(seed=seed)
        sdir = P3_DEV / "data" / f"seed{seed}"
        for a in np.load(sdir / "scan_actions.npy"):
            obs, _, term, trunc, info = env.step(a)
            assert not (term or trunc), "episode ended during scan replay"
        res["replay_matches_true_obs"] = bool(np.allclose(obs, np.load(sdir / "evaluator" / "true_post_scan_obs.npy"), atol=1e-6))
        plan_obs, config, diff = planner_belief(cell, obs, env.observation_space)
        res["planner_belief_diff"] = diff
        models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                                num_objects=NUM_OBJECTS, config=config)
        agent = BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)
        if job.get("video"):
            import imageio.v2 as imageio
            from p3_run import camera_strip
            writer = imageio.get_writer(adir / "overview_base_wrist.mp4", fps=VIDEO_FPS, codec="libx264",
                                        quality=7, macro_block_size=8)
            writer.append_data(camera_strip(env))
        t_plan = time.time()
        try:
            agent.reset(plan_obs, info)
            res["plan_found"] = True
        except BaseException as e:  # noqa: BLE001 (AgentFailure derives from BaseException)
            res.update(plan_found=False, outcome="planning", exception=f"{type(e).__name__}: {e}"[:500])
            return res
        finally:
            res["planning_time_s"] = round(time.time() - t_plan, 3)
        res["plan_length"] = len(agent._current_plan)
        idx = field_index(env.observation_space)
        gi = idx[("cube0", "grasp_active")]
        cube_id, shelf_id, cid = inner._cubes["cube0"], inner._shelf_id, inner.physics_client_id
        layer2_top = float(p.getAABB(shelf_id, 2, physicsClientId=cid)[1][2])
        res["true_layer2_top_z"] = layer2_top
        ev = {"grasp_step": None, "open_attempts_while_grasped": [], "release_step": None}

        def cube_geom() -> dict:
            lo, hi = p.getAABB(cube_id, physicsClientId=cid)
            c = [(a + b) / 2 for a, b in zip(lo, hi)]
            sp = inner.config.shelf_pose.position
            return {"bottom_minus_layer2_top_mm": round((lo[2] - layer2_top) * 1000, 3),
                    "center_minus_shelf_xy_mm": [round((c[0] - sp[0]) * 1000, 2), round((c[1] - sp[1]) * 1000, 2)]}

        counter["phase"] = "plan_exec"
        terminated = truncated = False
        reason, n = "max_eval_steps", 0
        for n in range(1, MAX_EVAL_STEPS + 1):
            try:
                action = agent.step()
            except AgentFailure as e:
                reason = f"plan_exhausted: {e}"
                break
            counter["step"] = n
            grasped_before = obs[gi] > 0.5
            obs, _, terminated, truncated, info = env.step(action)
            agent.update(obs, 0.0, terminated or truncated, info)  # open-loop agent
            grasped_after = obs[gi] > 0.5
            if grasped_after and not grasped_before and ev["grasp_step"] is None:
                ev["grasp_step"] = n
            if grasped_before and action[-1] > 0.5:
                ev["open_attempts_while_grasped"].append(n)
            if grasped_before and not grasped_after and ev["release_step"] is None:
                ev["release_step"] = n
                ev["at_release"] = cube_geom()
            if writer is not None:
                writer.append_data(camera_strip(env))
            if terminated or truncated:
                reason = "terminated" if terminated else "truncated"
                break
        ev["final"] = cube_geom()
        res["events"] = ev
        res["plan_actions_sha256"] = hashlib.sha256(np.stack(agent._planned_actions).tobytes()).hexdigest() if agent._planned_actions else None
        res.update(steps=n, terminated=bool(terminated), truncated=bool(truncated), loop_exit=reason,
                   success=bool(terminated))
        if terminated:
            res["outcome"] = "success"
        elif ev["release_step"] is None and ev["open_attempts_while_grasped"]:
            res["outcome"] = "exec_release_refused"
        elif any(ph == "plan_exec" for ph, _ in counter["reverts"]):
            res["outcome"] = "exec_collision"
        else:
            res["outcome"] = "exec_other"
    except BaseException as e:  # noqa: BLE001
        res.update(outcome="env_error", exception=f"{type(e).__name__}: {e}"[:500], traceback=traceback.format_exc()[-2000:])
    finally:
        if env is not None:
            res["reverts"] = {"scan": sum(1 for ph, _ in counter["reverts"] if ph == "scan"),
                              "plan_exec": [s for ph, s in counter["reverts"] if ph == "plan_exec"]}
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        (adir / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def run_jobs(jobs: list[dict], workers: int) -> None:
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), maxtasksperchild=1) as pool:  # one job per process
        for r in pool.imap_unordered(run_cell, jobs):
            print(r["cell"], r["seed"], r.get("outcome"), r.get("steps"), r.get("planning_time_s"),
                  len(r.get("reverts", {}).get("plan_exec", [])), r.get("exception", "")[:120], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run", "video", "summarize"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", choices=sorted(GRIDS), default="A1")
    ap.add_argument("--cells", nargs="+", default=None, help="explicit cell names (video / re-runs)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    if a.phase in ("run", "video"):
        cells = a.cells or [cell_name(c) for c in GRIDS[a.grid]]
        runs = "video" if a.phase == "video" else "runs"
        jobs = [{"seed": s, "cell": c, "out": str(a.out), "runs": runs, "video": a.phase == "video"}
                for c in cells for s in a.seeds]
        run_jobs(jobs, a.workers)
    else:
        from e1_summarize import summarize
        summarize(a.out)
    print(f"{a.phase} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
