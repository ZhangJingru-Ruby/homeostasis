"""W09 P3 closed loop (spec 2026-11-17 p3-closed-loop, 5fc0504): scan -> perceive -> plan -> execute.

Phases (venv except B):
  scan       per seed: reset, D6r2 scan through a recording adapter; save estimator files
             (views, self-masks, proprioception, actions) and evaluator files (masks, gt, true obs)
  [B]        pixi: experiments/w09/p2c_detect.py --root <root> [--no-cache --cap 2.0]
  plan       per seed: frozen estimate_scene, then arms R0/R1/R2 in fresh envs; execute
  summarize  categories, matched 2x2, McNemar, perception errors -> results.json
Usage: .venv/bin/python experiments/w09/p3_run.py {scan|plan|summarize} --root <P3/{dev,heldout}> --seeds ...
"""

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "w09")]

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
AGENT_KWARGS = dict(max_abstract_plans=10, samples_per_step=3, max_skill_horizon=1000,
                    heuristic_name="hff", planning_timeout=60.0)  # == P0 / W07 E0-B
MAX_EVAL_STEPS, NUM_OBJECTS, VIDEO_FPS = 500, 1, 20
ARMS = ("R0", "R1", "R2", "R1u", "R2f")
PATCHED_ARMS = ("R0", "R1", "R2")  # D1 (Ruby 2026-11-17): place height follows shelf z; identity for the default shelf
PERC_LIMITS = {"cube_center_mm": 20, "shelf_pos_mm": 20, "layer1_top_mm": 10}


# ------------------------------------------------------------------ phase A
def scan_seed(job) -> dict:
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    from p1_scan_fusion import Oracle
    import pybullet as p

    seed, root = job["seed"], Path(job["root"])
    out = root / "data" / f"seed{seed}"
    (out / "views").mkdir(parents=True, exist_ok=True)
    (out / "evaluator").mkdir(parents=True, exist_ok=True)
    actions, last = [], {}

    class Rec(KinderEnvironmentAdapter):
        def step_robot(self, action):  # same as the adapter, plus action log and evaluator-only last vector
            from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
            actions.append(np.asarray(action, dtype=np.float32).copy())
            vector, _, terminated, truncated, _ = self.env.step(action)
            last["obs"] = np.asarray(vector).copy()
            self.robot_state = extract_simulated_proprioception(vector, self.env.observation_space)
            return self.robot_state, terminated, truncated

    ad, kin = Rec(ENV_ID), PinnedRobotKinematics()
    ad.reset(seed)
    orc = Oracle(ad)

    def on_view(v):
        for cam, f in v.frames.items():
            if not (v.phase == "S1_base_sweep" or cam == "wrist"):
                continue
            vid = f"{v.index:02d}_{v.phase}_{cam}"
            np.savez_compressed(out / "views" / f"{vid}.npz", rgb=f.rgb, depth=f.depth_m, K=f.intrinsics,
                                T=f.cam_to_world, camera=f.camera_id, self_mask=v.self_masks[cam])
            (out / "views" / f"{vid}.json").write_text(json.dumps(
                {"phase": v.phase, "checkpoint": v.checkpoint, "env_step": v.env_step, "camera": cam,
                 "proprioception": dataclasses.asdict(v.proprioception)}))
            lab, _ = orc.labels(evaluator_segmentation(ad, cam))
            np.savez_compressed(out / "evaluator" / f"{vid}.npz", cube=lab == 1, shelf=lab == 2)

    bundle = run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    np.save(out / "scan_actions.npy", np.stack(actions))
    (out / "post_scan_proprioception.json").write_text(json.dumps(dataclasses.asdict(ad.robot_state)))
    # evaluator: GT and the true post-scan observation (used only to assert replay determinism / for R1 checks)
    boxes = orc.boxes()
    sp, sq = p.getBasePositionAndOrientation(orc.shelf, physicsClientId=orc.client)
    gt = {"cube0": [{"center": list(map(float, c)), "rot": np.asarray(r).tolist(), "half": list(map(float, h))}
                    for c, r, h in boxes["cube0"]],
          "shelf_links": [{"link": int(lk), "center": list(map(float, c)), "rot": np.asarray(r).tolist(),
                           "half": list(map(float, h))} for lk, (c, r, h) in boxes["shelf"]],
          "shelf_base_pose": {"position": list(sp), "quat_xyzw": list(sq)}}
    (out / "evaluator" / "gt.json").write_text(json.dumps(gt))
    np.save(out / "evaluator" / "true_post_scan_obs.npy", last["obs"])
    ad.close()
    kin.close()
    return {"seed": seed, "env_steps": bundle.controls["env_steps"], "n_actions": len(actions)}


# ------------------------------------------------------------------ phase C
def camera_strip(env):
    from p0_privileged_baseline import camera_strip as cs
    return cs(env)


def run_arm(job) -> dict:
    import imageio.v2 as imageio
    import kinder
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
    from homeostasis.perception.perceived_state import build_perceived_obs, perceived_config

    seed, arm, root = job["seed"], job["arm"], Path(job["root"])
    sdir = root / "data" / f"seed{seed}"
    adir = root / job.get("runs", "runs") / f"seed{seed}_{arm}"
    adir.mkdir(parents=True, exist_ok=True)
    res = {"seed": seed, "arm": arm, "agent": {**AGENT_KWARGS, "seed": seed}}
    env, writer, t0 = None, None, time.time()
    patch = arm in PATCHED_ARMS
    if patch:
        from p3_planner_patch import apply
        res["planner_patch"] = apply()
    res["patched"] = patch
    try:
        kinder.register_all_environments()
        env = kinder.make(ENV_ID, render_mode="rgb_array")
        obs, info = env.reset(seed=seed)
        if arm != "R0":
            for a in np.load(sdir / "scan_actions.npy"):
                obs, _, term, trunc, info = env.step(a)
                assert not (term or trunc), "episode ended during scan replay"
            pr = dataclasses.asdict(extract_simulated_proprioception(obs, env.observation_space))
            want = json.loads((sdir / "post_scan_proprioception.json").read_text())
            assert all(np.allclose(pr[k], want[k], atol=1e-6) for k in ("base_x_m", "base_y_m", "base_yaw_rad", "arm_joints_rad")), "replay mismatch"
            res["replay_matches_true_obs"] = bool(np.allclose(obs, np.load(sdir / "evaluator" / "true_post_scan_obs.npy"), atol=1e-6))
        config = None
        if arm in ("R2", "R2f"):
            scene = json.loads((sdir / ("scene.json" if arm == "R2" else "scene_v10.json")).read_text())
            plan_obs = build_perceived_obs(obs, env.observation_space, scene)
            config = perceived_config(scene)
            res["state_source"] = "perceived (P2c scene.json) + proprioception"
        else:
            plan_obs = obs
            res["state_source"] = "privileged_object_centric_observation"
        models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                                num_objects=NUM_OBJECTS, **({"config": config} if config else {}))
        agent = BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)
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
        terminated = truncated = False
        reason, n = "max_eval_steps", 0
        for n in range(1, MAX_EVAL_STEPS + 1):
            try:
                action = agent.step()
            except AgentFailure as e:
                reason = f"plan_exhausted: {e}"
                break
            obs, _, terminated, truncated, info = env.step(action)
            agent.update(obs, 0.0, terminated or truncated, info)  # open-loop agent: update cannot alter the plan
            writer.append_data(camera_strip(env))
            if terminated or truncated:
                reason = "terminated" if terminated else "truncated"
                break
        res["plan_actions_sha256"] = __import__("hashlib").sha256(np.stack(agent._planned_actions).tobytes()).hexdigest() if agent._planned_actions else None
        res.update(steps=n, terminated=bool(terminated), truncated=bool(truncated), loop_exit=reason,
                   success=bool(terminated), outcome="success" if terminated else "execution")
    except BaseException as e:  # noqa: BLE001
        res.update(outcome="env_error", exception=f"{type(e).__name__}: {e}"[:500], traceback=traceback.format_exc()[-2000:])
    finally:
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        (adir / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def estimate(root: Path, seed: int) -> None:
    from p2c_run import load_unit, shelf_model_from_config
    from homeostasis.perception.scene import SceneParams, estimate_scene
    u = root / "data" / f"seed{seed}"
    views, dets, masks = load_unit(u)
    for name, prm in (("scene.json", SceneParams()), ("scene_v10.json", SceneParams(shelf_front_rule=False))):
        sc = estimate_scene(views, dets, masks, prm, shelf_model_from_config())
        (u / name).write_text(json.dumps(sc, indent=1, default=float))


# ------------------------------------------------------------------ summarize
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summarize(root: Path, seeds: list[int], runs: str = "runs") -> None:
    from p2c_eval import eval_unit
    rows, perc = [], {}
    for s in seeds:
        u = root / "data" / f"seed{s}"
        perc[s] = eval_unit(u, "scene.json")
        for arm in ARMS:
            f = root / runs / f"seed{s}_{arm}" / "result.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
    by = {(r["seed"], r["arm"]): r for r in rows}
    def categorize(arm, scene_name):
        out_ = {}
        for s in seeds:
            r2 = by.get((s, arm))
            e = eval_unit(root / "data" / f"seed{s}", scene_name)
            bad = (not e.get("cube_found") or e.get("cube_center_mm", 1e9) > PERC_LIMITS["cube_center_mm"]
                   or e.get("shelf_pos_mm", 1e9) > PERC_LIMITS["shelf_pos_mm"] or e.get("layer1_top_mm", 1e9) > PERC_LIMITS["layer1_top_mm"]
                   or not e.get("grounding_ok"))
            out_[s] = ("not_run" if r2 is None else "success" if r2.get("success") else "perception" if bad
                       else r2.get("outcome", "env_error"))
        return out_
    cat = {}
    for s in seeds:
        r2, e = by.get((s, "R2")), perc[s]
        bad = (not e.get("cube_found") or e.get("cube_center_mm", 1e9) > PERC_LIMITS["cube_center_mm"]
               or e.get("shelf_pos_mm", 1e9) > PERC_LIMITS["shelf_pos_mm"] or e.get("layer1_top_mm", 1e9) > PERC_LIMITS["layer1_top_mm"]
               or not e.get("grounding_ok"))
        if r2 is None:
            cat[s] = "not_run"
        elif r2.get("success"):
            cat[s] = "success"
        elif bad:
            cat[s] = "perception"
        else:
            cat[s] = r2.get("outcome", "env_error")
    arms = {}
    for arm in ARMS:
        rs = [by[(s, arm)] for s in seeds if (s, arm) in by]
        arms[arm] = {"n": len(rs), "success": sum(bool(r.get("success")) for r in rs),
                     "plan_found": sum(bool(r.get("plan_found")) for r in rs),
                     "planning_time_median_s": float(np.median([r["planning_time_s"] for r in rs if "planning_time_s" in r])) if rs else None,
                     "steps_median_success": float(np.median([r["steps"] for r in rs if r.get("success")])) if any(r.get("success") for r in rs) else None,
                     "outcomes": {o: sum(r.get("outcome") == o for r in rs) for o in {r.get("outcome") for r in rs}}}
    both = [s for s in seeds if (s, "R1") in by and (s, "R2") in by]
    t = {"R1+R2+": 0, "R1+R2-": 0, "R1-R2+": 0, "R1-R2-": 0}
    for s in both:
        k = f"R1{'+' if by[(s, 'R1')].get('success') else '-'}R2{'+' if by[(s, 'R2')].get('success') else '-'}"
        t[k] += 1
    out = {"seeds": seeds, "arms": arms, "matched_R1_R2": t,
           "mcnemar_exact_p": mcnemar_exact(t["R1+R2-"], t["R1-R2+"]), "R2_categories": cat,
           "R2f_categories (frozen v1.0, unpatched)": categorize("R2f", "scene_v10.json"),
           "R1_vs_R1u_plan_identical": {s: (by[(s, "R1")].get("plan_actions_sha256") == by[(s, "R1u")].get("plan_actions_sha256")
                                            and by[(s, "R1")].get("plan_actions_sha256") is not None)
                                        for s in seeds if (s, "R1") in by and (s, "R1u") in by},
           "R2_only_failures": [s for s in both if by[(s, "R1")].get("success") and not by[(s, "R2")].get("success")],
           "perception_errors": {s: {k: perc[s].get(k) for k in ("cube_center_mm", "cube_yaw_deg", "cube_extent_err_mm",
                                                                  "shelf_pos_mm", "shelf_yaw_deg", "layer1_top_mm",
                                                                  "shelf_yaw_mod2pi_deg", "grounding_ok")} | {"phantoms": len(perc[s]["phantoms"])}
                                 for s in seeds},
           "replay_matches_true_obs": {f"{r['seed']}_{r['arm']}": r.get("replay_matches_true_obs") for r in rows if r["arm"] != "R0"}}
    (root / f"results_{runs}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("arms", "matched_R1_R2", "mcnemar_exact_p", "R2_categories",
                                          "R2f_categories (frozen v1.0, unpatched)", "R1_vs_R1u_plan_identical",
                                          "R2_only_failures")}, indent=1, default=float))
    for s in seeds:
        e = out["perception_errors"][s]
        print(s, {a: (by[(s, a)].get("outcome"), by[(s, a)].get("steps"), by[(s, a)].get("planning_time_s")) for a in ARMS if (s, a) in by},
              f"cube {e['cube_center_mm']:.1f}mm shelf {e['shelf_pos_mm']:.1f}mm ph {e['phantoms']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["scan", "plan", "summarize"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--runs", default="runs_v2", help="output subdir for arm runs")
    a = ap.parse_args()
    t0 = time.time()
    if a.phase == "scan":
        with mp.get_context("spawn").Pool(min(a.workers, len(a.seeds))) as pool:
            print(pool.map(scan_seed, [{"seed": s, "root": str(a.root)} for s in a.seeds]))
    elif a.phase == "plan":
        for s in a.seeds:
            estimate(a.root, s)
        jobs = [{"seed": s, "arm": arm, "root": str(a.root), "runs": a.runs} for s in a.seeds for arm in a.arms]
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:  # one job per process
            for r in pool.imap_unordered(run_arm, jobs):
                print(r["seed"], r["arm"], r.get("outcome"), r.get("steps"), r.get("planning_time_s"),
                      r.get("exception", "")[:120], flush=True)
    else:
        summarize(a.root, a.seeds, a.runs)
    print(f"{a.phase} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
