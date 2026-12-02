"""G0.8 PrplLab3D readiness (time-boxed 2 h, $0, off the critical path): instantiate PrplLab3D-o1, render robot
base + wrist RGB-D + overview, attempt ONE privileged bilevel plan (kinder-baselines "prpl3d" models, W09 agent
kwargs) and execute it open loop. Records startup errors, render receipt, plan outcome. No debugging beyond this.
  python experiments/w11/g0/g08_prpllab.py --out <G0>/runs/g08 [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"env_id": "kinder/PrplLab3D-o1-v0", "seed": a.seed, "provenance": "privileged feasibility diagnostic",
           "stages": {}}
    t0 = time.time()
    env = None
    try:
        import kinder
        kinder.register_all_environments()
        t = time.time()
        env = kinder.make(res["env_id"], render_mode="rgb_array")
        obs, info = env.reset(seed=a.seed)
        res["stages"]["make_reset"] = {"ok": True, "s": round(time.time() - t, 2), "obs_dim": int(np.prod(obs.shape)),
                                       "objects": [o.name for o in env.observation_space.constant_objects]}
        inner = env.unwrapped._object_centric_env
        t = time.time()
        try:
            from homeostasis.adapters.kinder_rgbd import render_camera_rgbd, simulator_camera_specs
            rend = {}
            for cam, s in simulator_camera_specs(inner).items():
                rgb, depth, _ = render_camera_rgbd(inner.physics_client_id, s["position"], s["quat_xyzw"], s["width"],
                                                   s["height"], s["fov"])
                np.savez_compressed(a.out / f"{cam}_rgbd.npz", rgb=rgb, depth=depth.astype(np.float16))
                rend[cam] = {"shape": list(rgb.shape), "depth_range_m": [float(np.nanmin(depth)), float(np.nanmax(depth))]}
            over = inner.render()
            np.savez_compressed(a.out / "overview_rgb.npz", rgb=over)
            res["stages"]["render"] = {"ok": True, "s": round(time.time() - t, 2), "cams": rend,
                                       "note": "W09 simulator_camera_specs reused unchanged (base/wrist mounts from config)"}
        except BaseException as e:  # noqa: BLE001
            res["stages"]["render"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
        from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
        from kinder_bilevel_planning.env_models import create_bilevel_planning_models
        import shelfplus as sp
        t = time.time()
        models = create_bilevel_planning_models("prpl3d", env.observation_space, env.action_space, num_objects=1)
        agent = BilevelPlanningAgent(models, seed=a.seed, **sp.AGENT_KWARGS)
        try:
            agent.reset(obs, info)
            res["stages"]["plan"] = {"ok": True, "s": round(time.time() - t, 2), "plan_length": len(agent._current_plan)}
        except BaseException as e:  # noqa: BLE001
            res["stages"]["plan"] = {"ok": False, "s": round(time.time() - t, 2), "error": f"{type(e).__name__}: {e}"[:400]}
            raise SystemExit
        t, n, term, reason = time.time(), 0, False, "max_steps"
        for n in range(1, 501):
            try:
                act = agent.step()
            except AgentFailure as e:
                reason = f"plan_exhausted: {e}"
                break
            obs, _, term, trunc, info = env.step(act)
            agent.update(obs, 0.0, term or trunc, info)
            if term or trunc:
                reason = "terminated" if term else "truncated"
                break
        res["stages"]["execute"] = {"ok": bool(term), "s": round(time.time() - t, 2), "steps": n, "loop_exit": reason,
                                    "env_goal_reached": bool(term)}
    except SystemExit:
        pass
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:600]
        res["traceback"] = traceback.format_exc()[-2500:]
    finally:
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if env is not None:
            env.close()
        (a.out / "result.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, default=float)[:2000])


if __name__ == "__main__":
    main()
