"""W11 G0.3 / G0.4 / G0.5 / G0.6 runner: embodied MOVE(s) in ONE Shelf3D env instance per job, fresh process per job.

PRIVILEGED FEASIBILITY DIAGNOSTIC (planner reads the true observation vector). $0, no detection.
Job = {"name", "num_cubes", "seed", "moves": [{"target": "cube1", "board": 2}, ...], "agent_mode": "new"|"reuse",
       "gdr": true, "video": false, "init": {"cube0": [x, y, z, qx, qy, qz, qw], ...} (optional pose override after reset),
       "post_terminal_noop": false}
  python experiments/w11/g0/g0_moves.py --jobs jobs.json --out <G0>/runs/<group> [--workers 9]
Each job writes <out>/<name>/{config.json, result.json, traj.npz[, move.mp4, move.gif]}.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]


def _override_init(env, init: dict):
    """Evaluator/experimenter-side scene override after reset (G0.5): set cube poses in the REAL env via the
    object-centric state, then return the new observation (no robot motion)."""
    import shelfplus as sp
    inner = sp.inner_env(env)
    state = inner._get_obs().copy()
    for name, pose in init.items():
        obj = state.get_object_from_name(name)
        for f, v in zip(("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"), pose):
            state.set(obj, f, float(v))
    inner.set_state(state)
    obs = env.observation_space.vectorize(inner._get_obs())
    return np.asarray(obs, dtype=np.float32)


def job(item: dict) -> dict:
    import shelfplus as sp
    from homeostasis.eval.kinder_probe import camera_strip
    from homeostasis.planning.place_refinement import GDRParams, GDR_DEFAULTS
    cfg, out = item["config"], Path(item["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    res = {"name": cfg["name"], "config": cfg, "provenance": "privileged feasibility diagnostic", "moves": []}
    t0, env, writer, frames = time.time(), None, None, []
    try:
        res["patch"] = sp.apply_layer_place_patch()
        env = sp.make_env(cfg["num_cubes"], allow_state_access=bool(cfg.get("init")))
        obs, info = env.reset(seed=cfg["seed"])
        if cfg.get("init"):
            obs = _override_init(env, cfg["init"])
            res["init_override"] = cfg["init"]
        mon = sp.MultiObjectMonitor(env)
        res["initial_regions"] = {c: mon.geom.region(c) for c in mon.names}
        res["initial_snapshot"] = sp.snapshot(env)
        gdr = GDRParams.from_dict(GDR_DEFAULTS) if cfg.get("gdr", True) else None
        frame = None
        if cfg.get("video"):
            frames.append(camera_strip(env))
            frame = lambda: frames.append(camera_strip(env))  # noqa: E731
        agent, step0, prev_end = None, 0, None
        for k, mv in enumerate(cfg["moves"]):
            pre = sp.snapshot(env)
            if cfg.get("agent_mode", "new") == "reuse" and agent is None:
                agent = sp.build_agent(env, mv["target"], cfg["seed"])
            r, obs, info = sp.execute_move(env, obs, info, mon, mv["target"], mv["board"], cfg["seed"], gdr=gdr,
                                           frame=frame, agent=agent if cfg.get("agent_mode") == "reuse" else None,
                                           step0=step0)
            r["A1d_continuity"] = {
                "prev_end_vs_pre_plan": None if prev_end is None else sp.continuity(prev_end, pre),
                "planning_vs_real_env": r.get("planning_vs_real_env")}
            prev_end = sp.snapshot(env)
            r["end_snapshot"] = prev_end
            step0 = r.get("last_step", step0)
            res["moves"].append(r)
            if not r.get("plan_found"):
                break
        res["env_terminated_after_moves"] = bool(res["moves"] and res["moves"][-1].get("env_terminated"))
        if cfg.get("post_terminal_noop"):
            a = np.zeros(env.action_space.shape, dtype=np.float32)
            o2, _, term2, trunc2, _ = env.step(a)
            res["post_terminal_noop"] = {"ok": True, "terminated": bool(term2), "truncated": bool(trunc2),
                                         "snapshot_unchanged": sp.continuity(prev_end, sp.snapshot(env))}
        tr = mon.trajectory_array()
        np.savez_compressed(out / "traj.npz", **tr)
        res["final_regions"] = {c: mon.geom.region(c) for c in mon.names}
        res["n_reverts_total"] = len(mon.reverts)
    except BaseException as e:  # noqa: BLE001
        res.update(error=f"{type(e).__name__}: {e}"[:600], traceback=traceback.format_exc()[-2500:])
    finally:
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if frames:
            import imageio.v2 as imageio
            imageio.mimsave(out / "move.mp4", frames, fps=20, codec="libx264", quality=7, macro_block_size=8)
            small = [f[::2, ::2] for f in frames[::3]]
            imageio.mimsave(out / "move.gif", small, duration=0.15, loop=0)
        if env is not None:
            env.close()
        (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def summary_line(r: dict) -> str:
    parts = [r["name"], f"{r['wall_clock_s']}s"]
    for m in r.get("moves", []):
        e = m.get("eval", {})
        parts.append(f"[{m['target']}->{m.get('board')}: {m.get('outcome')} plan={m.get('planning_time_s')}s"
                     f" exec={m.get('exec_time_s')}s steps={e.get('steps')} held={e.get('A1a_grasp_identity', {}).get('held_objects')}"
                     f" region={e.get('A1b_destination', {}).get('target_region')}"
                     f" nt={ {c: v['max_translation_mm'] for c, v in e.get('A1c_nontarget', {}).get('nontargets', {}).items()} }"
                     f" gap={e.get('A1e_mc_v1_dest', {}).get('final', {}).get('bottom_minus_board2_top_mm')}"
                     f" rev={e.get('revert_steps')} full={e.get('selective_strict_full_move')}"
                     f" gdr={(m.get('gdr') or {}).get('end')}"
                     f" cont={ (m.get('A1d_continuity') or {}).get('prev_end_vs_pre_plan') }]")
    if r.get("error"):
        parts.append("ERROR " + r["error"][:200])
    return " ".join(map(str, parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    jobs = json.loads(a.jobs.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    items = [{"config": j, "out": str(a.out / j["name"])} for j in jobs]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(items)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            print(summary_line(r), flush=True)
    print(f"{len(items)} jobs in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
