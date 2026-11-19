"""W09 final Phase C/D (homeostasis .venv): KinDER side of the hybrid cuTAMP-Kinova Shelf3D episode.

Labels: HYBRID = cuTAMP-Kinova manipulation (pick at base A, place at base B) + SHARED KinDER navigation:
  nav-1  KinDER bilevel plan's own navigation actions to its pick base pose A (actions before its first arm/gripper
         action), replayed unchanged;
  nav-2  hand-off holding the cube: KinDER's base motion planner (pybullet_helpers run_single_arm_mobile_base_motion_planning,
         the function KinDER's place controller uses, seed 0) from A to B = the KinDER plan's base pose at its first
         release attempt, in the PLANNER's sim (belief geometry), remapped to max_action_mag like KinDER.
Subcommands
  ref   run the KinDER bilevel reference (R1/R2 + D1, same AGENT_KWARGS as P3) once: K outcome + MC-v1, A, B, nav-1
        actions, q_init, planner-belief world (cube/shelf from the planner input: privileged obs or P2c scene) -> ref.json
  exec  replay scan + nav-1, execute frozen cuTAMP P1 events, nav-2, [frozen cuTAMP P2 events]; per-step logs,
        revert detection (achieved != commanded joints), KinderProbe + MC-v1, optional video -> result.json, b_state.json
Information boundary: cuTAMP inputs come from ref.json (planner belief) and b_state.json (robot's own fields only:
base, joints, grasp_tf). Simulator truth is read only by KinderProbe/MC-v1 (evaluator) and the privileged arm's obs.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src")]

from homeostasis.pipeline import episode as E  # noqa: E402
from homeostasis.pipeline.config import PERCEIVED_ARMS, EpisodeConfig  # noqa: E402

TRACK_TOL = 1e-5
STEP_BUDGET = 1000  # same budget applied to both planners in Phase D


def viz_frame(env, w: int = 480, h: int = 360) -> np.ndarray:
    """VISUALIZATION ONLY (read-only render): [robot-tracking view | fixed close-up of shelf board 2]."""
    import pybullet as p
    inner = env.unwrapped._object_centric_env
    cid = inner.physics_client_id
    b = inner.robot.get_base()
    sp = inner.config.shelf_pose.position
    proj = p.computeProjectionMatrixFOV(55, w / h, 0.05, 20)
    out = []
    for tgt, dist, yaw, pitch in (((b.x, b.y, 0.35), 2.2, -60, -30),
                                  ((sp[0], sp[1] - 0.05, sp[2] + 2 * 0.2667 + 0.06), 0.85, -35, -18)):
        view = p.computeViewMatrixFromYawPitchRoll(tgt, dist, yaw, pitch, 0, 2)
        img = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=cid)[2]
        out.append(np.asarray(img, dtype=np.uint8).reshape(h, w, 4)[:, :, :3])
    return np.concatenate(out, axis=1)


def _fields(obs, idx) -> dict:
    return {f"{o}.{k}": float(obs[i]) for (o, k), i in idx.items()}


def _setup(cfg: EpisodeConfig, out: Path):
    """scan replay + planner belief, exactly as run_episode (returns env at the post-scan state)."""
    from homeostasis.eval.kinder_probe import KinderProbe
    from homeostasis.planning.kinder_patch import apply
    patch = apply()
    data_dir, scan_info = E.scan_stage(cfg, out)
    scene = None
    if cfg.arm in PERCEIVED_ARMS:
        det_dir = E.detect_stage(cfg, data_dir, out, allow_paid=False)
        scene = E.scene_stage(cfg, data_dir, det_dir, out)
    real_config = E.real_env_config(cfg)
    env = E.make_env(cfg)
    probe = KinderProbe(env)
    probe.step_budget = STEP_BUDGET
    obs, info = env.reset(seed=cfg.seed)
    for a in np.load(data_dir / "scan_actions.npy"):
        obs, *_ = env.step(a)
    plan_obs, pcfg, src = E.planner_belief(cfg, obs, env.observation_space, real_config, scene)
    return env, probe, obs, info, plan_obs, pcfg, src, patch, real_config


def cmd_ref(a) -> None:
    from homeostasis.perception.perceived_state import field_index
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    cfg = EpisodeConfig(seed=a.seed, arm=a.arm, cache_root=str(a.cache_root)).resolved()
    a.out.mkdir(parents=True, exist_ok=True)
    env, probe, obs, info, plan_obs, pcfg, src, patch, real_config = _setup(cfg, a.out)
    idx = field_index(env.observation_space)
    q_init = [float(obs[idx[("robot", f"joint_{i}")]]) for i in range(1, 8)]
    models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space, num_objects=1,
                                            config=pcfg)
    agent = BilevelPlanningAgent(models, seed=cfg.seed, **E.AGENT_KWARGS)
    res = {"seed": a.seed, "arm": a.arm, "state_source": src, "planner_patch": patch, "q_init": q_init,
           "planner_config": {"shelf_pose": [list(pcfg.shelf_pose.position), list(pcfg.shelf_pose.orientation)],
                              **{f: getattr(pcfg, f) for f in E.SHELF_DIM_FIELDS},
                              "block_half_extents": list(pcfg.block_half_extents)},
           "plan_obs_fields": _fields(plan_obs, idx), "post_scan_obs_robot": {
               k: v for k, v in _fields(obs, idx).items() if k.startswith("robot.")}}
    t0 = time.time()
    try:
        agent.reset(plan_obs, info)
        res["K_plan_found"] = True
    except BaseException as e:  # noqa: BLE001
        res.update(K_plan_found=False, K_exception=f"{type(e).__name__}: {e}"[:300])
    res["K_planning_time_s"] = round(time.time() - t0, 3)
    if res["K_plan_found"]:
        acts = [np.asarray(x, dtype=np.float32) for x in agent._planned_actions]
        res["K_plan_sha256"] = hashlib.sha256(np.stack(acts).tobytes()).hexdigest()
        nav1 = []
        for x in acts:
            if np.any(x[3:10] != 0) or x[10] != 0:
                break
            nav1.append(x.tolist())
        res["nav1_actions"] = nav1
        probe.start_plan_exec(env.observation_space)
        term = trunc = False
        n = 0
        vw = None
        if a.video:
            import imageio.v2 as imageio
            vw = imageio.get_writer(a.out / "closeup.mp4", fps=E.VIDEO_FPS, codec="libx264", quality=7,
                                    macro_block_size=8)
            vw.append_data(viz_frame(env))
        for n, x in enumerate(acts, 1):
            probe.set_step(n)
            before = obs
            obs, _, term, trunc, _ = env.step(x)
            probe.after_step(n, x, before, obs)
            if vw is not None:
                vw.append_data(viz_frame(env))
            if n == len(nav1):
                res["A"] = [float(obs[idx[("robot", k)]]) for k in ("pos_base_x", "pos_base_y", "pos_base_rot")]
            if before[idx[("robot", "grasp_active")]] > 0.5 and x[10] > 0.5 and "B" not in res:
                res["B"] = [float(before[idx[("robot", k)]]) for k in ("pos_base_x", "pos_base_y", "pos_base_rot")]
            if term or trunc:
                break
        if len(nav1) == 0:  # already at the pick base pose after the scan
            res["A"] = [res["post_scan_obs_robot"][f"robot.{k}"] for k in ("pos_base_x", "pos_base_y", "pos_base_rot")]
        if vw is not None:
            vw.close()
        res.update(K_steps=n, K_success=bool(term))
        res["K_probe"] = probe.finalize(bool(term))
    env.close()
    (a.out / "ref.json").write_text(json.dumps(res, indent=1, default=float))
    c = (res.get("K_probe") or {}).get("contract", {})
    print(json.dumps({k: res.get(k) for k in ("seed", "arm", "K_plan_found", "K_success", "K_steps", "A", "B",
                                              "K_planning_time_s")} | {"K_MC": c.get("failure_category"),
                                                                       "nav1": len(res.get("nav1_actions", []))}))


# ---------------------------------------------------------------- exec
def _nav2_actions(env, obs, pcfg, B, max_mag: float):
    """KinDER base motion planning holding the cube, in a planner sim built from the BELIEF config + current obs.

    The planner sim gets the robot's own fields (base, joints, grasp_tf, grasp_active) from the real obs and the
    cube/shelf from the belief. The held cube's pose in the sim follows from the robot's grasp transform.
    """
    from kinder.envs.kinematic3d.shelf3d import ObjectCentricShelf3DEnv
    from kinder_models.kinematic3d.utils import step_toward_se2_waypoint  # noqa: F401
    from pybullet_helpers.geometry import SE2Pose
    from pybullet_helpers.motion_planning import (remap_se2_pose_plan_to_constant_distance,
                                                  run_single_arm_mobile_base_motion_planning)
    sim = ObjectCentricShelf3DEnv(num_cubes=1, config=pcfg, allow_state_access=True)
    state = env.observation_space.devectorize(obs)
    sim.set_state(state)
    held = sim._grasped_object_id
    tf = sim._grasped_object_transform
    assert held is not None and tf is not None, "planner sim does not see the grasp"
    plan = run_single_arm_mobile_base_motion_planning(
        sim.robot, sim.robot.base.get_pose(), SE2Pose(*B), collision_bodies=sim._get_collision_object_ids() - {held},
        seed=0, held_object=held, base_link_to_held_obj=tf)
    sim.close() if hasattr(sim, "close") else None
    if plan is None:
        return None
    plan = remap_se2_pose_plan_to_constant_distance(plan, max_distance=max_mag)
    return [(p.x, p.y, p.rot) for p in plan[1:]]


def _wrap(x: float) -> float:
    return (x + math.pi) % (2 * math.pi) - math.pi


def cmd_exec(a) -> None:
    import pybullet as p
    from homeostasis.eval.kinder_probe import camera_strip
    from homeostasis.perception.perceived_state import field_index
    from pybullet_helpers.geometry import get_pose, multiply_poses
    ref = json.loads((a.ref / "ref.json").read_text())
    cfg = EpisodeConfig(seed=ref["seed"], arm=ref["arm"], cache_root=str(a.cache_root)).resolved()
    a.out.mkdir(parents=True, exist_ok=True)
    env, probe, obs, info, plan_obs, pcfg, src, patch, real_config = _setup(cfg, a.out)
    idx = field_index(env.observation_space)
    inner = env.unwrapped._object_centric_env
    max_mag = float(inner.config.max_action_mag)
    cid, cube_id = inner.physics_client_id, inner._cubes["cube0"]
    log = (a.out / "steps.jsonl").open("w")
    writer = None
    if a.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(a.out / "overview_base_wrist.mp4", fps=E.VIDEO_FPS, codec="libx264", quality=7,
                                    macro_block_size=8)
        writer.append_data(camera_strip(env))
        cw = imageio.get_writer(a.out / "closeup.mp4", fps=E.VIDEO_FPS, codec="libx264", quality=7,
                                macro_block_size=8)
        cw.append_data(viz_frame(env))
    res = {"seed": ref["seed"], "arm": ref["arm"], "label": "HYBRID cuTAMP-Kinova + shared KinDER navigation",
           "state_source": src, "segments": [], "stop": None}
    st = {"n": 0, "obs": obs, "term": False, "trunc": False}
    probe.start_plan_exec(env.observation_space)

    def q_now():
        return np.array([st["obs"][idx[("robot", f"joint_{i}")]] for i in range(1, 8)], dtype=np.float64)

    def grasping(o=None) -> bool:
        return bool((st["obs"] if o is None else o)[idx[("robot", "grasp_active")]] > 0.5)

    def step(act, phase, cmd=None) -> dict:
        st["n"] += 1
        probe.set_step(st["n"])
        before = st["obs"]
        st["obs"], _, st["term"], st["trunc"], _ = env.step(np.asarray(act, dtype=np.float32))
        probe.after_step(st["n"], act, before, st["obs"])
        if writer is not None:
            writer.append_data(camera_strip(env))
            cw.append_data(viz_frame(env))
        row = {"n": st["n"], "phase": phase, "grasp": grasping(),
               "cube": [round(float(v), 5) for v in get_pose(cube_id, cid).position],
               "base": [float(st["obs"][idx[("robot", k)]]) for k in ("pos_base_x", "pos_base_y", "pos_base_rot")]}
        if cmd is not None:
            row["track_err"] = float(np.max(np.abs(q_now() - cmd)))
        log.write(json.dumps(row) + "\n")
        return row

    def run_traj(tr: np.ndarray, phase: str) -> str | None:
        err0 = float(np.max(np.abs(q_now() - tr[0])))
        if err0 > 1e-3:
            return f"segment_start_mismatch {phase} err={err0:.2e}"
        for j in range(1, tr.shape[0]):
            q0 = q_now()
            delta = tr[j] - q0
            nsub = max(1, math.ceil(float(np.max(np.abs(delta))) / max_mag - 1e-12))
            for i in range(1, nsub + 1):
                cmd = q0 + delta * (i / nsub)
                act = np.zeros(11)
                act[3:10] = cmd - q_now()
                r = step(act, phase, cmd)
                if r["track_err"] > TRACK_TOL:
                    return f"silent_revert {phase} j={j}"
                if st["term"] or st["trunc"] or st["n"] >= STEP_BUDGET:
                    return None
        return None

    def run_cutamp(plan_dir: Path, tag: str) -> str | None:
        events = json.loads((plan_dir / "events.json").read_text())
        trajs = np.load(plan_dir / "trajectories.npz")
        for e in events:
            if e["type"] == "trajectory":
                why = run_traj(trajs[f"{e['k']:02d}_{e['label']}"], f"{tag}:{e['label']}")
                res["segments"].append({"phase": f"{tag}:{e['label']}", "end_n": st["n"], "stop": why})
                if why:
                    return why
            elif e.get("action") in ("close", "open"):
                act = np.zeros(11)
                act[10] = -1.0 if e["action"] == "close" else 1.0
                was = grasping()
                r = step(act, f"{tag}:{e['action']}")
                res["segments"].append({"phase": f"{tag}:{e['action']}", "end_n": st["n"], "grasp_after": r["grasp"]})
                if e["action"] == "close" and not r["grasp"]:
                    return f"{tag}: grasp rejected"
                if e["action"] == "open" and was and r["grasp"]:
                    res["release_refused_at"] = st["n"]
                    if a.gdr:
                        from homeostasis.planning.place_refinement import GDRParams
                        g = GDRParams.from_dict({"step_mm": 4.0, "max_descent_mm": 40.0})
                        st["n"], st["obs"], st["term"], st["trunc"], res["gdr"] = E.guarded_descent_release(
                            env, st["obs"], st["n"], probe, g,
                            (lambda: (writer.append_data(camera_strip(env)), cw.append_data(viz_frame(env)))) if writer else None,
                            max_steps=STEP_BUDGET)
                    return f"{tag}: release refused" + (f" (gdr {res['gdr']['end']})" if a.gdr else "")
                if st["term"]:
                    return None
            if st["term"] or st["trunc"] or st["n"] >= STEP_BUDGET:
                return None
        return None

    t0 = time.time()
    try:
        # nav-1: shared KinDER navigation to A
        for x in ref["nav1_actions"]:
            step(np.asarray(x), "nav1")
        res["A_err"] = float(np.max(np.abs(np.subtract(
            [st["obs"][idx[("robot", k)]] for k in ("pos_base_x", "pos_base_y", "pos_base_rot")], ref["A"]))))
        why = run_cutamp(a.p1, "P1")
        if why is None and not grasping():
            why = "P1 ended without holding the cube"
        if why is None:
            # nav-2: shared KinDER base motion planning to B, holding the cube
            t_nav = time.time()
            way = _nav2_actions(env, st["obs"], pcfg, ref["B"], max_mag)
            res["nav2_planning_time_s"] = round(time.time() - t_nav, 3)
            if way is None:
                why = "nav2: KinDER base motion planning failed"
            else:
                for (x, y, r) in way:
                    b = [st["obs"][idx[("robot", k)]] for k in ("pos_base_x", "pos_base_y", "pos_base_rot")]
                    act = np.zeros(11)
                    act[:3] = [x - b[0], y - b[1], _wrap(r - b[2])]
                    row = step(act, "nav2")
                    if max(abs(row["base"][0] - x), abs(row["base"][1] - y)) > 1e-6:
                        why = "nav2: base step reverted"
                        break
                res["B_err"] = float(np.max(np.abs(np.subtract(
                    [st["obs"][idx[("robot", k)]] for k in ("pos_base_x", "pos_base_y", "pos_base_rot")], ref["B"]))))
        if why is None:
            ee = inner.robot.arm.get_end_effector_pose()
            ee_from_obj = multiply_poses(ee.invert(), get_pose(cube_id, cid))
            b_state = {"base": [float(st["obs"][idx[("robot", k)]]) for k in ("pos_base_x", "pos_base_y", "pos_base_rot")],
                       "q": q_now().tolist(),
                       "grasp_tf_robot_field": [float(st["obs"][idx[("robot", k)]]) for k in
                                                ("grasp_tf_x", "grasp_tf_y", "grasp_tf_z", "grasp_tf_qx", "grasp_tf_qy",
                                                 "grasp_tf_qz", "grasp_tf_qw")],
                       "evaluator_only_ee_from_obj": [list(ee_from_obj.position), list(ee_from_obj.orientation)]}
            (a.out / "b_state.json").write_text(json.dumps(b_state, indent=1))
            res["b_state_written"] = True
            if a.p2 is not None:
                why = run_cutamp(a.p2, "P2")
                if why is None and not st["term"]:
                    why = "P2 ended without termination"
            else:
                why = "stopped after nav2 (stage p1)"
    except BaseException as e:  # noqa: BLE001
        import traceback
        why = f"exception: {type(e).__name__}: {e}"[:400]
        res["traceback"] = traceback.format_exc()[-1500:]
    res["stop"] = why
    res.update(steps=st["n"], success=bool(st["term"]), wall_s=round(time.time() - t0, 2))
    res.update(probe.finalize(bool(st["term"])))
    log.close()
    if writer is not None:
        writer.close()
        cw.close()
    env.close()
    (a.out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    c = res.get("contract", {})
    print(json.dumps({"stop": why, "steps": st["n"], "success": res["success"], "MC": c.get("failure_category"),
                      "gap": (c.get("final") or {}).get("bottom_minus_board2_top_mm"),
                      "reverts": c.get("n_reverts_manip"), "minz": c.get("min_arm_aabb_z_mm")}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--arm", default="R1", choices=["R1", "R2"])
    r.add_argument("--cache-root", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--video", action="store_true", help="read-only close-up render of the K execution")
    x = sub.add_parser("exec")
    x.add_argument("--ref", type=Path, required=True)
    x.add_argument("--cache-root", type=Path, required=True)
    x.add_argument("--p1", type=Path, required=True)
    x.add_argument("--p2", type=Path)
    x.add_argument("--out", type=Path, required=True)
    x.add_argument("--video", action="store_true")
    x.add_argument("--gdr", action="store_true", help="apply the Phase B GDR controller after a refused release")
    a = ap.parse_args()
    import kinder
    kinder.register_all_environments()
    {"ref": cmd_ref, "exec": cmd_exec}[a.cmd](a)


if __name__ == "__main__":
    main()
