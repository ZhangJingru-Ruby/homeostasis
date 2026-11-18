"""S2 G3 (homeostasis .venv, CPU): execute the frozen S2-smoke v1.2 cuTAMP Kinova trajectories in KinDER Shelf3D.

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-18_spec_g3-execute-v1-2-trajectory-in-kinder.md
- Start state: reset(seed=0), replay the P3 scan, then run the D1-patched R1 agent only through its navigation phase
  (stop BEFORE the first action with a nonzero arm/gripper component) = KinDER's own pick base pose (shared nav).
- Then replay cuTAMP events in order. Trajectory waypoints -> joint-delta actions (split only if > max_action_mag).
  After every step the achieved joints (pybullet, float64) must equal the commanded ones (<= 1e-5 rad); otherwise
  KinDER silently reverted the step (collision) -> stop the seed. Grasp / release are judged by KinDER's own rules.
- Stop the seed after "open" (pre-registered: release rejected, Shelf3D surfaces = {"shelf"}).
No re-planning, retiming or smoothing; env config untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

W09 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(W09)]
import p3_run  # noqa: E402  (puts this worktree's src/ and experiments/w09 on sys.path)

TRACK_TOL, START_TOL, BASE_TOL, ATTACH_TOL = 1e-5, 1e-3, 1e-6, 1e-6
GIF_STRIDE, GIF_SCALE = 3, 0.5


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_seed(seed: int, a, rows_g2bc: list, manifest: dict, pick: dict, q_init: list) -> dict:
    import imageio.v2 as imageio
    import kinder
    import pybullet as p
    from PIL import Image
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from pybullet_helpers.geometry import get_pose, multiply_poses
    from homeostasis.perception.perceived_state import field_index

    t0 = time.time()
    npz_path = a.plans / f"seed{seed}" / "trajectories.npz"
    rel = str(npz_path.resolve().relative_to(a.workspace))
    res: dict = {"seed": seed, "npz": rel, "npz_sha256": sha256(npz_path)}
    assert manifest.get(rel) == res["npz_sha256"], f"npz sha mismatch for seed {seed}"
    trajs = np.load(npz_path)
    events = next(r for r in rows_g2bc if r["seed"] == seed)["events"]
    out = a.out / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    env = kinder.make(p3_run.ENV_ID, render_mode="rgb_array")
    obs, info = env.reset(seed=0)
    for act in np.load(a.p3_root / "data" / "seed0" / "scan_actions.npy"):
        obs, *_ = env.step(act)
    inner = env.unwrapped._object_centric_env
    max_mag = float(inner.config.max_action_mag)
    idx = field_index(env.observation_space)
    cube_id = inner._object_name_to_pybullet_id("cube0")
    cid = inner.physics_client_id

    def q_now() -> np.ndarray:
        return np.asarray(inner._robot_arm.get_joint_positions()[:7], dtype=np.float64)

    def flags(o) -> tuple[float, float]:
        return float(o[idx[("robot", "grasp_active")]]), float(o[idx[("cube0", "grasp_active")]])

    writer = imageio.get_writer(out / "overview.mp4", fps=p3_run.VIDEO_FPS, codec="libx264", quality=7,
                                macro_block_size=8)
    gif: list = []

    def frame(n: int) -> None:
        img = p3_run.camera_strip(env)
        writer.append_data(img)
        if n % GIF_STRIDE == 0:
            im = Image.fromarray(img)
            gif.append(im.resize((int(im.width * GIF_SCALE), int(im.height * GIF_SCALE))))

    # --- start state: shared KinDER navigation (R1 agent, navigation phase only)
    p3_planner_patch = __import__("p3_planner_patch")
    res["planner_patch"] = p3_planner_patch.apply()
    models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                            num_objects=p3_run.NUM_OBJECTS)
    agent = BilevelPlanningAgent(models, seed=0, **p3_run.AGENT_KWARGS)
    agent.reset(obs, info)
    nstep, nav = 0, 0
    frame(nstep)
    while True:
        act = agent.step()
        if np.any(act[3:10] != 0) or act[10] != 0:
            break
        obs, _, term, trunc, info = env.step(act)
        agent.update(obs, 0.0, term or trunc, info)
        nav += 1
        nstep += 1
        frame(nstep)
        assert nav < 500, "navigation phase did not end"
    f = pick["pre_grasp_fields"]
    base = inner.robot.get_base()
    base_err = max(abs(base.x - f["robot.pos_base_x"]), abs(base.y - f["robot.pos_base_y"]),
                   abs(base.rot - f["robot.pos_base_rot"]))
    first = trajs[f"{events[0]['k']:02d}_{events[0]['label']}"]
    res["start"] = {"nav_steps": nav, "base": [base.x, base.y, base.rot], "base_err": base_err,
                    "q_err_vs_q_init": float(np.max(np.abs(q_now() - np.asarray(q_init)))),
                    "q_err_vs_traj0": float(np.max(np.abs(q_now() - first[0]))), "max_action_mag": max_mag}
    ok = (base_err <= BASE_TOL and res["start"]["q_err_vs_q_init"] <= START_TOL
          and res["start"]["q_err_vs_traj0"] <= START_TOL)
    res["start"]["ok"] = bool(ok)
    log = (out / "steps.jsonl").open("w")
    stop, holding, ee_from_cube0, cube_z0 = None, False, None, float(get_pose(cube_id, cid).position[2])
    seg: dict = {}
    max_attach_drift, max_cube_z, max_err = 0.0, cube_z0, 0.0

    def ee_from_cube():
        return multiply_poses(inner._robot_arm.get_end_effector_pose().invert(), get_pose(cube_id, cid))

    def step(act: np.ndarray, k: int, label: str, j: int, sub: int, cmd=None) -> dict:
        nonlocal obs, nstep, max_attach_drift, max_cube_z, max_err
        obs, _, term, trunc, _ = env.step(act.astype(np.float32))
        nstep += 1
        frame(nstep)
        q = q_now()
        err = float(np.max(np.abs(q - cmd))) if cmd is not None else 0.0
        cube = get_pose(cube_id, cid)
        row = {"n": nstep, "k": k, "label": label, "j": j, "sub": sub, "dmax": float(np.max(np.abs(act[3:10]))),
               "track_err": err, "grasp": flags(obs), "cube_xyz": list(map(float, cube.position)),
               "ee_xyz": list(map(float, inner._robot_arm.get_end_effector_pose().position)),
               "terminated": bool(term), "truncated": bool(trunc)}
        if holding and ee_from_cube0 is not None:
            d = float(np.linalg.norm(np.subtract(ee_from_cube().position, ee_from_cube0.position)))
            row["attach_drift_m"] = d
            max_attach_drift = max(max_attach_drift, d)
            max_cube_z = max(max_cube_z, float(cube.position[2]))
        max_err = max(max_err, err)
        log.write(json.dumps(row) + "\n")
        return row

    for e in (events if ok else []):
        k, label = e["k"], e["label"]
        if e["type"] == "trajectory":
            tr = trajs[f"{k:02d}_{label}"]
            s = seg.setdefault(f"{k:02d}_{label}", {"waypoints": int(tr.shape[0]), "env_steps": 0, "max_err": 0.0})
            s["start_err"] = float(np.max(np.abs(q_now() - tr[0])))
            if s["start_err"] > START_TOL:
                stop = f"segment_start_mismatch k={k}"
                break
            for j in range(1, tr.shape[0]):
                q0 = q_now()
                delta = tr[j] - q0
                nsub = max(1, math.ceil(float(np.max(np.abs(delta))) / max_mag - 1e-12))
                for i in range(1, nsub + 1):
                    cmd = q0 + delta * (i / nsub)
                    act = np.zeros(11)
                    act[3:10] = cmd - q_now()
                    row = step(act, k, label, j, i, cmd)
                    s["env_steps"] += 1
                    s["max_err"] = max(s["max_err"], row["track_err"])
                    if row["track_err"] > TRACK_TOL:
                        stop = f"silent_revert k={k} j={j} sub={i} err={row['track_err']:.3e}"
                        break
                if stop:
                    break
            if stop:
                break
        elif e.get("action") == "close":
            act = np.zeros(11)
            act[10] = -1.0
            row = step(act, k, label, -1, 0)
            res["grasp"] = {"robot_grasp_active": row["grasp"][0], "cube_grasp_active": row["grasp"][1],
                            "finger_state": float(inner._robot_arm.get_finger_state()),
                            "q_moved": float(np.max(np.abs(q_now() - tr[-1])))}
            if row["grasp"] != (1.0, 1.0):
                stop = "grasp_rejected"
                break
            holding, ee_from_cube0 = True, ee_from_cube()
            res["grasp"]["ee_from_cube_xyz"] = list(map(float, ee_from_cube0.position))
        elif e.get("action") == "open":
            act = np.zeros(11)
            act[10] = 1.0
            row = step(act, k, label, -1, 0)
            res["release"] = {"accepted": row["grasp"] == (0.0, 0.0), "grasp_after_open": row["grasp"],
                              "cube_xyz": row["cube_xyz"],
                              "predicted": "rejected (Shelf3D _get_surface_object_names = {'shelf'})"}
            stop = "stopped_after_open (per spec)"
            break
    log.close()
    writer.close()
    if gif:
        gif[0].save(out / "overview.gif", save_all=True, append_images=gif[1:],
                    duration=int(1000 * GIF_STRIDE / p3_run.VIDEO_FPS), loop=0)
    env.close()
    pick_ok = ok and res.get("grasp", {}).get("robot_grasp_active") == 1.0 and all(
        v["max_err"] <= TRACK_TOL for kk, v in seg.items() if "Pick" in kk)
    carry_keys = [kk for kk in seg if "Place" in kk]
    carry_ok = bool(pick_ok and len(carry_keys) == 3 and all(seg[kk]["max_err"] <= TRACK_TOL for kk in carry_keys)
                    and "release" in res and max_attach_drift <= ATTACH_TOL)
    res.update(segments=seg, stop_reason=stop, env_steps_total=nstep, max_track_err=max_err,
               max_attach_drift_m=max_attach_drift, cube_z0=cube_z0, max_cube_lift_m=max_cube_z - cube_z0,
               pick_pass=bool(pick_ok), carry_pass=carry_ok, wall_s=round(time.time() - t0, 2))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--plans", type=Path, required=True, help="S2/smoke/G2/cutamp_v1.2")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pick_state", type=Path, required=True)
    ap.add_argument("--p3_root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    a.workspace = a.workspace.resolve()
    manifest = json.loads(a.manifest.read_text())["sha256"]
    rows = json.loads((a.plans / "g2bc.json").read_text())
    pick = json.loads(a.pick_state.read_text())["pick"]
    q_init = json.loads((a.p3_root / "data" / "seed0" / "post_scan_proprioception.json").read_text())["arm_joints_rad"]
    import kinder
    kinder.register_all_environments()
    summary = []
    for s in a.seeds:
        try:
            r = run_seed(s, a, rows, manifest, pick, q_init)
        except Exception as e:  # noqa: BLE001 - record and continue with the next seed (spec stop rule)
            r = {"seed": s, "exception": f"{type(e).__name__}: {e}"[:600], "pick_pass": False, "carry_pass": False}
        summary.append({k: r.get(k) for k in ("seed", "pick_pass", "carry_pass", "stop_reason", "env_steps_total",
                                              "max_track_err", "max_attach_drift_m", "max_cube_lift_m", "wall_s",
                                              "exception")} | {"release": r.get("release", {}).get("accepted"),
                                                               "start_ok": r.get("start", {}).get("ok")})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
