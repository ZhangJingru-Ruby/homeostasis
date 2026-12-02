"""Reconstructed planning for every MOVE inside the household loop (mode flag `+recon`).
Before tick 0 (declared calibration): empty-scene depth at the recon view poses (cubes off-stage, no resident body yet).
At a MOVE: the robot visits the recon views, detects small objects (A4 background-depth clusters, multi-view fused),
fits each with W09 fit_cube against declared support planes, picks the target BY ROLE (the instance nearest the declared
DESK_FLOOR spot), and plans from an observation vector whose cube poses are all perceived (robot fields = own
proprioception; shelf pose + cube size = declared priors). Simulator truth is never read here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "a4", HERE.parent / "a5", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RECON_VIEWS = (("S1b", 6), ("S2", 6), ("S2", 1), ("S2", 2))
OFF = [6.0, 6.0, -3.0, 0.0, 0.0, 0.0, 1.0]


def capture(env, inner, counter, mon, poses=RECON_VIEWS):
    """Robot-side RGB-D + K/T (FK). Returns (views, last env obs)."""
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, extract_simulated_proprioception
    from homeostasis.adapters.kinder_rgbd import calibration_to_matrices, render_camera_rgbd, simulator_camera_specs
    from household.robot import goto, pose_target
    kin = PinnedRobotKinematics()
    views, obs = [], None
    for ph, k in poses:
        tg = pose_target(ph, k)
        obs, _ = goto(env, counter, tg["base"], tg["arm"], mon)
        st = extract_simulated_proprioception(obs, env.observation_space)
        cams = {c.camera_id: calibration_to_matrices(c) for c in kin.camera_calibration(st)}
        for cam, s in simulator_camera_specs(inner).items():
            rgb, depth, _ = render_camera_rgbd(inner.physics_client_id, s["position"], s["quat_xyzw"], s["width"],
                                               s["height"], s["fov"], segmentation=False)
            K, T = cams[cam]
            views.append({"view": f"{ph}-{k}_{cam}", "rgb": np.asarray(rgb)[..., :3], "depth": np.asarray(depth, float),
                          "K": K, "T": T})
    return views, obs


def calibrate_background(env, inner, guard, counter, mon) -> dict:
    """Declared calibration step (scene setup, before tick 0): cubes off-stage, depth per recon view."""
    guard.set_cube_poses("scenario_setup", {o: OFF for o in inner._cubes}, tick=-1)
    views, _ = capture(env, inner, counter, mon)
    return {v["view"]: v["depth"] for v in views}


def plan_obs(env, inner, binding, counter, mon, bgs: dict) -> tuple[np.ndarray | None, dict]:
    from cube_tracker import P, backproject, detect_view, fuse
    from homeostasis.perception.perceived_state import field_index
    from homeostasis.perception.scene import SceneParams, fit_cube
    views, obs = capture(env, inner, counter, mon)
    dets = [d for v in views for d in detect_view(v, bgs[v["view"]], P)]
    inst = fuse(dets, P)
    vb = {v["view"]: v for v in views}
    rec = {"n_instances": len(inst), "views": [v["view"] for v in views]}
    dfxy = np.array(binding.desk_floor_xy, float)
    if len(inst) != len(inner._cubes):
        rec["failure"] = f"instance count {len(inst)} != {len(inner._cubes)} known objects"
        return None, rec
    tgt = min(inst, key=lambda i: np.linalg.norm(i["xyz"][:2] - dfxy))
    if np.linalg.norm(tgt["xyz"][:2] - dfxy) > 0.3:
        rec["failure"] = "no instance at DESK_FLOOR"
        return None, rec
    fits = []
    for it in [tgt] + [i for i in inst if i is not tgt]:
        pts = np.concatenate([backproject(vb[d["view"]]["depth"], vb[d["view"]]["K"], vb[d["view"]]["T"])[d["_mask"]]
                              for d in it["dets"]])
        c = np.median(pts, 0)
        tops = [0.0]
        if np.hypot(c[0] - binding.geom.shelf_xy[0], c[1] - binding.geom.shelf_xy[1]) < 0.5:
            tops += [float(z) for z in binding.geom.board_top]
        z = max(t for t in tops if t <= c[2] + 0.005)
        pts = pts[pts[:, 2] > z + 0.003]
        fits.append(fit_cube(pts, (np.array([0.0, 0.0, 1.0]), -z), SceneParams()))
    # slot assignment by role: the target fills the MOVE target's slot (cube1 by the loop's convention), the rest the
    # remaining slots; no simulator id is consulted
    idx = field_index(env.observation_space)
    out = np.array(obs, copy=True)
    slots = ["cube1"] + [o for o in sorted(inner._cubes) if o != "cube1"]
    for o, f in zip(slots, fits):
        for k, v in zip(("pose_x", "pose_y", "pose_z"), f["pose"]["position"]):
            out[idx[(o, k)]] = v
        for k, v in zip(("pose_qx", "pose_qy", "pose_qz", "pose_qw"), f["pose"]["quat_xyzw"]):
            out[idx[(o, k)]] = v
    rec["fits"] = {o: [round(float(x), 4) for x in f["pose"]["position"]] for o, f in zip(slots, fits)}
    return out, rec
