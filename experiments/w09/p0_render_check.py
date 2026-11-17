"""W09 P0-b render check (spec 2026-11-17 p0-unblock, tasks 3-4).

Dev seeds 0-2 only. Two single-episode branches per seed, real env.step only:
  * base_yaw: reset, then base yaw 0, pi/4, ..., pi (plan D6 protocol);
  * wrist_lookup: replicates W08 E1d-B wrist branch (base +45 deg, then arm
    joint index 5 +0.15 rad x 9; views at steps 6-9). Needed because the shelf
    (~3.1 m away) never enters the downward-pitched base camera (W08 E1d-B).
At each view and camera:
  (i)  our RGB vs KinDER render_base_camera()/render_ee_camera() pixel diff;
  (ii) simulator camera pose vs whitelisted-FK camera pose;
  (iii) ORACLE geometry check: back-project cube/shelf pixels (evaluator-only
       segmentation) with FK pose + linear depth; distance to GT box surfaces.
Oracle data is used only for scoring; nothing feeds an estimator.

Usage (from code/homeostasis):
  .venv/bin/python experiments/w09/p0_render_check.py --out <dir>
"""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image
from scipy.spatial.transform import Rotation

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
from homeostasis.adapters.kinder_rgbd import (
    acquire_rgbd_frames, backproject, evaluator_segmentation, simulator_camera_specs,
)

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
SEEDS = (0, 1, 2)
N_CHECKPOINTS = 5  # yaw offsets 0, pi/4, pi/2, 3pi/4, pi
YAW_PER_CHECKPOINT = math.pi / 4
SUBSTEPS = 4  # pi/16 per env.step < max_action_mag 0.2
WRIST_JOINT, WRIST_STEP, WRIST_STEPS, WRIST_FIRST_VIEW = 5, 0.15, 9, 6


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def link_boxes(body: int, link: int, client: int):
    """[(world_pos, world_rot(3x3), half_extents)] for GEOM_BOX collision shapes."""
    if link == -1:
        pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=client)
    else:
        st = p.getLinkState(body, link, physicsClientId=client)
        pos, orn = st[0], st[1]
    out = []
    for shape in p.getCollisionShapeData(body, link, physicsClientId=client):
        if shape[2] != p.GEOM_BOX:
            continue
        wpos, worn = p.multiplyTransforms(pos, orn, shape[5], shape[6])
        out.append((np.array(wpos), Rotation.from_quat(worn).as_matrix(),
                    np.array(shape[3]) / 2.0))
    return out


def box_abs_sdf(points: np.ndarray, boxes) -> np.ndarray:
    """|signed distance| to the nearest of the given boxes."""
    best = np.full(len(points), np.inf)
    for center, rot, half in boxes:
        local = (points - center) @ rot  # world -> box frame
        q = np.abs(local) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        best = np.minimum(best, np.abs(outside + inside))
    return best


def depth_png(depth: np.ndarray, max_m: float = 5.0) -> np.ndarray:
    import matplotlib.cm as cm
    d = np.clip(depth / max_m, 0, 1)
    return (cm.viridis(1 - d)[:, :, :3] * 255).astype(np.uint8)


def scored_points(frame, seg, body: int, client: int) -> np.ndarray:
    ids = seg & ((1 << 24) - 1)
    links = (seg >> 24) - 1
    dists = []
    for link in np.unique(links[ids == body]):
        mask = (ids == body) & (links == link)
        pts = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
        boxes = link_boxes(body, int(link), client)
        if boxes and len(pts):
            dists.append(box_abs_sdf(pts, boxes))
    return np.concatenate(dists) if dists else np.zeros(0)


def stats(d: np.ndarray) -> dict:
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "median_mm": float(np.median(d) * 1e3),
            "p95_mm": float(np.percentile(d, 95) * 1e3), "max_mm": float(d.max() * 1e3)}


def step(adapter, index: int, value: float) -> None:
    action = np.zeros(adapter.env.action_space.shape, dtype=np.float32)
    action[index] = value
    adapter.step_robot(action)  # real env.step; refreshes whitelisted proprioception


def evaluate_views(adapter, kin, seed, label, extra, records, pooled, out, cameras):
    inner = adapter.env.unwrapped._object_centric_env
    client = inner.physics_client_id
    bodies = {"cube0": inner._cubes["cube0"], "shelf": inner._shelf_id}
    frames = acquire_rgbd_frames(adapter, kin)
    sim_specs = simulator_camera_specs(inner)
    refs = {"base": inner.render_base_camera, "wrist": inner.render_ee_camera}
    for cam in cameras:
        frame = frames[cam]
        rgb_diff = np.abs(frame.rgb.astype(int) - refs[cam]().astype(int))
        sim = sim_specs[cam]
        rot_err = (Rotation.from_matrix(frame.cam_to_world[:3, :3]).inv()
                   * Rotation.from_quat(sim["quat_xyzw"])).magnitude()
        seg = evaluator_segmentation(adapter, cam)
        rec = {"seed": seed, "view": label, **extra, "camera": cam,
               "rgb_max_abs_diff": int(rgb_diff.max()),
               "fk_vs_sim_pos_err_m": float(np.linalg.norm(
                   frame.cam_to_world[:3, 3] - np.array(sim["position"]))),
               "fk_vs_sim_rot_err_rad": float(rot_err),
               "depth_min_m": float(frame.depth_m.min()),
               "depth_finite": bool(np.isfinite(frame.depth_m).all())}
        for name, body in bodies.items():
            d = scored_points(frame, seg, body, client)
            rec[name] = stats(d)
            pooled[name].append(d)
        records.append(rec)
        Image.fromarray(np.concatenate([frame.rgb, depth_png(frame.depth_m)], axis=1)
                        ).save(out / f"seed{seed}_{label}_{cam}_rgb_depth.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    kin = PinnedRobotKinematics()
    records, pooled = [], {"cube0": [], "shelf": []}
    t0 = time.time()
    for seed in SEEDS:
        adapter = KinderEnvironmentAdapter(ENV_ID)
        adapter.reset(seed)
        for k in range(N_CHECKPOINTS):
            for _ in range(SUBSTEPS if k else 0):
                step(adapter, 2, YAW_PER_CHECKPOINT / SUBSTEPS)
            evaluate_views(adapter, kin, seed, f"yaw{k}",
                           {"branch": "base_yaw", "yaw_offset_rad": k * YAW_PER_CHECKPOINT},
                           records, pooled, args.out, ("base", "wrist"))
        adapter.close()
        adapter = KinderEnvironmentAdapter(ENV_ID)
        adapter.reset(seed)
        for _ in range(4):
            step(adapter, 2, math.pi / 16)
        for i in range(1, WRIST_STEPS + 1):
            step(adapter, -8 + WRIST_JOINT, WRIST_STEP)
            if i >= WRIST_FIRST_VIEW:
                evaluate_views(adapter, kin, seed, f"wristup{i}",
                               {"branch": "wrist_lookup", "arm_step": i},
                               records, pooled, args.out, ("wrist",))
        adapter.close()
    kin.close()

    summary = {"pooled": {n: stats(np.concatenate(v)) for n, v in pooled.items()},
               "views_with_pixels": {}}
    for seed in SEEDS:
        for branch in ("base_yaw", "wrist_lookup"):
            rs = [r for r in records if r["seed"] == seed and r["branch"] == branch]
            summary["views_with_pixels"][f"seed{seed}_{branch}"] = {
                n: sum(r[n]["n"] > 0 for r in rs) for n in pooled} | {"views": len(rs)}
    summary["max_rgb_abs_diff"] = max(r["rgb_max_abs_diff"] for r in records)
    summary["max_fk_vs_sim_pos_err_m"] = max(r["fk_vs_sim_pos_err_m"] for r in records)
    summary["max_fk_vs_sim_rot_err_rad"] = max(r["fk_vs_sim_rot_err_rad"] for r in records)
    meta = {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p0-unblock.md",
            "env_id": ENV_ID, "seeds": list(SEEDS),
            "base_yaw": {"checkpoints": N_CHECKPOINTS, "yaw_per_checkpoint_rad": YAW_PER_CHECKPOINT,
                         "substeps": SUBSTEPS},
            "wrist_lookup": {"base_yaw_rad": math.pi / 4, "joint_index": WRIST_JOINT,
                             "step_rad": WRIST_STEP, "steps": WRIST_STEPS,
                             "views_from_step": WRIST_FIRST_VIEW},
            "homeostasis_head": git_head(root),
            "kindergarden_head": git_head(root.parent / "kindergarden"),
            "pybullet_connection": "DIRECT (KinDER default)",
            "renderer_flag": "ER_BULLET_HARDWARE_OPENGL", "elapsed_s": time.time() - t0}
    (args.out / "metrics.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "records": records}, indent=1))
    print(json.dumps({"summary": summary, "elapsed_s": meta["elapsed_s"]}, indent=1))


if __name__ == "__main__":
    main()
