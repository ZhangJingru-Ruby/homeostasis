"""W09 P2c step 1: full W09-P2-D6r2 scans for fusion dev (spec 2026-11-17 p2c, 50f785b).

Units: N_seed{0,1,2} (natural) and 8 NEW stress placements in the seed-0 scene (yaw 0).
Per unique view (S1 base+wrist, S1b/S2 wrist): estimator files views/<id>.npz
(rgb, depth, K, T, camera, self_mask) + views/<id>.json (whitelisted proprioception);
evaluator files evaluator/<id>.npz (cube, shelf oracle masks) + evaluator/gt.json
(cube box, shelf link boxes, shelf base pose). The estimator never reads evaluator/.

Usage (from code/homeostasis): .venv/bin/python experiments/w09/p2c_capture.py --out <P2c>
"""

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "w09")]

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
CUBE_Z = 0.025


def stress_placements() -> list[dict]:
    """8 new positions (none used in P2b): 4 corner-region, 2 near-robot, 2 mid-range."""
    out = [{"name": f"corner_{n}", "xy": xy} for n, xy in
           (("a", (0.92, 0.98)), ("b", (-0.98, 0.92)), ("c", (-0.92, -0.98)), ("d", (0.98, -0.92)))]
    for name, r, deg in (("near_a", 0.36, 22.5), ("near_b", 0.36, 202.5), ("mid_a", 0.7, 67.5), ("mid_b", 0.7, 247.5)):
        a = math.radians(deg)
        out.append({"name": name, "xy": (r * math.cos(a), r * math.sin(a))})
    return out


def unique_view(phase: str, cam: str) -> bool:
    return phase == "S1_base_sweep" or cam == "wrist"


def run_unit(job: dict) -> dict:
    import pybullet as p
    from pybullet_helpers.geometry import Pose, set_pose
    from pybullet_helpers.inverse_kinematics import check_body_collisions
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    from p1_scan_fusion import Oracle

    t0 = time.time()
    out = Path(job["out"]) / "data" / job["unit"]
    (out / "views").mkdir(parents=True, exist_ok=True)
    (out / "evaluator").mkdir(parents=True, exist_ok=True)
    ad, kin = KinderEnvironmentAdapter(ENV_ID), PinnedRobotKinematics()
    ad.reset(job["seed"])
    orc = Oracle(ad)
    placed = None
    if job.get("xy") is not None:
        x, y = job["xy"]
        r0, a = math.hypot(x, y), math.atan2(y, x)
        base_id = ad.env.unwrapped._object_centric_env.robot.base.robot_id
        for dr in np.arange(0.0, 0.5, 0.01):
            px, py = (r0 + dr) * math.cos(a), (r0 + dr) * math.sin(a)
            set_pose(orc.cube, Pose((px, py, CUBE_Z), (0, 0, 0, 1)), orc.client)
            if not check_body_collisions(orc.cube, base_id, orc.client):
                placed = (float(px), float(py))
                break
        assert placed is not None, job
    rows = []

    def on_view(v):
        for cam, f in v.frames.items():
            if not unique_view(v.phase, cam):
                continue
            vid = f"{v.index:02d}_{v.phase}_{cam}"
            np.savez_compressed(out / "views" / f"{vid}.npz", rgb=f.rgb, depth=f.depth_m, K=f.intrinsics,
                                T=f.cam_to_world, camera=f.camera_id, self_mask=v.self_masks[cam])
            (out / "views" / f"{vid}.json").write_text(json.dumps(
                {"phase": v.phase, "checkpoint": v.checkpoint, "env_step": v.env_step, "camera": cam,
                 "proprioception": dataclasses.asdict(v.proprioception)}))
            lab, link = orc.labels(evaluator_segmentation(ad, cam))
            np.savez_compressed(out / "evaluator" / f"{vid}.npz", cube=lab == 1, shelf=lab == 2, shelf_link=np.where(lab == 2, link, -9).astype(np.int8))
            rows.append({"id": vid, "camera": cam, "phase": v.phase, "cube_px": int((lab == 1).sum()),
                         "shelf_px": int((lab == 2).sum())})

    run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    boxes = orc.boxes()
    sp, sq = p.getBasePositionAndOrientation(orc.shelf, physicsClientId=orc.client)
    gt = {"cube0": [{"center": list(map(float, c)), "rot": np.asarray(r).tolist(), "half": list(map(float, h))}
                    for c, r, h in boxes["cube0"]],
          "shelf_links": [{"link": int(lk), "center": list(map(float, c)), "rot": np.asarray(r).tolist(),
                           "half": list(map(float, h))} for lk, (c, r, h) in boxes["shelf"]],
          "shelf_base_pose": {"position": list(sp), "quat_xyzw": list(sq)}}
    (out / "evaluator" / "gt.json").write_text(json.dumps(gt))
    ad.close()
    kin.close()
    return {"unit": job["unit"], "kind": job["kind"], "seed": job["seed"], "requested_xy": job.get("xy"),
            "placed_xy": placed, "images": rows, "s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    jobs = [{"out": str(args.out), "unit": f"N_seed{s}", "seed": s, "kind": "N"} for s in (0, 1, 2)]
    jobs += [{"out": str(args.out), "unit": f"S_{q['name']}", "seed": 0, "kind": "S", "xy": q["xy"]}
             for q in stress_placements()]
    t0 = time.time()
    with mp.get_context("spawn").Pool(11) as pool:
        res = pool.map(run_unit, jobs)
    (args.out / "index.json").write_text(json.dumps(
        {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p2c-fusion.md",
         "protocol": "W09-P2-D6r2", "units": res}, indent=1))
    print(json.dumps([(r["unit"], r["placed_xy"], len(r["images"]), max(i["cube_px"] for i in r["images"]),
                       sum(i["cube_px"] >= 200 for i in r["images"])) for r in res]),
          f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
