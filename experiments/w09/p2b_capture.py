"""W09 P2b step 1: capture the detector bake-off image sets (spec 2026-11-17 p2b).

N: dev seeds 0-2, one W09-P2-D6r2 scan each, 64 unique images per seed (the S1b/S2
   base-camera views are skipped because they duplicate S1's; verified in P2a).
S: stress placements of the cube in the seed-0 scene (yaw 0), evaluator-placed.
   For each placement keep the 2 unique views with the most oracle cube px; for
   calibration (C) placements also keep 2 deterministic views with 0 cube px.

Estimator-facing files (views/*.npz: rgb, depth, K, T) are kept apart from evaluator
files (evaluator/*.npz: oracle masks; gt.json: oracle boxes). The detector runner
reads views/ only.

Usage (from code/homeostasis): .venv/bin/python experiments/w09/p2b_capture.py --out <P2b>
"""

import argparse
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
N_SEEDS = (0, 1, 2)
CUBE_Z = 0.025
RINGS = (0.32, 0.6, 0.9)


def placements() -> list[dict]:
    """32 stress placements and their C/E split, exactly as in the spec."""
    out = []
    for ri, r in enumerate(RINGS):
        for k in range(8):
            a = k * math.pi / 4
            out.append({"name": f"ring{r:.2f}_az{k * 45:03d}", "xy": (r * math.cos(a), r * math.sin(a)),
                        "split": "C" if k % 2 else "E", "kind": "ring"})
    for sx, sy, split in ((1, 1, "C"), (-1, -1, "C"), (1, -1, "E"), (-1, 1, "E")):
        out.append({"name": f"corner{sx:+d}{sy:+d}", "xy": (0.97 * sx, 0.97 * sy), "split": split, "kind": "corner"})
    for xy, split in (((0.97, 0.0), "C"), ((-0.97, 0.0), "C"), ((0.0, 0.97), "E"), ((0.0, -0.97), "E")):
        out.append({"name": f"edge{xy[0]:+.2f}{xy[1]:+.2f}", "xy": xy, "split": split, "kind": "edge"})
    return out


def unique_view(phase: str, cam: str) -> bool:
    return phase == "S1_base_sweep" or cam == "wrist"


def run_unit(job: dict) -> dict:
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
    if job.get("xy") is not None:  # evaluator-side placement, nearest feasible point along the ray
        x, y = job["xy"]
        r0, a = math.hypot(x, y), math.atan2(y, x)
        for dr in np.arange(0.0, 0.5, 0.01):
            px, py = (r0 + dr) * math.cos(a), (r0 + dr) * math.sin(a)
            set_pose(orc.cube, Pose((px, py, CUBE_Z), (0, 0, 0, 1)), orc.client)
            if not check_body_collisions(orc.cube, orc.adapter.env.unwrapped._object_centric_env.robot.base.robot_id,
                                         orc.client):
                placed = (float(px), float(py))
                break
        assert placed is not None, job

    kept = []

    def on_view(v):
        for cam, f in v.frames.items():
            if not unique_view(v.phase, cam):
                continue
            lab, _ = orc.labels(evaluator_segmentation(ad, cam))
            kept.append({"id": f"{v.index:02d}_{v.phase}_{cam}", "phase": v.phase, "checkpoint": v.checkpoint,
                         "camera": cam, "frame": f, "cube": lab == 1, "shelf": lab == 2})

    run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    gt = {k: [] for k in ("cube0", "shelf")}
    for c, rot, half in orc.boxes()["cube0"]:
        gt["cube0"].append({"center": list(map(float, c)), "rot": np.asarray(rot).tolist(), "half": list(map(float, half))})
    for link, (c, rot, half) in orc.boxes()["shelf"]:
        gt["shelf"].append({"link": link, "center": list(map(float, c)), "rot": np.asarray(rot).tolist(),
                            "half": list(map(float, half))})
    ad.close()
    kin.close()

    if job["kind"] == "N":
        sel = kept
    else:
        px = np.array([k["cube"].sum() for k in kept])
        order = np.argsort(-px, kind="stable")
        sel = [kept[i] for i in order[:2]]
        if job["split"] == "C":
            zeros = [k for k in kept if not k["cube"].any()]
            rng = np.random.default_rng(1000 + job["index"])
            sel += [zeros[i] for i in sorted(rng.choice(len(zeros), 2, replace=False))]
    rows = []
    for k in sel:
        f = k["frame"]
        np.savez_compressed(out / "views" / f"{k['id']}.npz", rgb=f.rgb, depth=f.depth_m,
                            K=f.intrinsics, T=f.cam_to_world, camera=f.camera_id)
        np.savez_compressed(out / "evaluator" / f"{k['id']}.npz", cube=k["cube"], shelf=k["shelf"])
        rows.append({"unit": job["unit"], "id": k["id"], "phase": k["phase"], "checkpoint": k["checkpoint"],
                     "camera": k["camera"], "cube_px": int(k["cube"].sum()), "shelf_px": int(k["shelf"].sum())})
    (out / "evaluator" / "gt.json").write_text(json.dumps(gt))
    return {"unit": job["unit"], "kind": job["kind"], "split": job.get("split", "N"), "seed": job["seed"],
            "requested_xy": job.get("xy"), "placed_xy": placed, "images": rows, "s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    jobs = [{"out": str(args.out), "unit": f"N_seed{s}", "seed": s, "kind": "N"} for s in N_SEEDS]
    for i, p in enumerate(placements()):
        jobs.append({"out": str(args.out), "unit": f"S_{p['name']}", "seed": 0, "kind": "S", "xy": p["xy"],
                     "split": p["split"], "index": i})
    t0 = time.time()
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(run_unit, jobs)
    index = {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p2b-detector-bakeoff.md",
             "protocol": "W09-P2-D6r2", "units": res}
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    n_img = sum(len(r["images"]) for r in res)
    moved = [(r["unit"], r["requested_xy"], r["placed_xy"]) for r in res
             if r["placed_xy"] and np.hypot(*np.subtract(r["requested_xy"], r["placed_xy"])) > 1e-9]
    print(json.dumps({"units": len(res), "images": n_img, "moved_placements": moved,
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main()
