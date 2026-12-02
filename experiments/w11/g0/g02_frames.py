"""G0.2 multi-object scene: frozen W09 D6r2 active scan (base + wrist RGB-D) in Shelf3D-o2 / -o3, seeds 0-2.

Frames are robot RGB-D observations; per-cube visible-pixel counts come from the EVALUATOR-ONLY pybullet segmentation
(privileged; used here only to confirm visibility, never as estimator input). No detection, $0.
  python experiments/w11/g0/g02_frames.py --out <G0>/frames
Writes <out>/o<N>_seed<S>/views/<vid>.npz (rgb, depth, K, T) + visibility.json; contact sheet built by g0_viz.py.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]


def job(item: dict) -> dict:
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    n, seed, out = item["n"], item["seed"], Path(item["out"])
    (out / "views").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ad, kin = KinderEnvironmentAdapter(f"kinder/KinematicShelf3D-o{n}-v0"), PinnedRobotKinematics()
    ad.reset(seed)
    inner = ad.env.unwrapped._object_centric_env
    cubes = {k: v for k, v in inner._cubes.items()}
    vis = []

    def on_view(v):
        for cam, f in v.frames.items():
            if not (v.phase == "S1_base_sweep" or cam == "wrist"):  # == W09 live_scan export rule
                continue
            vid = f"{v.index:02d}_{v.phase}_{cam}"
            np.savez_compressed(out / "views" / f"{vid}.npz", rgb=f.rgb, depth=f.depth_m.astype(np.float16),
                                K=f.intrinsics, T=f.cam_to_world, camera=f.camera_id)
            seg = evaluator_segmentation(ad, cam)
            ids = np.asarray(seg) & ((1 << 24) - 1)
            vis.append({"view": vid, "camera": cam, "phase": v.phase, "env_step": v.env_step,
                        "pixels": {c: int((ids == b).sum()) for c, b in cubes.items()}})

    bundle = run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    per_cube = {c: {"n_views_visible": sum(1 for r in vis if r["pixels"][c] > 0),
                    "max_pixels": max(r["pixels"][c] for r in vis),
                    "best_view": max(vis, key=lambda r: r["pixels"][c])["view"]} for c in cubes}
    res = {"num_cubes": n, "seed": seed, "protocol": "W09-P2-D6r2", "n_views_saved": len(vis),
           "env_steps": bundle.controls.get("env_steps"), "per_cube": per_cube,
           "all_cubes_visible": all(v["n_views_visible"] >= 1 for v in per_cube.values()),
           "provenance": "robot RGB-D frames; visibility counts = evaluator-only segmentation",
           "wall_clock_s": round(time.time() - t0, 2), "views": vis}
    (out / "visibility.json").write_text(json.dumps(res, indent=1))
    ad.close()
    kin.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = [{"n": n, "seed": s, "out": str(a.out / f"o{n}_seed{s}")} for n in (2, 3) for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(len(items), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            print(r["num_cubes"], r["seed"], r["n_views_saved"], r["all_cubes_visible"], r["wall_clock_s"],
                  {c: (v["n_views_visible"], v["max_pixels"]) for c, v in r["per_cube"].items()}, flush=True)


if __name__ == "__main__":
    main()
