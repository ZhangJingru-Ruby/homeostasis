"""W09 P2c estimator driver (venv). Reads ONLY views/, detections.json, sam_masks.npz.

Writes <unit>/scene.json (filter on) and <unit>/scene_nofilter.json (ablation) plus a
fused point cloud for visualization. Usage:
  .venv/bin/python experiments/w09/p2c_run.py --root <P2c> [--units N_seed0 ...] [--data-dir <dir>]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from homeostasis.perception.scene import (SceneParams, ShelfModel, backproject, estimate_scene,  # noqa: E402
                                          valid_depth, voxel_down)

H, W = 360, 640


def shelf_model_from_config() -> ShelfModel:
    """D3(a) known furniture model: dimensions from Shelf3DEnvConfig (task prior, no pose)."""
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    c = Shelf3DEnvConfig()
    return ShelfModel(c.shelf_width, c.shelf_depth, c.shelf_height, c.shelf_spacing, c.shelf_support_width,
                      c.shelf_num_layers)


def load_unit(udir: Path):
    views = []
    for f in sorted((udir / "views").glob("*.npz")):
        z = np.load(f)
        views.append({"id": f.stem, "depth": z["depth"], "K": z["K"], "T": z["T"], "self_mask": z["self_mask"]})
    dets = json.loads((udir / "detections.json").read_text())
    z = np.load(udir / "sam_masks.npz")
    masks = {k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in z.files}
    return views, dets, masks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="override data dir (leakage test)")
    ap.add_argument("--units", nargs="*", default=None)
    args = ap.parse_args()
    data = args.data_dir or args.root / "data"
    units = args.units or sorted(d.name for d in data.iterdir() if d.is_dir())
    model, params = shelf_model_from_config(), SceneParams()
    for u in units:
        t0 = time.time()
        views, dets, masks = load_unit(data / u)
        import dataclasses
        no_clean = dataclasses.replace(params, use_self_mask=False, use_floor_band=False)
        for prm, flt, name in ((params, True, "scene.json"), (params, False, "scene_nofilter.json"),
                               (no_clean, True, "scene_noclean.json"), (no_clean, False, "scene_noclean_nofilter.json")):
            out = estimate_scene(views, dets, masks, prm, model, use_filter=flt)
            (data / u / name).write_text(json.dumps(out, indent=1, default=float))
            if name == "scene.json":
                sc = out
        fused = np.concatenate([backproject(v["depth"], v["K"], v["T"], valid_depth(v["depth"], v["self_mask"]))
                                for v in views])
        np.savez_compressed(data / u / "fused_1cm.npz", points=voxel_down(fused, 0.01).astype(np.float32))
        c, s = sc.get("cube"), sc.get("shelf")
        print(u, "goal", sc["goal"] and sc["goal"]["args"], "| cube", c and [round(x, 3) for x in c["pose"]["position"]],
              c and [round(x, 3) for x in c["half_extents"]], "| shelf", s and [round(x, 3) for x in s["pose"]["position"]],
              s and round(s["yaw"], 3), s and round(s["icp_mean_residual_m"], 4),
              "| alive", sum(not h["rejected"] for h in sc["hypotheses"]), "/", len(sc["hypotheses"]),
              f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
