"""W09 P1 Rerun recording of the active scan + fused map (spec 2026-11-17 p1-scan-fusion, task 7).

Runs in the TiPToP pixi env (rerun-sdk 0.27.3; the homeostasis venv cannot host
rerun 0.27.3 because it needs numpy>=2, conflicting with pybullet-helpers<2):
  references/tiptop/.pixi/envs/default/bin/python experiments/w09/p1_rerun_viz.py \
      --data <W09>/experiments/P1/data
Reads only files written by p1_scan_fusion.py. Writes data/seed*/scan_seed*.rrd.
Entity tree: world/robot/base (trajectory), world/cams/{base,wrist} (pose, pinhole,
RGB, depth), world/map/fused (static), evaluator/gt (static; oracle boxes, toggle off
to see estimator-only content). Timeline: scan_view.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import rerun as rr
from scipy.spatial.transform import Rotation


def log_seed(seed_dir: Path) -> Path:
    seed = seed_dir.name
    out = seed_dir / f"scan_{seed}.rrd"
    rr.init(f"homeostasis_W09_P1_{seed}")
    rr.save(str(out))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    fused = np.load(seed_dir / "fused_map.npz")
    rr.log("world/map/fused", rr.Points3D(fused["points"], colors=fused["colors"], radii=0.004),
           static=True)
    gt = json.loads((seed_dir / "evaluator" / "gt_boxes.json").read_text())
    boxes = [("cube0", b, (255, 0, 255)) for b in gt["cube0"]] + \
            [(f"shelf_link{b['link']}", b, (0, 200, 255)) for b in gt["shelf"]]
    rr.log("evaluator/gt", rr.Boxes3D(
        centers=[b["center"] for _, b, _ in boxes], half_sizes=[b["half_extents"] for _, b, _ in boxes],
        quaternions=[rr.Quaternion(xyzw=b["quat_xyzw"]) for _, b, _ in boxes],
        colors=[c for _, _, c in boxes], labels=[n for n, _, _ in boxes]), static=True)

    trail = []
    for h5 in sorted((seed_dir / "views").glob("*.h5")):
        with h5py.File(h5, "r") as f:
            a = dict(f.attrs)
            cam = a["camera_id"]
            rr.set_time("scan_view", sequence=int(a["view_index"]))
            if cam == "base":
                trail.append([a["base_x"], a["base_y"], 0.02])
                yaw = float(a["base_yaw"])
                rr.log("world/robot/base", rr.Transform3D(
                    translation=[a["base_x"], a["base_y"], 0.0],
                    quaternion=rr.Quaternion(xyzw=Rotation.from_euler("z", yaw).as_quat())))
                rr.log("world/robot/base/marker", rr.Arrows3D(vectors=[[0.4, 0, 0]], colors=[(255, 60, 60)]))
                rr.log("world/robot/phase", rr.TextLog(f"{a['phase']} checkpoint {a['checkpoint']}"))
            w, x, y, z = f["quat_w_ros"][:]
            rr.log(f"world/cams/{cam}", rr.Transform3D(
                translation=f["pos_w"][:], quaternion=rr.Quaternion(xyzw=[x, y, z, w])))
            K = f["intrinsic_matrix"][:]
            h, wd = f["depth"].shape
            rr.log(f"world/cams/{cam}", rr.Pinhole(image_from_camera=K, resolution=[wd, h],
                                                   camera_xyz=rr.ViewCoordinates.RDF,
                                                   image_plane_distance=0.3))
            rr.log(f"world/cams/{cam}/rgb", rr.Image(f["rgb"][:]))
            rr.log(f"world/cams/{cam}/depth", rr.DepthImage(f["depth"][:], meter=1.0))
    rr.log("world/robot/trail", rr.LineStrips3D([trail], colors=[(255, 60, 60)]), static=True)
    rr.disconnect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    for seed_dir in sorted(args.data.glob("seed*")):
        out = log_seed(seed_dir)
        print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
