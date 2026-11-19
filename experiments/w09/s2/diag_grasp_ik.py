"""W09 final C diagnostic (pixi): per provided grasp, collision-aware IK (cuRobo MotionGen world) at the grasp pose and
at cuTAMP's Pick approach pose (EE frame z -0.05 m, motion_solver.approach_offset), at a given base.

Usage: python diag_grasp_ik.py --ref <ref dir> --base A|B --thetas ... --out <json> [--floor-drop 0.008]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose

import cutamp_shelf as cs
import kinova_shim as ks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--base", default="A")
    ap.add_argument("--thetas", type=float, nargs="+", default=[0, 15, 30, 45, 60, 75, 90])
    ap.add_argument("--floor-drop", type=float, default=cs.FLOOR_DROP_P1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ks.register()
    ref = json.loads((a.ref / "ref.json").read_text())
    env, W, half = cs.build_env(ref, ref[a.base], "holding", floor_drop=a.floor_drop)
    ta = TensorDeviceType()
    from cutamp.robots import load_robot_container
    c = load_robot_container(ks.NAME, ta)
    tool_from_ee = c.tool_from_ee.cpu().numpy().astype(np.float64)
    mg = ks.make_motion_gen(env, 4)
    from cutamp.utils.common import pose_list_to_mat4x4
    arm_from_obj = pose_list_to_mat4x4(env.movables[0].pose).numpy().astype(np.float64)
    mg.world_coll_checker.enable_obstacle(enable=False, name="cube0")  # approach/grasp vs the static world only
    rows = []
    for th in a.thetas:
        G = cs.pitched_grasps(half, [th])
        for side, g in zip(("+x", "-x"), G):
            ee = arm_from_obj @ g @ tool_from_ee
            app = ee.copy()
            app = ee @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -0.05], [0, 0, 0, 1.0]])
            out = {"theta": th, "side": side, "ee_z_arm": round(float(ee[2, 3]), 4),
                   "ee_dist_xy": round(float(np.linalg.norm(ee[:2, 3])), 4),
                   "approach_dir_arm": [round(float(v), 3) for v in -ee[:3, 2]]}
            for name, M in (("grasp", ee), ("approach", app)):
                r = mg.ik_solver.solve_single(Pose.from_matrix(torch.tensor(M, dtype=torch.float32, device=ta.device)))
                out[f"{name}_ik"] = bool(r.success.item())
            rows.append(out)
            print(json.dumps(out))
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
