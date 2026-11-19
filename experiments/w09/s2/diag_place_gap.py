"""W09 final C1 diagnostic (pixi): decompose cuTAMP's placement height for a frozen P2 plan.

Reports (a) cuTAMP's collision-sphere model of the cube in its own frame: lowest sphere bottom vs the true box bottom
(the sphere "excess" below the box), and (b) the planned TRUE-box gap at the release waypoint (FK of the last
waypoint before "open" x held grasp), to compare with the gap KinDER measured when executing that waypoint.
Usage: python diag_place_gap.py --ref <ref dir> --bstate <b_state.json> --plan <p2 seed dir> --frame S --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from curobo.types.base import TensorDeviceType

import cutamp_shelf as cs
import kinova_shim as ks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--bstate", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--frame", default="S")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bottom-comp-mm", type=float, default=0.0)
    ap.add_argument("--comp-mode", choices=["sym", "bottom"], default="sym")
    a = ap.parse_args()
    ks.register()
    ref = json.loads((a.ref / "ref.json").read_text())
    b = json.loads(a.bstate.read_text())
    arm_from_ee, tool_from_ee = cs.fk_arm_from_ee(b["q"])
    g = b["grasp_tf_robot_field"]
    ee_from_obj = cs.T(cs.quat_xyzw_to_R(g[3:]), g[:3]) @ (cs.K_FROM_S if a.frame == "S" else np.eye(4)) \
        @ cs.model_offset(a.bottom_comp_mm / 1000, a.comp_mode)
    W = cs.world_from_arm(b["base"])
    env, _, half = cs.build_env(ref, b["base"], "board2", cube_world=W @ arm_from_ee @ ee_from_obj, frame=a.frame,
                               bottom_comp=a.bottom_comp_mm / 1000, comp_mode=a.comp_mode)
    from cutamp.robots import load_robot_container
    from cutamp.tamp_world import TAMPWorld
    from cutamp.utils.common import get_world_cfg
    ta = TensorDeviceType()
    c = load_robot_container(ks.NAME, ta)
    world = TAMPWorld(env, ta, robot=c, q_init=ta.to_device(b["q"]),
                      ik_solver=ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta))
    sph = world.get_collision_spheres(env.movables[0]).cpu().numpy()
    dims = env.movables[0].dims
    bottom_box = -(dims[2] / 2 + a.bottom_comp_mm / 1000)  # TRUE box bottom (model may be shrunk)
    sph_bottom = float((sph[:, 2] - sph[:, 3]).min())
    events = json.loads((a.plan / "events.json").read_text())
    trajs = np.load(a.plan / "trajectories.npz")
    i_open = next(i for i, e in enumerate(events) if e.get("action") == "open")
    last = max((e for e in events[:i_open] if e["type"] == "trajectory"), key=lambda e: e["k"])
    q_rel = trajs[f"{last['k']:02d}_{last['label']}"][-1]
    arm_from_ee_rel, _ = cs.fk_arm_from_ee(q_rel.tolist())
    obj_w = W @ arm_from_ee_rel @ ee_from_obj
    board = next(s for s in env.statics if s.name == cs.TARGET)
    board_top_w = (W @ cs.T(t=board.pose[:3]))[2, 3] + board.dims[2] / 2
    obj_bottom_w = obj_w[2, 3] + bottom_box * obj_w[2, 2]  # standing upright: obj z ~ world z
    out = {"frame": a.frame, "dims": dims, "n_spheres": int(len(sph)), "sphere_bottom_obj_m": sph_bottom,
           "box_bottom_obj_m": bottom_box, "sphere_excess_below_box_mm": round((bottom_box - sph_bottom) * 1000, 3),
           "obj_z_axis_world": obj_w[:3, 2].round(5).tolist(),
           "planned_true_gap_mm": round((obj_bottom_w - board_top_w) * 1000, 3),
           "planned_sphere_gap_mm": round((obj_bottom_w - board_top_w - (bottom_box - sph_bottom)) * 1000, 3)}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
