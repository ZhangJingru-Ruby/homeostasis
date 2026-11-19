"""S2-smoke G2-lite(b,c) (TiPToP pixi env): Kinova-local, pick-only cuTAMP on the privileged dev-seed-0 scene.

(b) TAMPEnvironment in the arm base_link frame, at KinDER's own pick base pose (from g2a_kinder_pick_state.py).
    Statics: floor (top at world z=0), 4 shelf boards + 2 side supports (Shelf3DEnvConfig dims, privileged pose),
    TidyBot base box. Movable: cube0 (privileged pose + half extents). Goal {Holding(cube0)}.
    Quaternions: KinDER obs xyzw -> cuRobo wxyz. q_init = post-scan arm joints (public proprioception; the
    KinDER pick controller moves only the base during navigation).
(c) run_cutamp with the shim (robot="kinova_gen3", grasp_dof=4, curobo_plan=True, max_loop_dur=120, defaults
    otherwise) for seeds 0, 1, 2. Records satisfying particles, motion-plan success, timings, q_grasp, and the
    full joint trajectories (npz) for later diagnostics. Labelled PRIVILEGED scene.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from curobo.geom.types import Cuboid
from curobo.types.base import TensorDeviceType

import kinova_shim as ks
from cutamp.algorithm import run_cutamp
from cutamp.config import TAMPConfiguration
from cutamp.constraint_checker import ConstraintChecker
from cutamp.cost_reduction import CostReducer
from cutamp.envs import TAMPEnvironment
from cutamp.robots import load_robot_container
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol, setup_logging
from cutamp.tamp_domain import HandEmpty, Holding, On

GOALS = {  # v1.1 = holding; v1.2 = on_floor (single-factor amendment, spec v1.2)
    "holding": lambda: frozenset({Holding.ground("cube0")}),
    "on_floor": lambda: frozenset({On.ground("cube0", "floor"), HandEmpty.ground()}),
}
from cutamp.tamp_world import TAMPWorld
from cutamp.utils.common import get_world_cfg

BASE_TO_ARM = (0.1199, 0.0, 0.3948)
SHELF = dict(width=0.60198, depth=0.254, height=0.0127, spacing=0.254, support_width=0.0127, num_layers=4)  # Shelf3DEnvConfig
TIDYBOT_BOX = dict(dims=[0.548, 0.508, 0.365], z=0.1825)  # tidybot_base.urdf collision box (base frame)


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_wxyz(R: np.ndarray) -> list[float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def T(R=np.eye(3), t=(0, 0, 0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def build_env(f: dict, goal: str = "holding") -> tuple[TAMPEnvironment, np.ndarray]:
    x, y, th = f["robot.pos_base_x"], f["robot.pos_base_y"], f["robot.pos_base_rot"]
    Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    world_from_arm = T(Rz, (x, y, 0.0)) @ T(t=BASE_TO_ARM)
    arm_from_world = np.linalg.inv(world_from_arm)

    def box(name, dims, world_T):
        M = arm_from_world @ world_T
        return Cuboid(name=name, dims=list(map(float, dims)), pose=[*map(float, M[:3, 3]), *R_to_wxyz(M[:3, :3])])

    floor = box("floor", [6.0, 6.0, 0.02], T(t=(x, y, -0.01)))
    base = Cuboid(name="tidybot_base", dims=TIDYBOT_BOX["dims"],
                  pose=[-BASE_TO_ARM[0], 0.0, TIDYBOT_BOX["z"] - BASE_TO_ARM[2], 1.0, 0.0, 0.0, 0.0])
    sq = [f[f"shelf.pose_q{k}"] for k in "xyzw"]
    world_from_shelf = T(quat_xyzw_to_R(sq), (f["shelf.pose_x"], f["shelf.pose_y"], f["shelf.pose_z"]))
    s = SHELF
    statics = [floor, base]
    for i in range(s["num_layers"]):
        statics.append(box(f"shelf_board_{i}", [s["width"], s["depth"], s["height"]],
                           world_from_shelf @ T(t=(0, 0, i * (s["spacing"] + s["height"])))))
    sup_h = (s["num_layers"] - 1) * s["spacing"] + s["num_layers"] * s["height"]
    for side, xo in (("left", -1), ("right", 1)):
        statics.append(box(f"shelf_support_{side}", [s["support_width"], s["depth"], sup_h],
                           world_from_shelf @ T(t=(xo * (s["width"] / 2 + s["support_width"] / 2), 0,
                                                   sup_h / 2 - s["height"] / 2))))
    cq = [f[f"cube0.pose_q{k}"] for k in "xyzw"]
    cube = box("cube0", [2 * f[f"cube0.half_extent_{a}"] for a in "xyz"],
               T(quat_xyzw_to_R(cq), (f["cube0.pose_x"], f["cube0.pose_y"], f["cube0.pose_z"])))
    env = TAMPEnvironment(name="s2_g2lite_seed0_privileged", movables=[cube], statics=statics,
                          type_to_objects={"Movable": [cube], "Surface": [floor]},
                          goal_state=GOALS[goal]())
    return env, world_from_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick_state", type=Path, required=True)
    ap.add_argument("--post_scan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--goal", choices=sorted(GOALS), default="holding")
    args = ap.parse_args()
    setup_logging()
    ks.register()
    ta = TensorDeviceType()
    f = json.loads(args.pick_state.read_text())["pick"]["pre_grasp_fields"]
    q_init = json.loads(args.post_scan.read_text())["arm_joints_rad"]
    env, world_from_arm = build_env(f, args.goal)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scene_arm_frame.json").write_text(json.dumps(
        {"label": "PRIVILEGED (KinDER obs + Shelf3DEnvConfig dims)", "world_from_arm": world_from_arm.tolist(),
         "q_init": q_init, "goal": args.goal, "goal_atoms": sorted(map(str, env.goal_state)), "objects": [{"name": o.name, "dims": o.dims, "pose_wxyz": o.pose}
                                       for o in env.movables + env.statics]}, indent=1))
    container = load_robot_container(ks.NAME, ta)
    probe = TAMPWorld(env, ta, robot=container, q_init=ta.to_device(q_init),
                      ik_solver=ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta))
    n_att = max(len(sp) for sp in probe._obj_to_spheres.values())
    del probe
    rows = []
    for seed in args.seeds:
        # Fresh env per seed: upstream run_cutamp (algorithm.py:633, injected motion_gen path) extends
        # env.movables in place via get_world_cfg, so an env object must not be reused across runs.
        env, _ = build_env(f, args.goal)
        torch.manual_seed(seed), np.random.seed(seed), random.seed(seed)
        config = TAMPConfiguration(robot=ks.NAME, grasp_dof=4, curobo_plan=True, max_loop_dur=120.0,
                                   enable_visualizer=False, rr_spawn=False, experiment_root=str(args.out))
        ik = ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta)
        mg = ks.make_motion_gen(env, n_att, collision_activation_distance=config.world_activation_distance)
        t0 = time.time()
        row = {"seed": seed}
        try:
            plan, n_sat, reason = run_cutamp(env, config, CostReducer(default_constraint_to_mult.copy()),
                                             ConstraintChecker(default_constraint_to_tol.copy()), q_init=q_init,
                                             experiment_id=f"seed{seed}", ik_solver=ik, motion_gen=mg,
                                             experiment_dir=args.out / f"seed{seed}")
            row.update(num_satisfying=int(n_sat), failure_reason=reason, motion_plan_found=plan is not None)
            if plan is not None:
                trajs, events, q_grasp = {}, [], None
                for k, e in enumerate(plan):
                    if e["type"] == "trajectory":
                        trajs[f"{k:02d}_{e['label']}"] = e["plan"].position.cpu().numpy()
                        events.append({"k": k, "type": "trajectory", "label": e["label"], "dt": float(e["dt"]),
                                       "n": int(e["plan"].position.shape[0])})
                    else:
                        events.append({"k": k, **{kk: e[kk] for kk in ("type", "action", "label")}})
                        if e.get("action") == "close" and q_grasp is None:
                            last = [v for kk, v in trajs.items()][-1]
                            q_grasp = last[-1].tolist()
                np.savez(args.out / f"seed{seed}" / "trajectories.npz", **trajs)
                row.update(events=events, q_grasp=q_grasp)
        except Exception as e:  # noqa: BLE001 - record, do not retry
            row.update(exception=f"{type(e).__name__}: {e}"[:600], motion_plan_found=False)
        row["wall_s"] = round(time.time() - t0, 2)
        metrics = args.out / f"seed{seed}" / "overall_metrics.json"
        if metrics.exists():
            row["overall_metrics"] = json.loads(metrics.read_text())
        rows.append(row)
        del mg, ik
        torch.cuda.empty_cache()
    (args.out / "g2bc.json").write_text(json.dumps(rows, indent=1, default=str))
    print(json.dumps([{k: r.get(k) for k in ("seed", "num_satisfying", "motion_plan_found", "failure_reason",
                                             "wall_s", "exception", "q_grasp")} for r in rows], indent=1))


if __name__ == "__main__":
    main()
