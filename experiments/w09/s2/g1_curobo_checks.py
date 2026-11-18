"""S2-smoke G1(a-c), cuRobo side (TiPToP pixi env, py3.12).

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-18_spec_s2-smoke-with-runtime-shim.md
(a) FK parity: cuRobo `tool_frame` (kinova_gen3.yml, base_link frame) vs pybullet poses from g1_pybullet_fk.py.
(b) IK: 20 target poses = cuRobo FK of 20 seeded, self-collision-free configs; cuRobo default thresholds.
(c) Self-collision at KinDER initial_joints.
Uses an unmodified copy of cuRobo's kinova_gen3.yml (relative asset paths resolve to cuRobo content).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.geom.types import Cuboid, WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import RobotConfig
from curobo.util_file import load_yaml
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

YML = Path(__file__).parent / "assets" / "kinova_gen3.yml"
CONTINUOUS = (0, 2, 4, 6)


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pybullet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ik_seed", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(0)
    ta = TensorDeviceType()
    cfg = load_yaml(str(YML))["robot_cfg"]
    robot_cfg = RobotConfig.from_dict(cfg, ta)
    kin = CudaRobotModel(robot_cfg.kinematics)
    res: dict = {"yml": str(YML), "ee_link": kin.ee_link, "joint_names": kin.joint_names,
                 "curobo_joint_limits": kin.kinematics_config.joint_limits.position.cpu().tolist()}

    # (a) FK parity
    pb = json.loads(args.pybullet.read_text())
    Q = torch.tensor([c["q"] for c in pb["configs"]], **ta.as_torch_dict())
    st = kin.get_state(Q)
    pos, quat = st.ee_position.cpu().numpy(), st.ee_quaternion.cpu().numpy()
    fk = []
    for i, c in enumerate(pb["configs"]):
        T = np.array(c["armbase_from_tool"])
        fk.append({"i": i, "pos_err_mm": float(np.linalg.norm(T[:3, 3] - pos[i]) * 1e3),
                   "rot_err_deg": rot_err_deg(T[:3, :3], quat_wxyz_to_R(quat[i]))})
    res["fk"] = {"n": len(fk), "max_pos_err_mm": max(r["pos_err_mm"] for r in fk),
                 "max_rot_err_deg": max(r["rot_err_deg"] for r in fk), "per_config": fk}

    # (c) self-collision (+ helper for b): far-away dummy obstacle so the world checker has something to load.
    world = WorldConfig(cuboid=[Cuboid(name="dummy", pose=[10.0, 10.0, 10.0, 1, 0, 0, 0], dims=[0.01] * 3)])
    rw = RobotWorld(RobotWorldConfig.load_from_config(cfg, world, tensor_args=ta))

    def d_self(q: torch.Tensor) -> np.ndarray:
        s = rw.get_kinematics(q)
        return rw.get_self_collision_distance(s.link_spheres_tensor.unsqueeze(1)).squeeze(1).cpu().numpy()

    q0 = Q[:1]
    res["self_collision_initial_joints"] = {"q": pb["configs"][0]["q"], "d_self": float(d_self(q0)[0]),
                                            "collision_free": bool(d_self(q0)[0] <= 0.0)}
    res["self_collision_fk_configs"] = [float(x) for x in d_self(Q)]

    # (b) IK on FK targets of 20 seeded self-collision-free configs
    lo, hi = pb["joint_lower"], pb["joint_upper"]
    rng = np.random.default_rng(args.ik_seed)
    targets_q, rejected = [], 0
    while len(targets_q) < 20:
        q = [float(rng.uniform(-math.pi, math.pi)) if j in CONTINUOUS else float(rng.uniform(lo[j], hi[j]))
             for j in range(7)]
        if d_self(torch.tensor([q], **ta.as_torch_dict()))[0] <= 0.0:
            targets_q.append(q)
        else:
            rejected += 1
    Qt = torch.tensor(targets_q, **ta.as_torch_dict())
    stt = kin.get_state(Qt)
    ik = IKSolver(IKSolverConfig.load_from_robot_config(robot_cfg, world, tensor_args=ta, use_cuda_graph=False))
    r = ik.solve_batch(Pose(stt.ee_position, stt.ee_quaternion))
    succ = r.success.view(-1).cpu().numpy()
    res["ik"] = {"n": 20, "n_success": int(succ.sum()), "rejected_self_colliding_samples": rejected,
                 "position_threshold_m": 0.005, "rotation_threshold": 0.05,
                 "position_error_m": r.position_error.view(-1).cpu().tolist(),
                 "rotation_error": r.rotation_error.view(-1).cpu().tolist(), "success": succ.tolist(),
                 "solve_time_s": float(r.solve_time), "target_q": targets_q}
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"fk_max_pos_err_mm": res["fk"]["max_pos_err_mm"], "fk_max_rot_err_deg": res["fk"]["max_rot_err_deg"],
                      "ik_success": f"{res['ik']['n_success']}/20", "self_coll_init": res["self_collision_initial_joints"]}))


if __name__ == "__main__":
    main()
