"""S2-smoke runtime shim: Kinova Gen3 + Robotiq 2F-85 embodiment for cuTAMP v0.0.6 (TiPToP pixi env).

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-18_spec_s2-smoke-with-runtime-shim.md (task 2)
No upstream file is edited. Exactly three runtime patches:
  1. cutamp.robots.robot_to_fns["kinova_gen3"]   (container loader; visualizer stays disabled)
  2. cutamp.algorithm.validate_tamp_config        (wrapper that also accepts "kinova_gen3")
  3. IKSolver / MotionGen built here and injected via run_cutamp(ik_solver=..., motion_gen=...)
Other `config.robot == ...` branches in cuTAMP core (algorithm.py:128, optimize_plan.py:271,
motion_solver.py:238/373) only choose visualizer gripper joints and fall back via `else` [verified by reading].
"""
from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path

import torch
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.geom.types import WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import RobotConfig
from curobo.util_file import load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

import cutamp.algorithm as cu_alg
import cutamp.robots as cu_robots
from cutamp.envs import TAMPEnvironment
from cutamp.robots import RobotContainer
from cutamp.utils.common import get_world_cfg

NAME = "kinova_gen3"
YML = Path(__file__).parent / "assets" / "kinova_gen3.yml"  # unmodified copy of cuRobo b5fad1d kinova_gen3.yml
KINDER_INITIAL_JOINTS = (0.0, -0.35, -math.pi, -2.5, 0.0, -0.87, math.pi / 2)  # Kinematic3DEnvConfig.initial_joints
GRIPPER_LINKS = ("robotiq_arg2f_base_link", "left_outer_finger", "left_inner_finger_pad",
                 "right_outer_finger", "right_inner_finger_pad")
PAD_LINKS = ("left_inner_finger_pad", "right_inner_finger_pad")
# Same rotation as cuTAMP's UR5/FR3 Robotiq containers: ee z (approach) -> tool -z, ee x (finger axis) -> tool -y.
TOOL_FROM_EE_RPY_XYZ = (math.pi, 0.0, math.pi / 2)


def kinova_curobo_cfg(n_attached_spheres: int = 4) -> dict:
    """cuRobo robot cfg (with top-level 'robot_cfg') + attached_object link/spheres, as in cuRobo franka.yml."""
    cfg = copy.deepcopy(load_yaml(str(YML)))
    k = cfg["robot_cfg"]["kinematics"]
    k["extra_links"] = {"attached_object": {"parent_link_name": "tool_frame", "link_name": "attached_object",
                                            "fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_type": "FIXED",
                                            "joint_name": "attach_joint"}}
    k["extra_collision_spheres"] = {"attached_object": int(n_attached_spheres)}
    k["collision_link_names"] = list(k["collision_link_names"]) + ["attached_object"]
    k["self_collision_buffer"] = {**k["self_collision_buffer"], "attached_object": 0.0}
    ignore = {kk: list(v) for kk, v in k["self_collision_ignore"].items()}
    for link in GRIPPER_LINKS + ("bracelet_link", "spherical_wrist_2_link"):
        ignore[link] = ignore.get(link, []) + ["attached_object"]
    k["self_collision_ignore"] = ignore
    return cfg


def _rotmat_xyz(rpy) -> torch.Tensor:
    """Intrinsic XYZ (same as roma.euler_to_rotmat('XYZ', ...)) = Rx @ Ry @ Rz."""
    r, p, y = rpy
    Rx = torch.tensor([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = torch.tensor([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = torch.tensor([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def gripper_geometry(kin: CudaRobotModel, ta: TensorDeviceType) -> dict:
    """tool_from_ee and gripper spheres (tool frame) derived from cuRobo FK + cuRobo's own Kinova sphere model.

    tool frame = cuTAMP grasp frame: origin at the finger-pad midpoint, z up (away from fingertips), fingers along y.
    Fingers are fixed (open) in cuRobo's kinova_gen3 URDF, so the result does not depend on q.
    """
    q = torch.tensor([KINDER_INITIAL_JOINTS], **ta.as_torch_dict())
    st = kin.get_state(q)
    ee_from_base = torch.linalg.inv(Pose(st.ee_position, st.ee_quaternion).get_matrix()[0])
    sph = st.link_spheres_tensor[0]

    def in_ee(link: str) -> torch.Tensor:
        s = sph[kin.kinematics_config.get_sphere_index_from_link_name(link)].clone()
        s[:, :3] = s[:, :3] @ ee_from_base[:3, :3].T + ee_from_base[:3, 3]
        return s

    pads = torch.cat([in_ee(n) for n in PAD_LINKS])[:, :3]  # pad spheres are centred at the pad link origins
    c = pads.mean(0)
    R = _rotmat_xyz(TOOL_FROM_EE_RPY_XYZ).to(**ta.as_torch_dict())
    tool_from_ee = torch.eye(4, **ta.as_torch_dict())
    tool_from_ee[:3, :3] = R
    tool_from_ee[:3, 3] = -(R @ c)  # tool origin (p_tool = 0) sits at the pad midpoint c (ee frame)
    g = torch.cat([in_ee(n) for n in GRIPPER_LINKS])
    g[:, :3] = g[:, :3] @ R.T + tool_from_ee[:3, 3]
    return {"tool_from_ee": tool_from_ee, "gripper_spheres": g, "pad_midpoint_ee": c,
            "pad_axis_ee": (pads[0] - pads[1])}


def load_kinova_container(ta: TensorDeviceType) -> RobotContainer:
    kin = CudaRobotModel(RobotConfig.from_dict(kinova_curobo_cfg()["robot_cfg"], ta).kinematics)
    jl = kin.kinematics_config.joint_limits.position
    assert jl.shape == (2, 7), f"Invalid joint limits shape: {jl.shape}"
    geo = gripper_geometry(kin, ta)
    return RobotContainer(NAME, kin, jl, geo["gripper_spheres"], geo["tool_from_ee"])


def _no_rerun(load_mesh: bool = True):
    raise NotImplementedError("S2 shim: Rerun robot not provided; run with enable_visualizer=False")


def register() -> None:
    """Patches 1 and 2 (idempotent)."""
    cu_robots.robot_to_fns[NAME] = {"rerun": _no_rerun, "q_home": KINDER_INITIAL_JOINTS,
                                    "container": load_kinova_container}
    if not getattr(cu_alg.validate_tamp_config, "_s2_shim", False):
        original = cu_alg.validate_tamp_config

        def validate(config):
            original(dataclasses.replace(config, robot="panda") if config.robot == NAME else config)

        validate._s2_shim = True
        cu_alg.validate_tamp_config = validate


def make_ik_solver(world_cfg: WorldConfig, ta: TensorDeviceType, num_seeds: int = 12) -> IKSolver:
    """Patch 3a: same settings as cuTAMP's get_ur5_ik_solver / get_franka_ik_solver."""
    cfg = IKSolverConfig.load_from_robot_config(kinova_curobo_cfg()["robot_cfg"], world_cfg, tensor_args=ta,
                                                num_seeds=num_seeds, self_collision_opt=False,
                                                self_collision_check=True, use_particle_opt=False)
    return IKSolver(cfg)


def make_motion_gen(env: TAMPEnvironment, n_attached_spheres: int, collision_activation_distance: float = 0.0,
                    use_cuda_graph: bool = True) -> MotionGen:
    """Patch 3b: mirrors TAMPWorld.get_motion_gen (movables included; attached_object sized to the max movable).

    cuTAMP's get_world_cfg(env, include_movables=True) does `obstacles = env.movables; obstacles += env.statics`,
    i.e. it extends env.movables IN PLACE [verified, cutamp/utils/common.py:163-164]. Calling it before run_cutamp
    turned every static into a "movable" (crash in the initial collision check, 2026-11-18 run 1). We therefore
    pass a copy with fresh lists; the caller's env is not touched.
    """
    env_copy = TAMPEnvironment(name=env.name, movables=list(env.movables), statics=list(env.statics),
                               type_to_objects={k: list(v) for k, v in env.type_to_objects.items()},
                               goal_state=env.goal_state)
    cfg = MotionGenConfig.load_from_robot_config(
        robot_cfg=kinova_curobo_cfg(n_attached_spheres), world_model=get_world_cfg(env_copy, include_movables=True),
        use_cuda_graph=use_cuda_graph, collision_activation_distance=collision_activation_distance)
    return MotionGen(cfg)
