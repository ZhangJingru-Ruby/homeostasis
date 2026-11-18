"""S2-smoke G1(d) (TiPToP pixi env): the shim container loads through cuTAMP's registry, the validate wrapper
accepts "kinova_gen3", and TAMPWorld builds with the injected IK solver on a synthetic floor+cube scene
(arm base_link frame; KinDER geometry: floor 0.3948 m below the arm base, TidyBot base box as obstacle).
Also records the derived tool_from_ee / gripper spheres and, for an axis-convention sanity check,
the extent of cuTAMP's own Robotiq 2F-85 sphere set (used by its UR5/FR3 containers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from curobo.geom.types import Cuboid
from curobo.types.base import TensorDeviceType

import kinova_shim as ks
from cutamp.config import TAMPConfiguration
from cutamp.envs import TAMPEnvironment
from cutamp.robots import load_robot_container
from cutamp.robots.utils import get_robotiq_2f_85_gripper_spheres
from cutamp.tamp_domain import Holding
from cutamp.tamp_world import TAMPWorld, check_tamp_world_not_in_collision

ARM_Z = 0.3948  # TidyBotKinova.base_to_arm_transform z; robot_base_z = 0
WQ = [1.0, 0.0, 0.0, 0.0]  # cuRobo pose quaternion order is wxyz


def synthetic_env() -> TAMPEnvironment:
    floor = Cuboid(name="floor", dims=[4.0, 4.0, 0.02], pose=[0, 0, -ARM_Z - 0.01, *WQ])
    base = Cuboid(name="tidybot_base", dims=[0.548, 0.508, 0.365], pose=[-0.1199, 0, 0.1825 - ARM_Z, *WQ])
    cube = Cuboid(name="cube0", dims=[0.1, 0.05, 0.05], pose=[0.6, 0.0, -ARM_Z + 0.025, *WQ])
    return TAMPEnvironment(name="s2_g1d_synthetic", movables=[cube], statics=[floor, base],
                           type_to_objects={"Movable": [cube], "Surface": [floor]},
                           goal_state=frozenset({Holding.ground("cube0")}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ta = TensorDeviceType()
    ks.register()
    res: dict = {}
    import cutamp.algorithm as cu_alg
    cu_alg.validate_tamp_config(TAMPConfiguration(robot=ks.NAME, enable_visualizer=False))
    res["validate_wrapper_accepts_kinova"] = True

    container = load_robot_container(ks.NAME, ta)
    geo = ks.gripper_geometry(container.kin_model, ta)
    g = container.gripper_spheres
    res["tool_from_ee"] = container.tool_from_ee.cpu().tolist()
    res["pad_midpoint_ee_m"] = geo["pad_midpoint_ee"].cpu().tolist()
    res["pad_axis_ee_m"] = geo["pad_axis_ee"].cpu().tolist()
    res["gripper_spheres_tool"] = g.cpu().tolist()
    res["gripper_spheres_extent_tool_m"] = {"min": (g[:, :3] - g[:, 3:]).min(0).values.cpu().tolist(),
                                            "max": (g[:, :3] + g[:, 3:]).max(0).values.cpu().tolist()}
    r = get_robotiq_2f_85_gripper_spheres(ta)
    res["cutamp_robotiq_spheres_extent_tool_m"] = {"n": int(r.shape[0]),
                                                   "min": (r[:, :3] - r[:, 3:]).min(0).values.cpu().tolist(),
                                                   "max": (r[:, :3] + r[:, 3:]).max(0).values.cpu().tolist()}
    res["joint_limits"] = container.joint_limits.cpu().tolist()

    env = synthetic_env()
    from cutamp.utils.common import get_world_cfg
    ik = ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta)
    world = TAMPWorld(env, ta, robot=container, q_init=ta.to_device(list(ks.KINDER_INITIAL_JOINTS)), ik_solver=ik)
    check_tamp_world_not_in_collision(world)
    world.warmup_ik_solver(64)
    res["tamp_world"] = {"robot_name": world.robot_name, "n_movables": len(world.movables),
                         "n_statics": len(world.statics),
                         "max_movable_spheres": max(len(s) for s in world._obj_to_spheres.values())}
    (args.out / "kinova_gen3_cutamp_cfg.yml").write_text(yaml.safe_dump(ks.kinova_curobo_cfg(), sort_keys=False))
    (args.out / "g1d.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tool_from_ee", "pad_midpoint_ee_m", "pad_axis_ee_m",
                                          "gripper_spheres_extent_tool_m", "cutamp_robotiq_spheres_extent_tool_m",
                                          "tamp_world")}, indent=1))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
