"""S2-smoke G1(a), KinDER side (homeostasis .venv, py3.11).

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-18_spec_s2-smoke-with-runtime-shim.md
Builds the robot exactly as Kinematic3DEnv does (create_pybullet_mobile_robot('tidybot-kinova')),
sets 21 arm configurations (KinDER initial_joints + 20 seeded samples) and writes the pybullet
`tool_frame` pose expressed in the arm `base_link` frame. URDF link frames are read via
getLinkState(...)[4:6] (worldLinkFrame*), not COM frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
from pybullet_helpers.geometry import Pose, SE2Pose, multiply_poses
from pybullet_helpers.robots import create_pybullet_mobile_robot

INITIAL_JOINTS = [0.0, -0.35, -np.pi, -2.5, 0.0, -0.87, np.pi / 2]  # Kinematic3DEnvConfig.initial_joints
BASE_TO_ARM = Pose((0.1199, 0, 0.3948), (0, 0, 0, 1))  # TidyBotKinova.base_to_arm_transform
CONTINUOUS = (0, 2, 4, 6)  # J1/3/5/7 (0-based)


def link_index(body: int, name: str, cid: int) -> int:
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        if p.getJointInfo(body, j, physicsClientId=cid)[12].decode() == name:
            return j
    raise KeyError(name)


def link_frame(body: int, link: int, cid: int) -> np.ndarray:
    st = p.getLinkState(body, link, computeForwardKinematics=1, physicsClientId=cid)
    T = np.eye(4)
    T[:3, :3] = np.array(p.getMatrixFromQuaternion(st[5])).reshape(3, 3)
    T[:3, 3] = st[4]
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    cid = p.connect(p.DIRECT)
    robot = create_pybullet_mobile_robot("tidybot-kinova", cid, base_z=0.0, base_home_pose=SE2Pose.identity(),
                                         base_pose_lower_bound=SE2Pose(-10, -10, -np.pi),
                                         base_pose_upper_bound=SE2Pose(10, 10, np.pi))
    arm = robot.arm
    body = arm.robot_id
    i_base, i_tool = link_index(body, "base_link", cid), link_index(body, "tool_frame", cid)

    # Pre-check: arm base_link = base pose ∘ base_to_arm (to 1e-6).
    expect = multiply_poses(robot.base.get_pose().to_se3(0.0), BASE_TO_ARM)
    world_from_armbase = link_frame(body, i_base, cid)
    base_err = float(np.linalg.norm(world_from_armbase[:3, 3] - np.array(expect.position)))
    assert base_err < 1e-6, f"arm base_link offset mismatch {base_err}"

    lo, hi = arm.joint_lower_limits[:7], arm.joint_upper_limits[:7]
    rng = np.random.default_rng(args.seed)
    qs = [INITIAL_JOINTS]
    for _ in range(args.n):
        q = []
        for j in range(7):
            a, b = (-np.pi, np.pi) if j in CONTINUOUS else (lo[j], hi[j])
            q.append(float(rng.uniform(a, b)))
        qs.append(q)

    nfing = len(arm.get_joint_positions()) - 7
    rows = []
    for q in qs:
        full = list(arm.get_joint_positions())
        full[:7] = q  # fingers keep their current (open) values
        arm.set_joints(full)
        got = arm.get_joint_positions()[:7]
        assert np.allclose(got, q, atol=1e-9), "set_joints mismatch"
        T = np.linalg.inv(link_frame(body, i_base, cid)) @ link_frame(body, i_tool, cid)
        rows.append({"q": list(map(float, q)), "armbase_from_tool": T.tolist()})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "source": "pybullet_helpers tidybot-kinova (KinDER Kinematic3DEnv robot)",
        "seed": args.seed, "joint_lower": [float(x) for x in lo], "joint_upper": [float(x) for x in hi],
        "base_link_offset_err_m": base_err, "n_finger_joints": nfing, "configs": rows}, indent=1))
    print(f"wrote {len(rows)} configs -> {args.out}; base_link offset err {base_err:.2e} m")


if __name__ == "__main__":
    main()
