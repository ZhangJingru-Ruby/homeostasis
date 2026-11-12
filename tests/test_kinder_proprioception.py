"""E1d-B boundary and independent camera-pose checks on pinned KinDER."""

from dataclasses import fields
import math

import numpy as np
from scipy.spatial.transform import Rotation

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from homeostasis.adapters.kinder_proprioception import (
    EXPECTED_SCHEMA, PinnedRobotKinematics, extract_simulated_proprioception,
    make_inference_payload, robot_field_indices,
)


ENV_ID = "kinder/KinematicShelf3D-o1-v0"


def test_every_nonwhitelisted_field_is_inert() -> None:
    adapter = KinderEnvironmentAdapter(ENV_ID)
    kinematics = PinnedRobotKinematics()
    try:
        adapter.reset(0)
        vector, _ = adapter.env.reset(seed=0)
        space = adapter.env.observation_space
        images = {name: frame.image_rgb for name, frame in adapter.acquire_camera_frames().items()}
        approved = set(robot_field_indices(space))
        assert space.shape == (38,) and len(approved) == 10
        original = make_inference_payload(extract_simulated_proprioception(vector, space),
                                          images, kinematics)
        assert [field.name for field in fields(original)] == ["robot_state", "frames", "geometry_priors"]
        assert [field.name for field in fields(original.robot_state)] == [
            "base_x_m", "base_y_m", "base_yaw_rad", "arm_joints_rad",
            "source", "localization_assumption"]
        assert original.robot_state.source == "simulated_proprioception"
        assert original.robot_state.localization_assumption == "idealized_noise_free_robot_localization"
        assert all("pose" not in field.name and "quaternion" not in field.name
                   for field in fields(original.geometry_priors))
        changed = []
        for i in sorted(set(range(len(vector))) - approved):
            alternate = vector.copy()
            lo, hi = float(space.low[i]), float(space.high[i])
            candidate = float(vector[i]) + 0.01
            if candidate > hi:
                candidate = float(vector[i]) - 0.01
            if candidate < lo or candidate == float(vector[i]):
                candidate = hi if float(vector[i]) != hi else lo
            assert lo <= candidate <= hi and candidate != float(vector[i])
            alternate[i] = candidate
            packet = make_inference_payload(
                extract_simulated_proprioception(alternate, space), images, kinematics)
            assert packet == original, f"non-whitelisted slot {i} changed inference payload"
            changed.append(i)
        assert len(changed) == 28
        # Includes robot finger/grasp, fixture pose, cube pose/grasp/category/size.
        assert sum(len(v) for v in EXPECTED_SCHEMA.values()) == 38
        print(f"leakage_mutated_slots={changed}")
    finally:
        kinematics.close()
        adapter.close()


def test_independent_camera_pose_at_reset_and_after_controls() -> None:
    adapter = KinderEnvironmentAdapter(ENV_ID)
    try:
        adapter.reset(0)
        for checkpoint in ("reset", "yaw45", "joint6_0.15"):
            if checkpoint == "yaw45":
                for _ in range(4):
                    action = np.zeros(adapter.env.action_space.shape, dtype=np.float32)
                    action[2] = math.pi / 16
                    before = adapter.robot_state
                    after, terminated, truncated = adapter.step_robot(action)
                    assert not (terminated or truncated)
                    assert abs(after.base_yaw_rad - before.base_yaw_rad - math.pi / 16) < 1e-3
            if checkpoint == "joint6_0.15":
                action = np.zeros(adapter.env.action_space.shape, dtype=np.float32)
                action[-8 + 5] = 0.15
                before = adapter.robot_state
                after, terminated, truncated = adapter.step_robot(action)
                assert not (terminated or truncated)
                assert abs(after.arm_joints_rad[5] - before.arm_joints_rad[5] - 0.15) < 1e-3
            packet = adapter.acquire_inference_payload()
            oracle = adapter.offline_calibration_inputs()
            for frame in packet.frames:
                derived = frame.calibration
                actual = oracle[frame.camera_id]
                pos_err = float(np.linalg.norm(np.array(derived.cam_to_world_position_m) -
                                               np.array(actual["world_position_m"])))
                rot_err = (Rotation.from_quat(derived.cam_to_world_quaternion_xyzw).inv() *
                           Rotation.from_quat(actual["world_quaternion_xyzw"])).magnitude()
                print(f"checkpoint={checkpoint} camera={frame.camera_id} "
                      f"translation_error_m={pos_err:.9g} rotation_error_rad={rot_err:.9g}")
                assert pos_err < 1e-5 and rot_err < 1e-4
    finally:
        adapter.close()
