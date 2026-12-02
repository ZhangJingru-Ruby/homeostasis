"""Pinned KinDER robot-only observation and camera contract (E1d-B).

The mixed vector is consumed only by ``extract_simulated_proprioception``.
No object, fixture, grasp, or simulator pose is exposed by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tan
from typing import Any

import numpy as np


ROBOT_FIELDS = ("pos_base_x", "pos_base_y", "pos_base_rot") + tuple(
    f"joint_{i}" for i in range(1, 8)
)
EXPECTED_SCHEMA = {
    "robot": ROBOT_FIELDS + ("finger_state", "grasp_active", "grasp_tf_x", "grasp_tf_y",
               "grasp_tf_z", "grasp_tf_qx", "grasp_tf_qy", "grasp_tf_qz", "grasp_tf_qw"),
    "shelf": ("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"),
    "cube0": ("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz",
              "pose_qw", "grasp_active", "object_type", "half_extent_x",
              "half_extent_y", "half_extent_z"),
}
KIN_DER_COMMIT = "3f57bb6e07f89f8701e6b86410c773860ea9db2d"
CAMERA_SOURCE = (
    "KinDER 3f57bb6 kinematic3d/base_env.py camera config and executed "
    "SciPy zyx quaternion permutation; PyBullet camera -Z forward, +Y up"
)


@dataclass(frozen=True)
class SimulatedProprioception:
    """Exact simulator robot localization; no real odometry/noise model."""

    base_x_m: float
    base_y_m: float
    base_yaw_rad: float
    arm_joints_rad: tuple[float, float, float, float, float, float, float]
    source: str = "simulated_proprioception"
    localization_assumption: str = "idealized_noise_free_robot_localization"


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    width_px: int
    height_px: int
    vertical_fov_deg: float
    intrinsics_fx_fy_cx_cy_px: tuple[float, float, float, float]
    cam_to_world_position_m: tuple[float, float, float]
    cam_to_world_quaternion_xyzw: tuple[float, float, float, float]
    frame_convention: str = "PyBullet_camera_-Z_forward_+Y_up"
    source: str = CAMERA_SOURCE


@dataclass(frozen=True)
class InferenceFrame:
    camera_id: str
    rgb_shape_hwc: tuple[int, int, int]
    rgb_uint8: bytes
    calibration: CameraCalibration


@dataclass(frozen=True)
class GeometryPriors:
    """Declared task dimensions, with no world pose or orientation."""

    cube_half_extents_m: tuple[float, float, float] = (0.05, 0.025, 0.025)
    shelf_width_m: float = 0.60198
    shelf_depth_m: float = 0.254
    shelf_height_m: float = 0.0127
    shelf_spacing_m: float = 0.254
    source: str = "declared_KinDER_3f57bb6_task_geometry_prior"


@dataclass(frozen=True)
class InferencePayload:
    robot_state: SimulatedProprioception
    frames: tuple[InferenceFrame, InferenceFrame]
    geometry_priors: GeometryPriors


def robot_field_indices(space: Any) -> tuple[int, ...]:
    """Verify the public vector schema and return named robot-only indices."""
    # W11 G0.2: Shelf3D-oN (N >= 1) = robot, shelf, cube0..cube{N-1}; every cube must have cube0's exact schema.
    # For N = 1 this is the W09 check unchanged.
    obj_names = [obj.name for obj in space.constant_objects]
    n_cubes = len(obj_names) - 2
    if n_cubes < 1 or obj_names != ["robot", "shelf"] + [f"cube{i}" for i in range(n_cubes)]:
        raise ValueError("unexpected KinDER object ordering/schema")
    names: list[tuple[str, str]] = []
    for obj in space.constant_objects:
        features = tuple(space.type_features[obj.type])
        if features != EXPECTED_SCHEMA["cube0" if obj.name.startswith("cube") else obj.name]:
            raise ValueError(f"unexpected KinDER {obj.name} feature schema")
        names.extend((obj.name, field) for field in features)
    if len(names) != int(np.prod(space.shape)):
        raise ValueError("observation schema and vector size disagree")
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("duplicate observation field")
    return tuple(index[("robot", field)] for field in ROBOT_FIELDS)


def extract_simulated_proprioception(vector: np.ndarray, space: Any) -> SimulatedProprioception:
    """Copy only ten named robot values from KinDER's public mixed vector."""
    indices = robot_field_indices(space)
    values = np.asarray(vector)
    if values.shape != space.shape:
        raise ValueError("observation vector shape mismatch")
    selected = tuple(float(values[i]) for i in indices)
    if not np.isfinite(selected).all():
        raise ValueError("nonfinite robot state")
    return SimulatedProprioception(*selected[:3], selected[3:])


class PinnedRobotKinematics:
    """Independent URDF instance; driven only by whitelisted robot fields."""

    def __init__(self) -> None:
        import pybullet as p
        from pybullet_helpers.geometry import SE2Pose
        from pybullet_helpers.robots import create_pybullet_mobile_robot

        self._client = p.connect(p.DIRECT)
        self._robot = create_pybullet_mobile_robot(
            "tidybot-kinova", self._client, base_z=0.0,
            base_home_pose=SE2Pose.identity(),
            base_pose_lower_bound=SE2Pose(-10.0, -10.0, -pi),
            base_pose_upper_bound=SE2Pose(10.0, 10.0, pi),
        )

    def close(self) -> None:
        import pybullet as p

        if self._client is not None:
            p.disconnect(self._client)
            self._client = None

    def camera_calibration(self, state: SimulatedProprioception) -> tuple[CameraCalibration, CameraCalibration]:
        from pybullet_helpers.geometry import Pose, SE2Pose, multiply_poses
        from kinder.envs.kinematic3d.utils import extend_joints_to_include_fingers
        from scipy.spatial.transform import Rotation

        if state.source != "simulated_proprioception":
            raise ValueError("unapproved robot localization source")
        base = SE2Pose(state.base_x_m, state.base_y_m, state.base_yaw_rad)
        self._robot.set_base(base)
        self._robot.arm.set_joints(extend_joints_to_include_fingers(list(state.arm_joints_rad)))
        parent_poses = (base.to_se3(0.0), self._robot.arm.get_end_effector_pose())
        specs = (
            ("base", (0.2525, 0.0, 0.335), (0.0, -pi / 4, -pi / 2), 52.23384539951277),
            ("wrist", (0.0, 0.04639, -0.108475), (pi, 0.0, 0.0), 41.83792730009236),
        )
        output = []
        for parent, (name, offset, euler, fov) in zip(parent_poses, specs, strict=True):
            # Match the executed KinDER code: SciPy xyzw is permuted to yzwx.
            quat = tuple(Rotation.from_euler("zyx", euler).as_quat()[[1, 2, 3, 0]])
            pose = multiply_poses(parent, Pose(offset, quat))
            focal = 360 / (2 * tan(np.deg2rad(fov) / 2))
            output.append(CameraCalibration(
                camera_id=name, width_px=640, height_px=360, vertical_fov_deg=fov,
                intrinsics_fx_fy_cx_cy_px=(focal, focal, 320.0, 180.0),
                cam_to_world_position_m=tuple(float(x) for x in pose.position),
                cam_to_world_quaternion_xyzw=tuple(float(x) for x in pose.orientation),
            ))
        return tuple(output)


def make_inference_payload(state: SimulatedProprioception, images: dict[str, np.ndarray],
                           kinematics: PinnedRobotKinematics) -> InferencePayload:
    if set(images) != {"base", "wrist"}:
        raise ValueError("only base and wrist RGB may enter inference")
    calibrations = kinematics.camera_calibration(state)
    frames = []
    for calibration in calibrations:
        rgb = np.asarray(images[calibration.camera_id])
        if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("unexpected camera RGB shape/dtype")
        frames.append(InferenceFrame(calibration.camera_id, rgb.shape, rgb.tobytes(), calibration))
    return InferencePayload(state, tuple(frames), GeometryPriors())
