"""W09 P0-b: RGB-D sensing for pinned KinDER Shelf3D (spec 2026-11-17 p0-unblock).

Two layers, kept separate on purpose:

* Simulator-side sensor (`render_camera_rgbd`): re-issues the exact
  ``p.getCameraImage`` call of ``pybullet_helpers.camera.capture_image`` at the
  camera pose KinDER itself uses, but keeps the depth buffer. This is the
  "physics" of an idealized RGB-D sensor (decision D1, 2026-11-17).
* Estimator-facing frame (`RGBDFrame`): RGB, linear metric depth, intrinsics and
  a camera pose computed ONLY from whitelisted simulated proprioception via
  ``PinnedRobotKinematics``. No segmentation, object or fixture pose.

Segmentation is available only through ``evaluator_segmentation`` (oracle).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NEAR_M = 0.1  # pybullet_helpers.camera.capture_image defaults at the pinned commit
FAR_M = 100.0
DEPTH_SOURCE = "pybullet_zbuffer_linearized_idealized_noise_free (D1)"
POSE_SOURCE = "simulated_proprioception_whitelist_fk (E1d-B)"
FRAME_CONVENTION = "PyBullet_camera_-Z_forward_+Y_up_+X_right"


@dataclass(frozen=True)
class RGBDFrame:
    """Estimator-facing RGB-D observation from one camera."""

    camera_id: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32, eye-space z distance along optical axis
    intrinsics: np.ndarray  # (3, 3) float64, pixel-center convention u+0.5
    cam_to_world: np.ndarray  # (4, 4) float64, FRAME_CONVENTION
    depth_source: str = DEPTH_SOURCE
    pose_source: str = POSE_SOURCE
    frame_convention: str = FRAME_CONVENTION


def linearize_depth(zbuffer: np.ndarray, near: float = NEAR_M, far: float = FAR_M) -> np.ndarray:
    """OpenGL nonlinear depth buffer in [0, 1] -> eye-space z distance (m)."""
    z = np.asarray(zbuffer, dtype=np.float64)
    return (far * near / (far - (far - near) * z)).astype(np.float32)


def _view_projection(position, quat_xyzw, width: int, height: int, fov: float, client: int):
    """Identical math to capture_image(specify_position=True)."""
    import pybullet as p
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(quat_xyzw).as_matrix()
    camera_pos = np.array(position)
    view = p.computeViewMatrix(
        cameraEyePosition=camera_pos.tolist(),
        cameraTargetPosition=(camera_pos - rot[:, 2]).tolist(),
        cameraUpVector=rot[:, 1].tolist(),
        physicsClientId=client,
    )
    proj = p.computeProjectionMatrixFOV(
        fov=fov, aspect=float(width / height), nearVal=NEAR_M, farVal=FAR_M,
        physicsClientId=client,
    )
    return view, proj


def render_camera_rgbd(client: int, position, quat_xyzw, width: int, height: int,
                       fov: float, segmentation: bool = False):
    """Simulator-side render. Returns (rgb uint8, depth_m float32, seg or None)."""
    import pybullet as p

    view, proj = _view_projection(position, quat_xyzw, width, height, fov, client)
    kwargs = dict(width=width, height=height, viewMatrix=view, projectionMatrix=proj,
                  renderer=p.ER_BULLET_HARDWARE_OPENGL, physicsClientId=client)
    if segmentation:
        kwargs["flags"] = p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX
    _, _, px, zbuf, seg = p.getCameraImage(**kwargs)
    rgb = np.asarray(px, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
    depth = linearize_depth(np.asarray(zbuf).reshape(height, width))
    seg_arr = np.asarray(seg).reshape(height, width) if segmentation else None
    return rgb, depth, seg_arr


def simulator_camera_specs(inner_env: Any) -> dict[str, dict]:
    """True mounted-camera poses exactly as KinDER base_env.py render_*_camera.

    Simulator-internal: used only to place the virtual sensor, never returned to
    an estimator.
    """
    from pybullet_helpers.geometry import Pose, multiply_poses
    from scipy.spatial.transform import Rotation

    cfg = inner_env.config
    parents = {
        "base": inner_env.robot.get_base().to_se3(0.0),
        "wrist": inner_env.robot.arm.get_end_effector_pose(),
    }
    mounts = {
        "base": (cfg.base_camera_offset, cfg.base_camera_euler, cfg.base_camera_fov,
                 cfg.base_camera_image_width, cfg.base_camera_image_height),
        "wrist": (cfg.ee_camera_offset, cfg.ee_camera_euler, cfg.ee_camera_fov,
                  cfg.ee_camera_image_width, cfg.ee_camera_image_height),
    }
    out = {}
    for name, (offset, euler, fov, width, height) in mounts.items():
        # Executed KinDER permutation (xyzw -> yzwx), see E1c/E1d-B.
        quat = tuple(Rotation.from_euler("zyx", euler).as_quat()[[1, 2, 3, 0]])
        pose = multiply_poses(parents[name], Pose(offset, quat))
        out[name] = {"position": tuple(pose.position), "quat_xyzw": tuple(pose.orientation),
                     "fov": float(fov), "width": int(width), "height": int(height)}
    return out


def calibration_to_matrices(calibration) -> tuple[np.ndarray, np.ndarray]:
    """CameraCalibration (E1d-B) -> (K 3x3, cam_to_world 4x4)."""
    from scipy.spatial.transform import Rotation

    fx, fy, cx, cy = calibration.intrinsics_fx_fy_cx_cy_px
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(calibration.cam_to_world_quaternion_xyzw).as_matrix()
    T[:3, 3] = calibration.cam_to_world_position_m
    return K, T


def backproject(depth_m: np.ndarray, K: np.ndarray, cam_to_world: np.ndarray,
                mask: np.ndarray | None = None) -> np.ndarray:
    """Pixels -> world points (N, 3) under FRAME_CONVENTION (-Z forward, +Y up)."""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w]
    if mask is None:
        mask = np.ones_like(depth_m, dtype=bool)
    d = depth_m[mask].astype(np.float64)
    x = (u[mask] + 0.5 - K[0, 2]) / K[0, 0] * d
    y = -(v[mask] + 0.5 - K[1, 2]) / K[1, 1] * d
    pts_cam = np.stack([x, y, -d, np.ones_like(d)], axis=1)
    return (cam_to_world @ pts_cam.T).T[:, :3]


def acquire_rgbd_frames(adapter, kinematics) -> dict[str, RGBDFrame]:
    """Estimator-facing frames from a reset/stepped KinderEnvironmentAdapter.

    Image formation uses the simulator's true camera placement; the pose handed
    to the estimator comes only from FK on whitelisted proprioception.
    """
    if adapter.env is None or adapter.robot_state is None:
        raise RuntimeError("Call adapter.reset(seed) first")
    inner = adapter.env.unwrapped._object_centric_env
    specs = simulator_camera_specs(inner)
    calibrations = {c.camera_id: c for c in kinematics.camera_calibration(adapter.robot_state)}
    frames = {}
    for name, spec in specs.items():
        rgb, depth, _ = render_camera_rgbd(inner.physics_client_id, spec["position"],
                                           spec["quat_xyzw"], spec["width"], spec["height"],
                                           spec["fov"])
        K, T = calibration_to_matrices(calibrations[name])
        frames[name] = RGBDFrame(camera_id=name, rgb=rgb, depth_m=depth, intrinsics=K,
                                 cam_to_world=T)
    return frames


def robot_self_mask(kinematics, state, frame: RGBDFrame, tol_m: float = 0.03,
                    dilate_px: int = 2) -> np.ndarray:
    """Pixels explained by the robot's OWN body (W09 P1 self-filter).

    Uses only robot self-knowledge: the independent robot-only URDF instance in
    ``PinnedRobotKinematics`` posed from whitelisted proprioception, rendered from
    the estimator-facing camera pose. No simulator scene, object, or segmentation
    access. Finger joints are not whitelisted and use the URDF default, hence the
    depth tolerance + dilation.
    """
    import pybullet as p
    from scipy.ndimage import binary_dilation
    from scipy.spatial.transform import Rotation

    kinematics.camera_calibration(state)  # poses the robot-only instance (base + 7 joints)
    h, w = frame.depth_m.shape
    fov = float(np.degrees(2 * np.arctan(h / 2 / frame.intrinsics[1, 1])))
    quat = Rotation.from_matrix(frame.cam_to_world[:3, :3]).as_quat()
    _, robot_depth, _ = render_camera_rgbd(kinematics._client, frame.cam_to_world[:3, 3], quat,
                                           w, h, fov)
    mask = (robot_depth < FAR_M * 0.99) & (robot_depth <= frame.depth_m + tol_m)
    return binary_dilation(mask, iterations=dilate_px) if dilate_px else mask


def evaluator_segmentation(adapter, camera_id: str) -> np.ndarray:
    """ORACLE, evaluator-only: PyBullet object+link segmentation for one camera."""
    inner = adapter.env.unwrapped._object_centric_env
    spec = simulator_camera_specs(inner)[camera_id]
    _, _, seg = render_camera_rgbd(inner.physics_client_id, spec["position"], spec["quat_xyzw"],
                                   spec["width"], spec["height"], spec["fov"], segmentation=True)
    return seg
