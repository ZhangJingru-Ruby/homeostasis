"""W09 P3: planner inputs for arm R2 (perceived-after-scan) from a P2c scene.json.

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p3-closed-loop.md
Only ROBOT fields are copied from KinDER's observation vector (the robot's own state:
base pose, joints, gripper/grasp state); every shelf and cube feature comes from the
perceived scene. The planner's internal sim reads the shelf pose and the cube size from
Shelf3DEnvConfig (verified: _set_object_states sets cube poses only; cubes are created
with config.block_half_extents), so both are overridden with the estimates as well.
"""

from __future__ import annotations

import numpy as np

CUBOID_OBJECT_TYPE = -1.0  # kinder base_env.py: feats["object_type"] = -1.0  # cuboid


def field_index(space) -> dict[tuple[str, str], int]:
    names = []
    for obj in space.constant_objects:
        names.extend((obj.name, f) for f in space.type_features[obj.type])
    if len(names) != int(np.prod(space.shape)):
        raise ValueError("observation schema and vector size disagree")
    return {n: i for i, n in enumerate(names)}


def build_perceived_obs(robot_obs: np.ndarray, space, scene: dict) -> np.ndarray:
    """robot_obs: the post-scan observation vector, used ONLY for robot fields."""
    idx = field_index(space)
    if {o for o, _ in idx} != {"robot", "shelf", "cube0"}:
        raise ValueError("unexpected objects in observation schema")
    if scene.get("cube") is None or scene.get("shelf") is None or scene.get("goal") is None:
        raise ValueError("perceived scene lacks cube, shelf or goal")
    out = np.full(space.shape, np.nan, dtype=space.dtype)
    for (o, f), i in idx.items():
        if o == "robot":
            out[i] = robot_obs[i]
    if out[idx[("robot", "grasp_active")]] != 0:
        raise ValueError("robot is grasping at planning time; not supported")
    c, s = scene["cube"], scene["shelf"]
    vals = {("cube0", "grasp_active"): 0.0, ("cube0", "object_type"): CUBOID_OBJECT_TYPE}
    for k, v in zip(("pose_x", "pose_y", "pose_z"), c["pose"]["position"]):
        vals[("cube0", k)] = v
    for k, v in zip(("pose_qx", "pose_qy", "pose_qz", "pose_qw"), c["pose"]["quat_xyzw"]):
        vals[("cube0", k)] = v
    for k, v in zip(("half_extent_x", "half_extent_y", "half_extent_z"), c["half_extents"]):
        vals[("cube0", k)] = v
    for k, v in zip(("pose_x", "pose_y", "pose_z"), s["pose"]["position"]):
        vals[("shelf", k)] = v
    for k, v in zip(("pose_qx", "pose_qy", "pose_qz", "pose_qw"), s["pose"]["quat_xyzw"]):
        vals[("shelf", k)] = v
    for key, v in vals.items():
        out[idx[key]] = v
    if np.isnan(out).any():
        missing = [k for k, i in idx.items() if np.isnan(out[i])]
        raise ValueError(f"unfilled perceived fields: {missing}")
    return out


def perceived_config(scene: dict):
    """Shelf3DEnvConfig with the estimated shelf pose and cube half extents (D3a: shelf dims unchanged)."""
    from pybullet_helpers.geometry import Pose
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    s, c = scene["shelf"], scene["cube"]
    return Shelf3DEnvConfig(shelf_pose=Pose(tuple(s["pose"]["position"]), tuple(s["pose"]["quat_xyzw"])),
                            block_half_extents=tuple(float(x) for x in c["half_extents"]))
