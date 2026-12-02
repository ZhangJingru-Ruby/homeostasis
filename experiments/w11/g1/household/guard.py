"""State-write guard: the ONLY path for object pose writes into the execution world.

`inner.set_state` (public KinDER state access, enabled by allow_state_access=True) is wrapped: a call outside an
allowed caller context is logged as a violation and raises. Every allowed write is logged with its caller and checked
to leave the robot (base, arm joints, fingers, grasp) bit-identical, i.e. no robot teleportation.
"""

from __future__ import annotations

import contextlib

import numpy as np

ALLOWED_CALLERS = ("scenario_setup", "resident_executor")
POSE_FIELDS = ("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw")


class StateWriteViolation(RuntimeError):
    pass


def robot_signature(inner) -> tuple:
    b = inner.robot.get_base()
    return (float(b.x), float(b.y), float(b.rot), tuple(map(float, inner._robot_arm.get_joint_positions())),
            float(inner._robot_arm.get_finger_state()), inner._grasped_object)


class StateWriteGuard:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.log: list[dict] = []
        self.violations: list[dict] = []
        self._caller: str | None = None
        orig = inner.set_state

        def guarded(state):
            if self._caller not in ALLOWED_CALLERS:
                self.violations.append({"caller": self._caller})
                raise StateWriteViolation(f"set_state outside allowed callers (caller={self._caller})")
            return orig(state)
        inner.set_state = guarded

    @contextlib.contextmanager
    def caller(self, name: str):
        prev, self._caller = self._caller, name
        try:
            yield
        finally:
            self._caller = prev

    def set_cube_poses(self, caller: str, poses: dict, tick: int | None = None) -> None:
        """Write ONLY the named cubes' poses (pybullet set_pose), gated by KinDER's public state-access flag.
        (inner.set_state would re-write the robot and every cube from the float32 state vector, i.e. tiny
        unintended robot/non-target displacements; G1 avoids it.)"""
        import pybullet as p
        from pybullet_helpers.geometry import Pose, set_pose
        if caller not in ALLOWED_CALLERS:
            self.violations.append({"caller": caller})
            raise StateWriteViolation(caller)
        inner = self.inner
        inner._check_state_access()                     # public allow_state_access gate
        if inner._grasped_object is not None:
            raise StateWriteViolation(f"object write while the robot holds {inner._grasped_object}")
        cid = inner.physics_client_id
        others = {n: p.getBasePositionAndOrientation(b, physicsClientId=cid) for n, b in inner._cubes.items()
                  if n not in poses}
        before = robot_signature(inner)
        for name, pose in poses.items():
            set_pose(inner._cubes[name], Pose(tuple(map(float, pose[:3])), tuple(map(float, pose[3:7]))), cid)
        robot_unchanged = before == robot_signature(inner)
        others_unchanged = all(p.getBasePositionAndOrientation(inner._cubes[n], physicsClientId=cid) == v
                               for n, v in others.items())
        self.log.append({"tick": tick, "caller": caller, "objects": sorted(poses), "robot_unchanged": robot_unchanged,
                         "others_unchanged": others_unchanged})
        if not (robot_unchanged and others_unchanged):
            self.violations.append({"caller": caller, "robot_changed": not robot_unchanged,
                                    "others_changed": not others_unchanged})
            raise StateWriteViolation("object write changed robot or non-target state")

    def summary(self) -> dict:
        by = {}
        for r in self.log:
            by[r["caller"]] = by.get(r["caller"], 0) + 1
        return {"writes_by_caller": by, "violations": len(self.violations),
                "robot_side_writes": sum(v for k, v in by.items() if k not in ALLOWED_CALLERS),
                "all_writes_robot_unchanged": all(r["robot_unchanged"] for r in self.log),
                "all_writes_others_unchanged": all(r.get("others_unchanged", True) for r in self.log)}


def refresh_obs(env):
    inner = env.unwrapped._object_centric_env
    return np.asarray(env.observation_space.vectorize(inner._get_obs()), dtype=np.float32)
