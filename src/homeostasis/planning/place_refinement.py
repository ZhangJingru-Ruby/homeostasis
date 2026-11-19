"""W09 final sprint Phase B: guarded-descent release (GDR) + optional place-height raise (spec 2026-11-19, Phase B).

GDR is a CONTROLLER-level change, closed loop on the robot's OWN state only:
  execute the plan unchanged; if a planned "open" leaves the robot still grasping (robot.grasp_active, the gripper's
  own object-held status, already a public robot field in P3), stop following the plan and repeat
  {descend the end effector by step_mm in world -z, open} until KinDER accepts the release or the cumulative
  descent reaches max_descent_mm. The descent IK uses an independent robot-only URDF instance (same model as the
  env's TidyBot+Kinova), driven by the robot's base/joint fields; nothing reads object or shelf state.
Label: geometric approximation of a contact-triggered release. KinDER's support predicate (held object within 5 mm of
a surface) is the only "contact" signal a kinematic simulator offers without a collision; on hardware this maps to an
F/T or tactile contact trigger, not to the gripper status. KinDER's 5 mm rule, collision checks and goal are untouched.

raise_mm (optional, GDR5 arm): runtime patch of the KinDER shelf place skill that adds raise_mm to the planned place
height ON TOP of D1 (compiled from the original method source; PRPL repo not modified). One value per process.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from dataclasses import dataclass

import numpy as np

from homeostasis.planning import kinder_patch

GDR_DEFAULTS = {"step_mm": 4.0, "max_descent_mm": 40.0, "raise_mm": 0.0}  # frozen in the spec (Phase B)


@dataclass(frozen=True)
class GDRParams:
    step_mm: float = 4.0
    max_descent_mm: float = 40.0
    raise_mm: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "GDRParams":
        bad = set(d) - set(GDR_DEFAULTS)
        if bad:
            raise ValueError(f"unknown place_refinement fields {sorted(bad)}")
        p = cls(**{**GDR_DEFAULTS, **d})
        if not 0 < p.step_mm < 5.0:
            raise ValueError("step_mm must be in (0, 5) mm: a larger step can skip KinDER's 5 mm release band")
        return p


# ---------------------------------------------------------------- planner-side raise (GDR5)
def _original_step_source() -> str:
    """Source of the ORIGINAL GroundPlaceController.step, read from the (unmodified) module file."""
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    cls_src = textwrap.dedent(inspect.getsource(m.GroundPlaceController))
    node = next(n for n in ast.parse(cls_src).body[0].body if isinstance(n, ast.FunctionDef) and n.name == "step")
    lines = cls_src.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1 - len(node.decorator_list):node.end_lineno])  # class-body indent kept


def apply_raise(raise_mm: float) -> dict:
    """D1 + place-height raise. Must run in a fresh process (pool maxtasksperchild=1); refuses to mix values."""
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    cls = m.GroundPlaceController
    cur = getattr(cls, "_w09_gdr_raise", None)
    if cur is not None:
        if cur["raise_mm"] != raise_mm:
            raise RuntimeError("a different place raise is already applied in this process")
        return cur
    if getattr(cls, "_w09_p3_patch", None):
        raise RuntimeError("D1 already applied without raise; apply_raise must replace it in a fresh process")
    raw = _original_step_source()
    if raw.count(kinder_patch.ORIG) != 1:
        raise RuntimeError("place-height code not found exactly once; KinDER skill changed")
    new = kinder_patch.NEW.replace(
        "  # W09 P3 patch: follow the target shelf z\n",
        f"  # W09 P3 patch: follow the target shelf z\n                + {raise_mm / 1000.0!r}  # W09 GDR raise\n")
    src = textwrap.dedent(raw.replace(kinder_patch.ORIG, new))
    ns: dict = {}
    exec(compile(src, f"<w09_gdr_raise:{m.__file__}>", "exec"), m.__dict__, ns)  # noqa: S102
    cls.step = ns["step"]
    info = {"patched": "GroundPlaceController.step (D1 + raise)", "raise_mm": raise_mm,
            "original_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "patched_sha256": hashlib.sha256(src.encode()).hexdigest()}
    cls._w09_gdr_raise = info
    cls._w09_p3_patch = {**info, "includes_d1": True}  # so is_applied() is True (D1 is part of this patch)
    return info


# ---------------------------------------------------------------- descent IK (robot-only model)
class DescentIK:
    """Independent TidyBot+Kinova URDF in its own DIRECT client; inputs = robot base pose + arm joints only."""

    def __init__(self) -> None:
        import pybullet as p
        from pybullet_helpers.geometry import SE2Pose
        from pybullet_helpers.robots import create_pybullet_mobile_robot
        self._p = p
        self._client = p.connect(p.DIRECT)
        self._robot = create_pybullet_mobile_robot(
            "tidybot-kinova", self._client, base_z=0.0, base_home_pose=SE2Pose.identity(),
            base_pose_lower_bound=SE2Pose(-10.0, -10.0, -np.pi), base_pose_upper_bound=SE2Pose(10.0, 10.0, np.pi))

    def close(self) -> None:
        if self._client is not None:
            self._p.disconnect(self._client)
            self._client = None

    def _fk(self, q: np.ndarray) -> np.ndarray:
        self._robot.arm.set_joints(list(q) + list(self._fingers))
        ee = self._robot.arm.get_end_effector_pose()
        rv = _quat_to_rotvec(ee.orientation)
        return np.concatenate([np.asarray(ee.position), rv])

    def descend(self, base_xyr, q, dz_m: float, iters: int = 6) -> tuple[np.ndarray, float]:
        """Joint target that moves the EE by (0, 0, -dz) in the world, orientation and xy held. Returns (q, pos err m)."""
        from pybullet_helpers.geometry import SE2Pose
        self._robot.set_base(SE2Pose(*base_xyr))
        self._fingers = self._robot.arm.get_joint_positions()[7:]
        q = np.asarray(q, dtype=np.float64)
        x0 = self._fk(q)
        goal = x0.copy()
        goal[2] -= dz_m
        qk, eps, lam = q.copy(), 1e-6, 1e-4
        for _ in range(iters):
            xk = self._fk(qk)
            err = goal - xk
            err[3:] = _rotvec_diff(goal[3:], xk[3:])
            if np.linalg.norm(err[:3]) < 1e-6 and np.linalg.norm(err[3:]) < 1e-5:
                break
            J = np.zeros((6, 7))
            for j in range(7):
                dq = np.zeros(7)
                dq[j] = eps
                xj = self._fk(qk + dq)
                d = xj - xk
                d[3:] = _rotvec_diff(xj[3:], xk[3:])
                J[:, j] = d / eps
            qk = qk + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
        xf = self._fk(qk)
        return qk, float(np.linalg.norm(goal[:3] - xf[:3]))


def _quat_to_rotvec(q) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_rotvec()


def _rotvec_diff(a, b) -> np.ndarray:
    """Rotation-vector of R_a R_b^T (small-angle error a - b)."""
    from scipy.spatial.transform import Rotation
    return (Rotation.from_rotvec(a) * Rotation.from_rotvec(b).inv()).as_rotvec()


def robot_fields(obs: np.ndarray, idx: dict) -> tuple[tuple[float, float, float], np.ndarray, bool]:
    """(base x, y, yaw), arm joints, grasping — the robot's own public fields only."""
    base = tuple(float(obs[idx[("robot", k)]]) for k in ("pos_base_x", "pos_base_y", "pos_base_rot"))
    q = np.array([obs[idx[("robot", f"joint_{i}")]] for i in range(1, 8)], dtype=np.float64)
    return base, q, bool(obs[idx[("robot", "grasp_active")]] > 0.5)
