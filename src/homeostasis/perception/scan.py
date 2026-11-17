"""W09 P1 single-episode active scan (spec 2026-11-17 p1-scan-fusion; plan D6 revised).

Estimator-facing only: actions go through ``adapter.step_robot`` (real env.step),
observations are ``RGBDFrame`` + whitelisted ``SimulatedProprioception``. No
object/fixture pose, segmentation, or private env state is read here. Evaluators
may observe the scan through ``on_view`` (they hold their own oracle access).

Protocol (frozen for P1):
  S1 base sweep:   16 checkpoints, +pi/8 base yaw each (2 env steps of pi/16);
                   capture base+wrist at each checkpoint (first at yaw offset 0).
  S2 wrist look-up: arm joint index 5 raised +0.15 rad x 8 (=1.2 rad), then 16
                   checkpoints, +pi/8 base yaw each; capture base+wrist.
Each sweep ends after a full 2*pi rotation.

W09 P2a (spec 2026-11-17 p2a-blindring) generalises the layout to an explicit
tuple of ``SweepSpec`` (wrist raise steps executed before the sweep, then a full
2*pi base-yaw sweep). ``ScanProtocol()`` with empty ``sweeps`` is still exactly
the frozen P1 action sequence. ``W09_P2_D6R2`` is the P2a protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from homeostasis.adapters.kinder_proprioception import SimulatedProprioception
from homeostasis.adapters.kinder_rgbd import (
    NEAR_M, RGBDFrame, acquire_rgbd_frames, robot_self_mask,
)

MAX_RANGE_M = 6.0
WRIST_MIN_RANGE_M = 0.25  # gripper fingers occupy the wrist view closer than this (P0-b)


MAX_ACTION_MAG = 0.2  # Shelf3DEnvConfig.max_action_mag (per-env-step clip)


@dataclass(frozen=True)
class SweepSpec:
    """Wrist raise (``wrist_raise_steps`` env steps) then one full base-yaw sweep."""

    phase: str
    wrist_raise_steps: int
    checkpoints: int
    substeps: int
    yaw_per_checkpoint_rad: float


def full_sweep(phase: str, wrist_raise_steps: int, checkpoints: int) -> SweepSpec:
    """2*pi sweep with the fewest env steps per checkpoint under MAX_ACTION_MAG."""
    yaw = 2 * math.pi / checkpoints
    return SweepSpec(phase, wrist_raise_steps, checkpoints,
                     math.ceil(yaw / MAX_ACTION_MAG - 1e-9), yaw)


@dataclass(frozen=True)
class ScanProtocol:
    base_checkpoints: int = 16
    yaw_per_checkpoint_rad: float = math.pi / 8
    substeps: int = 2
    wrist_joint_index: int = 5
    wrist_raise_step_rad: float = 0.15
    wrist_raise_steps: int = 8  # total wrist raise steps over the scan
    wrist_checkpoints: int = 16
    name: str = "W09-P1-D6r"
    # P2a: explicit sweep layout. Empty => P1 layout from the fields above. When
    # set, the per-phase fields above are descriptive only (see make_protocol).
    sweeps: tuple = ()

    def sweep_plan(self) -> tuple:
        if self.sweeps:
            return tuple(self.sweeps)
        return (SweepSpec("S1_base_sweep", 0, self.base_checkpoints, self.substeps,
                          self.yaw_per_checkpoint_rad),
                SweepSpec("S2_wrist_lookup", self.wrist_raise_steps, self.wrist_checkpoints,
                          self.substeps, self.yaw_per_checkpoint_rad))


def make_protocol(name: str, sweeps: tuple) -> ScanProtocol:
    """ScanProtocol from a sweep tuple, descriptive fields filled consistently."""
    return ScanProtocol(base_checkpoints=sweeps[0].checkpoints,
                        yaw_per_checkpoint_rad=sweeps[0].yaw_per_checkpoint_rad,
                        substeps=sweeps[0].substeps,
                        wrist_raise_steps=sum(s.wrist_raise_steps for s in sweeps),
                        wrist_checkpoints=sweeps[-1].checkpoints, name=name, sweeps=tuple(sweeps))


# W09 P2a (spec 2026-11-17 p2a-blindring; selection on the static view library,
# experiments/w09/p2a_blindring.py, rule v2): candidate c_mid3_k16 = P1 unchanged
# (S1 at wrist level 0, S2 at total raise 1.2 rad) PLUS one extra 2*pi sweep
# "S1b_wrist_mid" with the wrist raised 3 x 0.15 rad. P1's capture poses are a
# strict subset of these, so nothing P1 saw is lost: the S1 wrist view keeps the
# near-robot ring (r ~0.3 m, below the base camera's footprint) and S1b covers the
# r 1.3-1.41 m spawn-square corners. Every feasible (cell, yaw) is seen in >= 2
# views with >= 200 px (library). 104 env steps, 48 views.
# Superseded rule-v1 choice b_pre3_k16 (raise BEFORE S1, 72 steps) replaced the S1
# wrist view instead of adding one and left the cells at r ~0.3 m with 0 px.
W09_P2_D6R2 = make_protocol("W09-P2-D6r2", (full_sweep("S1_base_sweep", 0, 16),
                                            full_sweep("S1b_wrist_mid", 3, 16),
                                            full_sweep("S2_wrist_lookup", 5, 16)))
PROTOCOLS = {"W09-P1-D6r": ScanProtocol(), "W09-P2-D6r2": W09_P2_D6R2}


def planned_views(protocol: ScanProtocol) -> list[dict]:
    """Commanded (open-loop) capture schedule: one entry per captured view.

    Pure function of the protocol (no env): phase, checkpoint, env_step at
    capture, cumulative wrist raise steps, cumulative commanded base yaw.
    """
    out, env_step, raise_steps, yaw = [], 0, 0, 0.0
    for sw in protocol.sweep_plan():
        raise_steps += sw.wrist_raise_steps
        env_step += sw.wrist_raise_steps
        for k in range(sw.checkpoints):
            out.append({"phase": sw.phase, "checkpoint": k, "env_step": env_step,
                        "wrist_raise_steps": raise_steps, "yaw_cmd_rad": yaw})
            env_step += sw.substeps
            yaw += sw.yaw_per_checkpoint_rad
    return out


def planned_env_steps(protocol: ScanProtocol) -> int:
    return sum(s.wrist_raise_steps + s.checkpoints * s.substeps for s in protocol.sweep_plan())


@dataclass(frozen=True)
class ScanView:
    index: int
    phase: str  # SweepSpec.phase, e.g. "S1_base_sweep" | "S2_wrist_lookup"
    checkpoint: int
    env_step: int
    proprioception: SimulatedProprioception
    frames: dict  # camera_id -> RGBDFrame
    self_masks: dict  # camera_id -> bool mask of robot-own-body pixels (self-model)


@dataclass(frozen=True)
class ScanBundle:
    protocol: ScanProtocol
    views: tuple
    controls: dict = field(default_factory=dict)  # commanded vs achieved summary


def valid_mask(frame: RGBDFrame, self_mask: np.ndarray | None = None) -> np.ndarray:
    d = frame.depth_m
    mask = (d > NEAR_M + 1e-3) & (d < MAX_RANGE_M) & np.isfinite(d)
    if frame.camera_id == "wrist":
        mask &= d > WRIST_MIN_RANGE_M
    if self_mask is not None:
        mask &= ~self_mask
    return mask


def view_mask(view: "ScanView", camera_id: str) -> np.ndarray:
    return valid_mask(view.frames[camera_id], view.self_masks[camera_id])


def _unwrapped_delta(a: float, b: float) -> float:
    return (b - a + math.pi) % (2 * math.pi) - math.pi


def run_active_scan(adapter, kinematics, protocol: ScanProtocol = ScanProtocol(),
                    on_view: Callable[[ScanView], None] | None = None,
                    on_step: Callable[[int], None] | None = None) -> ScanBundle:
    if adapter.env is None or adapter.robot_state is None:
        raise RuntimeError("Call adapter.reset(seed) first")
    shape = adapter.env.action_space.shape
    views: list[ScanView] = []
    env_step = 0
    yaw_log: list[float] = [adapter.robot_state.base_yaw_rad]

    def act(index: int, value: float) -> None:
        nonlocal env_step
        action = np.zeros(shape, dtype=np.float32)
        action[index] = value
        adapter.step_robot(action)
        env_step += 1
        yaw_log.append(adapter.robot_state.base_yaw_rad)
        if on_step is not None:
            on_step(env_step)

    def capture(phase: str, checkpoint: int) -> None:
        frames = acquire_rgbd_frames(adapter, kinematics)
        state = adapter.robot_state
        view = ScanView(index=len(views), phase=phase, checkpoint=checkpoint,
                        env_step=env_step, proprioception=state, frames=frames,
                        self_masks={c: robot_self_mask(kinematics, state, f)
                                    for c, f in frames.items()})
        views.append(view)
        if on_view is not None:
            on_view(view)

    def sweep(sw: SweepSpec) -> float:
        start = len(yaw_log) - 1
        for k in range(sw.checkpoints):
            capture(sw.phase, k)
            for _ in range(sw.substeps):
                act(2, sw.yaw_per_checkpoint_rad / sw.substeps)
        return sum(_unwrapped_delta(a, b) for a, b in zip(yaw_log[start:-1], yaw_log[start + 1:]))

    j0 = adapter.robot_state.arm_joints_rad[protocol.wrist_joint_index]
    controls, raise_steps = {}, 0
    for sw in protocol.sweep_plan():
        for _ in range(sw.wrist_raise_steps):
            act(-8 + protocol.wrist_joint_index, protocol.wrist_raise_step_rad)
        raise_steps += sw.wrist_raise_steps
        achieved = sweep(sw)
        key = sw.phase.split("_")[0]
        controls[f"{key}_commanded_yaw_rad"] = sw.checkpoints * sw.yaw_per_checkpoint_rad
        controls[f"{key}_achieved_yaw_rad"] = achieved
    controls["wrist_commanded_raise_rad"] = raise_steps * protocol.wrist_raise_step_rad
    controls["wrist_achieved_raise_rad"] = (
        adapter.robot_state.arm_joints_rad[protocol.wrist_joint_index] - j0)
    controls["env_steps"] = env_step
    return ScanBundle(protocol=protocol, views=tuple(views), controls=controls)
