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


@dataclass(frozen=True)
class ScanProtocol:
    base_checkpoints: int = 16
    yaw_per_checkpoint_rad: float = math.pi / 8
    substeps: int = 2
    wrist_joint_index: int = 5
    wrist_raise_step_rad: float = 0.15
    wrist_raise_steps: int = 8
    wrist_checkpoints: int = 16
    name: str = "W09-P1-D6r"


@dataclass(frozen=True)
class ScanView:
    index: int
    phase: str  # "S1_base_sweep" | "S2_wrist_lookup"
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

    def sweep(phase: str, checkpoints: int) -> float:
        start = len(yaw_log) - 1
        for k in range(checkpoints):
            capture(phase, k)
            for _ in range(protocol.substeps):
                act(2, protocol.yaw_per_checkpoint_rad / protocol.substeps)
        return sum(_unwrapped_delta(a, b) for a, b in zip(yaw_log[start:-1], yaw_log[start + 1:]))

    s1 = sweep("S1_base_sweep", protocol.base_checkpoints)
    j0 = adapter.robot_state.arm_joints_rad[protocol.wrist_joint_index]
    for _ in range(protocol.wrist_raise_steps):
        act(-8 + protocol.wrist_joint_index, protocol.wrist_raise_step_rad)
    raised = adapter.robot_state.arm_joints_rad[protocol.wrist_joint_index] - j0
    s2 = sweep("S2_wrist_lookup", protocol.wrist_checkpoints)
    controls = {
        "S1_commanded_yaw_rad": protocol.base_checkpoints * protocol.yaw_per_checkpoint_rad,
        "S1_achieved_yaw_rad": s1,
        "S2_commanded_yaw_rad": protocol.wrist_checkpoints * protocol.yaw_per_checkpoint_rad,
        "S2_achieved_yaw_rad": s2,
        "wrist_commanded_raise_rad": protocol.wrist_raise_steps * protocol.wrist_raise_step_rad,
        "wrist_achieved_raise_rad": raised,
        "env_steps": env_step,
    }
    return ScanBundle(protocol=protocol, views=tuple(views), controls=controls)
