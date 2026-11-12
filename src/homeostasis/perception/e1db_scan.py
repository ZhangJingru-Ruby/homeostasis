"""Whitelist E1d-B RGB scan into inference-only values.

The E1d-B JSON also contains evaluator masks and poses. This module copies
approved fields into fresh types and never returns any source dictionaries.
Yaw and wrist branches remain separate reset episodes of one static scene.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from homeostasis.adapters.kinder_proprioception import (
    CameraCalibration, GeometryPriors, InferenceFrame, PinnedRobotKinematics,
    SimulatedProprioception,
)


@dataclass(frozen=True)
class ScanCheckpoint:
    seed: int
    phase: str
    checkpoint_index: int
    robot_state: SimulatedProprioception
    geometry_priors: GeometryPriors
    frames: tuple[InferenceFrame, InferenceFrame]

    def frame_id(self, camera: str) -> str:
        return f"seed{self.seed}:{self.phase}{self.checkpoint_index:02d}:{camera}"


@dataclass(frozen=True)
class StaticSceneScan:
    seed: int
    yaw_scan: tuple[ScanCheckpoint, ...]
    wrist_scan: tuple[ScanCheckpoint, ...]
    acquisition_note: str = "separate_resets_same_static_scene_offline_only"

    def all_checkpoints(self) -> tuple[ScanCheckpoint, ...]:
        return self.yaw_scan + self.wrist_scan


def _state(raw: dict) -> SimulatedProprioception:
    if set(raw) != {"base_x_m", "base_y_m", "base_yaw_rad", "arm_joints_rad",
                    "source", "localization_assumption"}:
        raise ValueError("unexpected robot-state fields")
    joints = tuple(float(x) for x in raw["arm_joints_rad"])
    if len(joints) != 7 or raw["source"] != "simulated_proprioception" or raw[
        "localization_assumption"] != "idealized_noise_free_robot_localization":
        raise ValueError("unapproved robot-state contract")
    values = (float(raw["base_x_m"]), float(raw["base_y_m"]),
              float(raw["base_yaw_rad"]), *joints)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite robot state")
    return SimulatedProprioception(*values[:3], joints)


def _priors(raw: dict) -> GeometryPriors:
    expected = {"cube_half_extents_m", "shelf_width_m", "shelf_depth_m",
                "shelf_height_m", "shelf_spacing_m", "source"}
    if set(raw) != expected:
        raise ValueError("unexpected geometry-prior fields")
    result = GeometryPriors(
        cube_half_extents_m=tuple(float(x) for x in raw["cube_half_extents_m"]),
        shelf_width_m=float(raw["shelf_width_m"]),
        shelf_depth_m=float(raw["shelf_depth_m"]),
        shelf_height_m=float(raw["shelf_height_m"]),
        shelf_spacing_m=float(raw["shelf_spacing_m"]),
        source=str(raw["source"]),
    )
    if result != GeometryPriors():
        raise ValueError("geometry priors differ from pinned declared dimensions")
    return result


def _frame(root: Path, camera: str, raw: dict, derived: CameraCalibration,
           seed: int, phase: str, index: int) -> InferenceFrame:
    if not {"rgb", "calibration"} <= set(raw):
        raise ValueError("missing camera RGB/calibration")
    saved = raw["calibration"]
    if saved["camera_id"] != camera:
        raise ValueError("camera identity mismatch")
    # Recompute from robot-only FK. Manifest camera pose is checked but not used.
    for key, actual in (("cam_to_world_position_m", derived.cam_to_world_position_m),
                        ("cam_to_world_quaternion_xyzw", derived.cam_to_world_quaternion_xyzw),
                        ("intrinsics_fx_fy_cx_cy_px", derived.intrinsics_fx_fy_cx_cy_px)):
        if not np.allclose(saved[key], actual, atol=1e-6, rtol=0):
            raise ValueError(f"manifest {camera} calibration disagrees with robot-only FK: {key}")
    if saved["frame_convention"] != derived.frame_convention:
        raise ValueError("camera frame convention mismatch")
    rgb_info = raw["rgb"]
    name = str(rgb_info["path"])
    if name != f"{camera}_seed{seed}_{phase}{index:02d}.png":
        raise ValueError("unexpected RGB path")
    image_path = root / name
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != rgb_info["sha256"]:
        raise ValueError(f"RGB hash mismatch: {name}")
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if tuple(rgb_info["shape"]) != (360, 640, 3) or rgb.shape != (360, 640, 3):
        raise ValueError("unexpected RGB shape")
    return InferenceFrame(camera, rgb.shape, rgb.tobytes(), derived)


def load_e1db_scan(manifest_path: Path, seed: int) -> StaticSceneScan:
    """Load full fixed scan for one seed; labels have a separate evaluator path."""
    manifest_path = Path(manifest_path)
    source = json.loads(manifest_path.read_text())
    if source["experiment"] != "E1d-B" or source["env_id"] != "kinder/KinematicShelf3D-o1-v0":
        raise ValueError("unexpected RGB acquisition contract")
    if seed not in source["seeds"]:
        raise ValueError("seed absent from manifest")
    records = [x for x in source["records"] if x["seed"] == seed]
    if len(records) != 1:
        raise ValueError("expected exactly one record for seed")
    record = records[0]
    kinematics = PinnedRobotKinematics()
    try:
        branches = {}
        for phase, count in (("yaw", 8), ("wrist", 10)):
            checkpoints = record[f"{phase}_scan"]
            if len(checkpoints) != count:
                raise ValueError("incomplete fixed scan")
            selected = []
            for index, checkpoint in enumerate(checkpoints):
                if (checkpoint["seed"], checkpoint["phase"], checkpoint["checkpoint_index"]) != (seed, phase, index):
                    raise ValueError("misaligned scan checkpoint")
                state = _state(checkpoint["robot_state"])
                priors = _priors(checkpoint["geometry_priors"])
                derived = kinematics.camera_calibration(state)
                if set(checkpoint["cameras"]) != {"base", "wrist"}:
                    raise ValueError("only base/wrist RGB may enter inference")
                frames = tuple(_frame(manifest_path.parent, name, checkpoint["cameras"][name], cal,
                                      seed, phase, index)
                               for name, cal in zip(("base", "wrist"), derived, strict=True))
                selected.append(ScanCheckpoint(seed, phase, index, state, priors, frames))
            branches[phase] = tuple(selected)
        return StaticSceneScan(seed, branches["yaw"], branches["wrist"])
    finally:
        kinematics.close()
