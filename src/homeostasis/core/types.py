"""Shared observational contracts (W08).

All types carry explicit provenance fields. Privileged simulator state must
never appear in these dataclasses at inference time; use the Evaluator offline
path for oracle references.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class ObservedFrame:
    """Raw sensor observation from one camera at one timestep.

    image_rgb: (H, W, 3) uint8 or None if not available.
    depth: (H, W) float32 metres or None if not available.
    camera_id: str identifier matching environment conventions.
    intrinsics: 3x3 camera matrix (fx, fy, cx, cy encoded), or None.
    cam_to_world: 4x4 homogeneous transform with source label, or None.
    cam_to_world_source: e.g. "kinder_extrinsics", "calibration_file".
    timestamp: float seconds.
    frame_convention: e.g. "OpenCV" (z forward, y down).
    """
    image_rgb: Optional[np.ndarray]
    depth: Optional[np.ndarray]
    camera_id: str
    intrinsics: Optional[np.ndarray]
    cam_to_world: Optional[np.ndarray]
    cam_to_world_source: str
    timestamp: float
    frame_convention: str


@dataclass
class ObjectEstimate:
    """Estimated state of one object from perception.

    position_m: (3,) float32 in world frame, metres.
    orientation_quat: (4,) xyzw or None.
    confidence: 0–1 float; 0 = unknown / unobserved.
    object_id: str matching environment object naming.
    is_unknown: True when object was not observed and position is a prior.
    """
    object_id: str
    position_m: Optional[np.ndarray]
    orientation_quat: Optional[np.ndarray]
    confidence: float
    is_unknown: bool = False


@dataclass
class PlacementSurfaceEstimate:
    """Task surface; ``None`` means RGB did not support metric reconstruction."""

    surface_id: str
    center_m: Optional[np.ndarray]
    normal_world: Optional[np.ndarray]
    confidence: float
    is_unknown: bool = True
    failure_reason: Optional[str] = None


@dataclass
class SceneEstimate:
    """Estimated scene from one or more ObservedFrames.

    objects: estimated states, including unknown/missing ones.
    unobserved_object_ids: ids present in task but not seen in any frame.
    source_frame_ids: camera_ids whose frames contributed to this estimate.
    estimator_id: str identifying the estimator version/config.
    """
    objects: list[ObjectEstimate] = field(default_factory=list)
    unobserved_object_ids: list[str] = field(default_factory=list)
    source_frame_ids: list[str] = field(default_factory=list)
    estimator_id: str = "unknown"
    placement_surfaces: list[PlacementSurfaceEstimate] = field(default_factory=list)
