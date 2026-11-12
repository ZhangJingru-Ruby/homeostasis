"""Deterministic E2 RGB baseline for the frozen offline static-scene scan.

Cube: detect red connected component in each base yaw RGB; select the largest
fully framed component by RGB area. Its bottom-center pixel is projected onto
the named z=0 ground plane; cube center z is its declared half height. This is
an approximate geometric heuristic, not an orientation estimate.
Shelf: dark fixture appearance is detected in wrist RGB. No metric placement
surface is asserted without a validated image-to-surface geometry mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from homeostasis.core.types import ObjectEstimate, PlacementSurfaceEstimate, SceneEstimate
from homeostasis.perception.e1db_scan import ScanCheckpoint, StaticSceneScan


ESTIMATOR_ID = "e2_rgb_red_component_ground_ray_v1"
GROUND_PRIOR = "benchmark_ground_plane_world_z_0_m"
RED_MIN_R = 130
RED_R_OVER_G = 1.4
RED_R_OVER_B = 1.4
RED_MIN_AREA_PX = 500
EDGE_MARGIN_PX = 4
SHELF_MAX_R = 65
SHELF_MIN_AREA_PX = 4000


@dataclass(frozen=True)
class Detection:
    frame_id: str
    camera_id: str
    phase: str
    checkpoint_index: int
    area_px: int
    bbox_xyxy_px: tuple[int, int, int, int]
    anchor_uv_px: tuple[float, float]


@dataclass(frozen=True)
class E2Result:
    scene: SceneEstimate
    cube_detection: Detection | None
    shelf_detection: Detection | None
    cube_failure_reason: str | None
    shelf_failure_reason: str | None
    cube_candidate_frames: int
    shelf_candidate_frames: int
    prior: str = GROUND_PRIOR


def _image(checkpoint: ScanCheckpoint, camera: str) -> np.ndarray:
    frame = next(f for f in checkpoint.frames if f.camera_id == camera)
    return np.frombuffer(frame.rgb_uint8, dtype=np.uint8).reshape(frame.rgb_shape_hwc)


def _largest_component(mask: np.ndarray) -> tuple[int, tuple[int, int, int, int]] | None:
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    label = int(np.argmax(areas))
    if areas[label] == 0:
        return None
    ys, xs = np.where(labels == label)
    return int(areas[label]), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _cube_candidate(checkpoint: ScanCheckpoint) -> Detection | None:
    rgb = _image(checkpoint, "base").astype(np.float32)
    red = ((rgb[:, :, 0] > RED_MIN_R) &
           (rgb[:, :, 0] > RED_R_OVER_G * rgb[:, :, 1]) &
           (rgb[:, :, 0] > RED_R_OVER_B * rgb[:, :, 2]))
    component = _largest_component(red)
    if component is None:
        return None
    area, (x0, y0, x1, y1) = component
    if (area < RED_MIN_AREA_PX or x0 < EDGE_MARGIN_PX or y0 < EDGE_MARGIN_PX or
            x1 >= 640 - EDGE_MARGIN_PX or y1 >= 360 - EDGE_MARGIN_PX):
        return None
    return Detection(checkpoint.frame_id("base"), "base", checkpoint.phase,
                     checkpoint.checkpoint_index, area, (x0, y0, x1, y1),
                     ((x0 + x1) / 2, float(y1)))


def _shelf_candidate(checkpoint: ScanCheckpoint) -> Detection | None:
    rgb = _image(checkpoint, "wrist").astype(np.float32)
    dark_brown = ((rgb[:, :, 0] < SHELF_MAX_R) &
                  (rgb[:, :, 1] < SHELF_MAX_R * .65) &
                  (rgb[:, :, 2] < SHELF_MAX_R * .45) &
                  (rgb[:, :, 0] > 1.1 * rgb[:, :, 1]))
    clean = ndimage.binary_opening(dark_brown, structure=np.ones((3, 3)))
    component = _largest_component(clean)
    if component is None:
        return None
    area, (x0, y0, x1, y1) = component
    if area < SHELF_MIN_AREA_PX or x1 - x0 < 60 or y1 - y0 < 50 or x0 <= 1 or x1 >= 638:
        return None
    return Detection(checkpoint.frame_id("wrist"), "wrist", checkpoint.phase,
                     checkpoint.checkpoint_index, area, (x0, y0, x1, y1),
                     ((x0 + x1) / 2, (y0 + y1) / 2))


def _ground_intersection(checkpoint: ScanCheckpoint, uv: tuple[float, float]) -> np.ndarray | None:
    camera = next(f.calibration for f in checkpoint.frames if f.camera_id == "base")
    fx, fy, cx, cy = camera.intrinsics_fx_fy_cx_cy_px
    local_ray = np.array([(uv[0] - cx) / fx, -(uv[1] - cy) / fy, -1.0])
    ray = Rotation.from_quat(camera.cam_to_world_quaternion_xyzw).apply(local_ray)
    origin = np.asarray(camera.cam_to_world_position_m)
    if ray[2] >= -1e-5:
        return None
    distance = -origin[2] / ray[2]
    if distance <= 0 or distance > 20:
        return None
    position = origin + distance * ray
    position[2] = checkpoint.geometry_priors.cube_half_extents_m[2]
    return position


def estimate_scene(scan: StaticSceneScan) -> E2Result:
    """Consume the complete fixed scan. No evaluator data is accepted."""
    checkpoints = scan.all_checkpoints()
    if len(checkpoints) != 18 or len(scan.yaw_scan) != 8 or len(scan.wrist_scan) != 10:
        raise ValueError("full fixed RGB scan required")
    cube_candidates = [(candidate, checkpoint) for checkpoint in scan.yaw_scan
                       if (candidate := _cube_candidate(checkpoint)) is not None]
    # Inspect all wrist checkpoints. Appearance is reported, never used as a
    # metric shelf pose or as a cube oracle view selector.
    shelf_candidates = [candidate for checkpoint in scan.wrist_scan
                        if (candidate := _shelf_candidate(checkpoint)) is not None]
    cube_selected = max(cube_candidates, key=lambda item: item[0].area_px) if cube_candidates else None
    shelf_selected = max(shelf_candidates, key=lambda item: item.area_px) if shelf_candidates else None
    cube_position = None
    cube_reason = "no_fully_framed_red_component" if cube_selected is None else None
    if cube_selected is not None:
        cube_position = _ground_intersection(cube_selected[1], cube_selected[0].anchor_uv_px)
        if cube_position is None:
            cube_reason = "camera_ray_does_not_intersect_ground_in_front"
    # Heuristic support flag only: 0.5 is uncalibrated and is not a probability.
    object_estimate = ObjectEstimate("cube0", cube_position, None,
                                     0.5 if cube_position is not None else 0.0,
                                     cube_position is None)
    surface_reason = ("shelf_appearance_not_detected" if shelf_selected is None else
                      "fixture_visible_but_first_layer_metric_pose_unresolved")
    scene = SceneEstimate(
        objects=[object_estimate],
        unobserved_object_ids=["cube0"] if cube_position is None else [],
        source_frame_ids=([cube_selected[0].frame_id] if cube_position is not None else []) +
                         ([shelf_selected.frame_id] if shelf_selected else []),
        estimator_id=ESTIMATOR_ID,
        placement_surfaces=[PlacementSurfaceEstimate(
            "shelf_first_placement_layer", None, None, 0.0, True, surface_reason)],
    )
    return E2Result(scene, cube_selected[0] if cube_selected else None,
                    shelf_selected, cube_reason, surface_reason,
                    len(cube_candidates), len(shelf_candidates))
