"""W09 P1 world-frame fusion of an active scan (estimator-facing; no oracle data)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from homeostasis.adapters.kinder_rgbd import backproject
from homeostasis.perception.scan import ScanBundle, valid_mask, view_mask


@dataclass(frozen=True)
class FusedCloud:
    points: np.ndarray  # (M, 3) float32 voxel means, world frame
    colors: np.ndarray  # (M, 3) uint8 mean RGB
    counts: np.ndarray  # (M,) int32 raw points per voxel
    voxel_m: float
    raw_points: np.ndarray  # (N, 3) float32 un-voxelized world points
    raw_to_voxel: np.ndarray  # (N,) int64 voxel index of each raw point
    raw_view: np.ndarray  # (N,) int32 scan view index
    raw_camera: np.ndarray  # (N,) int8: 0 base, 1 wrist
    raw_pixel: np.ndarray  # (N, 2) int16 (v, u)


def view_points(frame, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid pixels of one frame -> (world points, colors, (v,u) pixels)."""
    if mask is None:
        mask = valid_mask(frame)
    pts = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
    v, u = np.nonzero(mask)
    return pts.astype(np.float32), frame.rgb[mask], np.stack([v, u], axis=1).astype(np.int16)


def voxelize(points: np.ndarray, colors: np.ndarray, voxel_m: float):
    keys = np.floor(points / voxel_m).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    m = len(counts)
    mean_pts = np.stack([np.bincount(inverse, points[:, i], m) for i in range(3)], 1) / counts[:, None]
    mean_col = np.stack([np.bincount(inverse, colors[:, i].astype(np.float64), m) for i in range(3)],
                        1) / counts[:, None]
    return mean_pts.astype(np.float32), np.round(mean_col).astype(np.uint8), counts.astype(np.int32), inverse


def fuse_scan(bundle: ScanBundle, voxel_m: float = 0.01,
              cameras: tuple[str, ...] = ("base", "wrist")) -> FusedCloud:
    pts, cols, views, cams, pix = [], [], [], [], []
    for view in bundle.views:
        for ci, cam in enumerate(("base", "wrist")):
            if cam not in cameras:
                continue
            p, c, uv = view_points(view.frames[cam], view_mask(view, cam))
            pts.append(p)
            cols.append(c)
            pix.append(uv)
            views.append(np.full(len(p), view.index, np.int32))
            cams.append(np.full(len(p), ci, np.int8))
    points, colors = np.concatenate(pts), np.concatenate(cols)
    mean_pts, mean_col, counts, inverse = voxelize(points, colors, voxel_m)
    return FusedCloud(points=mean_pts, colors=mean_col, counts=counts, voxel_m=voxel_m,
                      raw_points=points, raw_to_voxel=inverse, raw_view=np.concatenate(views),
                      raw_camera=np.concatenate(cams), raw_pixel=np.concatenate(pix))
