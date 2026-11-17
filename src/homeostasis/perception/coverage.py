"""W09 P2a scan-coverage geometry (spec 2026-11-17 p2a-blindring, A1/A2).

Pure geometry used to DESIGN the scan protocol and to diagnose coverage. Inputs
are only: a depth image of the scene WITHOUT the hypothesised object, the
camera model (K, cam_to_world under the PyBullet -Z-forward convention), and
hypothesised object boxes drawn from a task-level prior (spawn bounds + object
size). No per-episode object pose, segmentation or simulator state is read here.

Conventions follow ``adapters.kinder_rgbd.backproject``: pixel centres at
(u + 0.5, v + 0.5); depth is eye-space z (distance along the optical axis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from homeostasis.adapters.kinder_rgbd import NEAR_M, backproject

FLOOR_BAND_M = 0.02  # |z| below this counts as a floor hit


def camera_ray_dirs(K: np.ndarray, cam_to_world: np.ndarray, h: int, w: int) -> np.ndarray:
    """(h, w, 3) world-frame ray directions scaled so that a hit at parameter t
    has eye-space depth exactly t."""
    v, u = np.mgrid[0:h, 0:w]
    x = (u + 0.5 - K[0, 2]) / K[0, 0]
    y = -(v + 0.5 - K[1, 2]) / K[1, 1]
    rays = np.stack([x, y, -np.ones_like(x)], axis=-1)
    return rays @ cam_to_world[:3, :3].T


def yaw_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def box_visible_pixels(static_depth: np.ndarray, K: np.ndarray, cam_to_world: np.ndarray,
                       centers: np.ndarray, yaws: np.ndarray, half_extents,
                       ray_dirs: np.ndarray | None = None, min_depth_m: float = 0.0,
                       near_m: float = NEAR_M) -> np.ndarray:
    """Visible pixel count of each hypothesised yaw-rotated box in one camera.

    A pixel counts when its centre ray hits the box (nearest entry beyond the
    near plane) strictly in front of ``static_depth`` (scene without the box,
    robot body included => self-occlusion is accounted for). ``min_depth_m``
    optionally also requires the hit depth to exceed a sensor minimum range.
    Returns int32 counts, shape (N,).
    """
    h, w = static_depth.shape
    centers = np.asarray(centers, float).reshape(-1, 3)
    yaws = np.asarray(yaws, float).reshape(-1)
    half = np.asarray(half_extents, float)
    if ray_dirs is None:
        ray_dirs = camera_ray_dirs(K, cam_to_world, h, w)
    o = cam_to_world[:3, 3]
    Rwc = cam_to_world[:3, :3]
    out = np.zeros(len(centers), np.int32)
    # Project the 8 corners of every box to get conservative pixel bounding boxes.
    rots = np.stack([yaw_rot(y) for y in yaws])  # (N,3,3)
    corners = centers[:, None, :] + np.einsum("nij,kj->nki", rots, _CORNER_SIGNS * half)
    pc = (corners - o) @ Rwc  # (N,8,3) camera frame
    depth = -pc[..., 2]
    for i in range(len(centers)):
        d = depth[i]
        if np.all(d <= near_m):
            continue
        if np.any(d <= near_m):  # straddles the near plane: scan the whole image
            u0, u1, v0, v1 = 0, w, 0, h
        else:
            us = pc[i, :, 0] / d * K[0, 0] + K[0, 2] - 0.5
            vs = -pc[i, :, 1] / d * K[1, 1] + K[1, 2] - 0.5
            u0, u1 = max(int(np.floor(us.min())), 0), min(int(np.ceil(us.max())) + 1, w)
            v0, v1 = max(int(np.floor(vs.min())), 0), min(int(np.ceil(vs.max())) + 1, h)
            if u0 >= u1 or v0 >= v1:
                continue
        R = rots[i]
        dl = ray_dirs[v0:v1, u0:u1] @ R  # world dir -> box frame (R^T d)
        ol = (o - centers[i]) @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dl
            t1 = (-half - ol) * inv
            t2 = (half - ol) * inv
        tmin = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf).max(-1)
        tmax = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(-1)
        hit = (tmax >= tmin) & (tmin > near_m)
        hit &= tmin < static_depth[v0:v1, u0:u1]
        if min_depth_m > 0:
            hit &= tmin > min_depth_m
        out[i] = int(hit.sum())
    return out


@dataclass(frozen=True)
class FloorGrid:
    """Square grid of floor cells centred on the world origin."""

    cell_m: float = 0.02
    half_extent_m: float = 3.5

    @property
    def n(self) -> int:
        return int(round(2 * self.half_extent_m / self.cell_m))

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        c = -self.half_extent_m + (np.arange(self.n) + 0.5) * self.cell_m
        return np.meshgrid(c, c, indexing="ij")  # (x, y), index [ix, iy]

    def cells_hit(self, points: np.ndarray, floor_z: float = 0.0,
                  band_m: float = FLOOR_BAND_M) -> np.ndarray:
        """Boolean (n, n) grid: cells containing >= 1 floor point."""
        grid = np.zeros((self.n, self.n), bool)
        p = points[np.abs(points[:, 2] - floor_z) < band_m]
        idx = np.floor((p[:, :2] + self.half_extent_m) / self.cell_m).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < self.n), axis=1)
        grid[idx[ok, 0], idx[ok, 1]] = True
        return grid


def frame_floor_cells(frame, mask: np.ndarray, grid: FloorGrid, floor_z: float = 0.0) -> np.ndarray:
    pts = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
    return grid.cells_hit(pts, floor_z)


def radial_profile(observed: np.ndarray, grid: FloorGrid, r_max: float = 3.5,
                   bin_m: float = 0.2, region: np.ndarray | None = None) -> list[dict]:
    """Observed fraction of grid cells per radial annulus (cell centre radius)."""
    X, Y = grid.centers()
    r = np.hypot(X, Y)
    out = []
    for lo in np.arange(0.0, r_max - 1e-9, bin_m):
        sel = (r >= lo) & (r < lo + bin_m)
        if region is not None:
            sel &= region
        n = int(sel.sum())
        out.append({"r_lo": round(float(lo), 3), "r_hi": round(float(lo + bin_m), 3), "cells": n,
                    "observed_frac": float(observed[sel].mean()) if n else None})
    return out


def spawn_grid(lo: float = -1.0, hi: float = 1.0, step_m: float = 0.05) -> np.ndarray:
    """Node grid (inclusive of the bounds) of hypothesised object centres, (M, 2)."""
    g = np.arange(lo, hi + 1e-9, step_m)
    X, Y = np.meshgrid(g, g, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], axis=1)
