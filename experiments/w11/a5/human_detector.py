"""A5 proxy-specific resident detector (zero paid API, classical; numpy + OpenCV only).

INFERENCE INPUTS (robot-side only): RGB image, depth image (metres; optional -> RGB-only fallback), camera intrinsics K
and cam_to_world T from FK on whitelisted proprioception (W09 E1d-B path) or the declared fixed-pose calibration, the
declared zone geometry (config) and the frozen parameter file. This module never imports the simulator, segmentation,
body ids, pixel counts, labels or any household / evaluator module (leakage tests: tests/test_a5_human_detector.py).

Mechanism (one sentence): a resident is a tall, unsaturated-bright (white/grey) blob whose back-projected 3D points
stand inside a declared zone volume; a zone counts as covered by a view when enough of its volume is inside the field
of view and not hidden behind something closer to the camera.

Per view and zone: score in [0, 1] (vertical extent of the best colour-gated 3D component / full height), pixel count,
3D centroid, in-FOV and unoccluded fractions of the zone volume. Per tick and zone (aggregate over views):
  detected               some view has score >= tau and n_px >= n_min, with confidence = calibrated precision
  not_detected_covered   no detection and some view sees >= kappa of the zone volume unoccluded
  unobserved             otherwise; sub_reason `fov` (zone mostly outside every view) or `occluded`
`absent` is never emitted: non-detection is not evidence of absence.
Frame convention: PyBullet camera, -Z forward, +Y up, +X right; pixel centres at u + 0.5 (kinder_rgbd.backproject).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

VALUES = ("detected", "not_detected_covered", "unobserved")


# ---------------------------------------------------------------------------------------------------------- geometry
def backproject(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Depth (H, W) -> world points (H, W, 3); identical math to kinder_rgbd.backproject."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    d = depth.astype(np.float64)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = -(v + 0.5 - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, -d, np.ones_like(d)], axis=-1)
    return (pc @ T.T)[..., :3]


def project(points: np.ndarray, K: np.ndarray, T: np.ndarray, hw: tuple[int, int]):
    """World points (N, 3) -> pixel (u, v) int arrays, camera depth (N,), in-front-and-in-image mask."""
    Tinv = np.linalg.inv(T)
    pc = (np.c_[points, np.ones(len(points))] @ Tinv.T)[:, :3]
    d = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[:, 0] / d + K[0, 2] - 0.5
        v = -K[1, 1] * pc[:, 1] / d + K[1, 2] - 0.5
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (d > 0.05) & (ui >= 0) & (ui < hw[1]) & (vi >= 0) & (vi < hw[0])
    return ui, vi, d, ok


def zone_samples(zone: dict, n_r: int = 4, n_a: int = 16, heights=(0.4, 0.7, 1.0, 1.3, 1.6)) -> np.ndarray:
    """Declared zone volume (vertical cylinder) as sample points."""
    pts = [[zone["x"], zone["y"], h] for h in heights]
    for i in range(1, n_r + 1):
        r = zone["r"] * i / n_r
        for k in range(n_a):
            a = 2 * math.pi * k / n_a
            for h in heights:
                pts.append([zone["x"] + r * math.cos(a), zone["y"] + r * math.sin(a), h])
    return np.asarray(pts)


def colour_gate(rgb: np.ndarray, p: dict) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] <= p["s_max"]) & (hsv[..., 2] >= p["v_min"])


# ---------------------------------------------------------------------------------------------------------- per view
def detect_view(rgb: np.ndarray, depth: np.ndarray | None, K: np.ndarray, T: np.ndarray, zones: dict, p: dict,
                bg_rgb: np.ndarray | None = None) -> dict:
    """One robot view -> per-zone features and visibility. `bg_rgb` is used only in the RGB-only fallback."""
    hw = rgb.shape[:2]
    if depth is None:
        return _detect_view_rgb(rgb, K, T, zones, p, bg_rgb)
    depth = depth.astype(np.float64)
    P = backproject(depth, K, T)
    valid = depth < p["max_range_m"]
    col = colour_gate(rgb, p)
    out = {}
    for name, z in zones.items():
        rxy = np.hypot(P[..., 0] - z["x"], P[..., 1] - z["y"])
        inside = valid & (rxy <= z["r"]) & (P[..., 2] >= p["h_lo"]) & (P[..., 2] <= p["h_hi"])
        cand = (inside & col).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        best = {"score": 0.0, "n_px": 0, "extent_m": 0.0, "bbox": None, "centroid_xy": None}
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < p["n_min_component"]:
                continue
            pts = P[lab == i]
            ext = float(np.percentile(pts[:, 2], 98) - np.percentile(pts[:, 2], 2))
            s = float(min(1.0, ext / p["full_height_m"]))
            if s > best["score"] or (s == best["score"] and stats[i, cv2.CC_STAT_AREA] > best["n_px"]):
                x, y, w, h = (int(v) for v in stats[i, :4])
                best = {"score": round(s, 4), "n_px": int(stats[i, cv2.CC_STAT_AREA]), "extent_m": round(ext, 3),
                        "bbox": [x, y, w, h], "centroid_xy": [round(float(np.median(pts[:, 0])), 3),
                                                              round(float(np.median(pts[:, 1])), 3)]}
        S = zone_samples(z)
        ui, vi, d, ok = project(S, K, T, hw)
        in_fov = float(ok.mean())
        vis = np.zeros(len(S), dtype=bool)
        vis[ok] = depth[vi[ok], ui[ok]] >= d[ok] - p["occl_margin_m"]
        out[name] = {**best, "in_fov_frac": round(in_fov, 4), "visible_frac": round(float(vis.mean()), 4)}
    return out


def _detect_view_rgb(rgb, K, T, zones, p, bg_rgb) -> dict:
    """RGB-only fallback (saved G1 frames: 320x180, no depth): background difference x colour gate inside the projected
    zone region; no 3D extent available, so score = blob height in pixels / projected zone height."""
    hw = rgb.shape[:2]
    if bg_rgb is None:
        raise ValueError("RGB-only fallback needs the declared empty-room background image for this pose and camera")
    diff = np.abs(rgb.astype(np.int16) - bg_rgb.astype(np.int16)).max(axis=-1) >= p["rgb_bg_diff"]
    col = colour_gate(rgb, p)
    out = {}
    for name, z in zones.items():
        S = zone_samples(z)
        ui, vi, d, ok = project(S, K, T, hw)
        region = np.zeros(hw, dtype=np.uint8)
        if ok.sum() >= 3:
            hull = cv2.convexHull(np.c_[ui[ok], vi[ok]].astype(np.int32))
            cv2.fillConvexPoly(region, hull, 1)
        cand = (diff & col & (region > 0)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        zh = max(1, int(vi[ok].max() - vi[ok].min())) if ok.any() else 1
        best = {"score": 0.0, "n_px": 0, "extent_m": None, "bbox": None, "centroid_xy": None}
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a < p["rgb_n_min_component"]:
                continue
            s = float(min(1.0, stats[i, cv2.CC_STAT_HEIGHT] / zh))
            if s > best["score"]:
                best = {"score": round(s, 4), "n_px": a, "extent_m": None,
                        "bbox": [int(v) for v in stats[i, :4]], "centroid_xy": None}
        out[name] = {**best, "in_fov_frac": round(float(ok.mean()), 4), "visible_frac": None}
    return out


# ---------------------------------------------------------------------------------------------------------- per tick
def confidence(score: float, p: dict) -> float:
    """Calibrated precision of `detected` for this score bin (from the calibration split)."""
    edges, prec = p["conf_bin_edges"], p["conf_bin_precision"]
    i = int(np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(prec) - 1))
    return prec[i]


def aggregate(view_results: list[dict], zones: dict, p: dict, rgb_only: bool = False) -> dict:
    """Per-zone value over all views of one observation tick."""
    tau, nmin = (p["rgb_tau"], p["rgb_n_min"]) if rgb_only else (p["tau"], p["n_min"])
    out = {}
    for name in zones:
        rs = [v[name] for v in view_results]
        hits = [r for r in rs if r["score"] >= tau and r["n_px"] >= nmin]
        if hits:
            b = max(hits, key=lambda r: (r["score"], r["n_px"]))
            out[name] = {"value": "detected", "confidence": None if rgb_only else confidence(b["score"], p),
                         "score": b["score"], "sub_reason": None}
            continue
        if rgb_only:
            cov = max(r["in_fov_frac"] for r in rs) >= p["rgb_kappa_fov"]
            out[name] = {"value": "not_detected_covered" if cov else "unobserved", "confidence": None,
                         "score": max(r["score"] for r in rs), "sub_reason": None if cov else "fov"}
            continue
        vis = max(r["visible_frac"] for r in rs)
        fov = max(r["in_fov_frac"] for r in rs)
        if vis >= p["kappa"]:
            out[name] = {"value": "not_detected_covered", "confidence": None,
                         "score": max(r["score"] for r in rs), "sub_reason": None}
        else:
            out[name] = {"value": "unobserved", "confidence": None, "score": max(r["score"] for r in rs),
                         "sub_reason": "fov" if fov < p["kappa"] else "occluded"}
    return out


def declared_zones(zone_poses: dict, radius_m: float, names=("DESK", "SHELF_SIDE")) -> dict:
    """Declared zone volumes from the config zone poses (AWAY is declared off-camera and has no volume here)."""
    return {n: {"x": float(zone_poses[n][0]), "y": float(zone_poses[n][1]), "r": float(radius_m)} for n in names}
