"""W11 A5: leakage and mechanism tests for the proxy-specific resident detector (no simulator needed)."""

from __future__ import annotations

import ast
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

A5 = Path(__file__).resolve().parents[1] / "experiments" / "w11" / "a5"
sys.path.insert(0, str(A5))
import human_detector as hd  # noqa: E402

ALLOWED_IMPORTS = {"__future__", "math", "cv2", "numpy"}
FORBIDDEN = ("seg", "segmentation", "body", "bodies", "TruthAccess", "truth", "pybullet", "true_zone", "proxy_mask",
             "label", "labels", "evaluator", "household", "inner", "_cubes", "proxy_px", "human_zone")


def _code_names(src: str) -> set[str]:
    """Identifiers, attributes, imported names and non-docstring string constants of a module."""
    tree = ast.parse(src)
    doc_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(
                node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            doc_nodes.add(id(node.body[0].value))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
            out.add(node.value)
    return out


def test_detector_import_graph_is_sensor_only():
    tree = ast.parse(Path(hd.__file__).read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= ALLOWED_IMPORTS, mods


def test_detector_code_has_no_privileged_tokens():
    names = _code_names(Path(hd.__file__).read_text())
    hits = {t for t in FORBIDDEN for n in names if t == n or (len(t) > 4 and t in n)}
    assert not hits, hits


def test_detect_view_inputs_are_robot_side_only():
    assert list(inspect.signature(hd.detect_view).parameters) == ["rgb", "depth", "K", "T", "zones", "p", "bg_rgb"]


def test_saved_frames_carry_no_segmentation():
    data = Path(__file__).resolve().parents[3] / "weeks" / "W11_2026-12-07_closing-the-human-loop" / "experiments" \
        / "A5" / "data"
    files = sorted(data.glob("seed*/*.npz"))[:50]
    if not files:
        pytest.skip("A5 frame set not rendered on this machine")
    for f in files:
        assert set(np.load(f).files) == {"rgb", "depth", "K", "T", "camera", "pose"}, f


# ------------------------------------------------------------------ synthetic mechanism tests (no simulator)
P = {"s_max": 40, "v_min": 150, "h_lo": 0.25, "h_hi": 1.9, "full_height_m": 1.62, "max_range_m": 8.0,
     "occl_margin_m": 0.15, "n_min_component": 50, "tau": 0.5, "n_min": 200, "kappa": 0.3,
     "conf_bin_edges": [0.5, 0.85], "conf_bin_precision": [0.8, 0.95]}
ZONES = {"Z": {"x": 3.0, "y": 0.0, "r": 0.5}}


def _camera(h=120, w=160, f=120.0):
    """Camera at (0, 0, 1) looking along +x (PyBullet convention: -Z forward, +Y up)."""
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)  # cam x -> world -y, cam y -> world z, cam -z -> +x
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0, 0, 1.0]
    return K, T, (h, w)


def _render(objs, K, T, hw, floor=True):
    """Ray-cast vertical boxes (x0, x1, y0, y1, z0, z1, rgb) + floor; returns rgb, depth (camera z)."""
    h, w = hw
    v, u = np.mgrid[0:h, 0:w]
    dc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], -(v + 0.5 - K[1, 2]) / K[1, 1], -np.ones_like(u, float)], -1)
    dw = dc @ T[:3, :3].T
    o = T[:3, 3]
    tbest = np.full(hw, 50.0)
    rgb = np.full(hw + (3,), 90, np.uint8)
    if floor:
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = -o[2] / dw[..., 2]
        ok = (tf > 0) & (tf < tbest)
        tbest[ok] = tf[ok]
        rgb[ok] = (150, 110, 60)
    for (x0, x1, y0, y1, z0, z1, col) in objs:
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = np.stack([(x0 - o[0]) / dw[..., 0], (y0 - o[1]) / dw[..., 1], (z0 - o[2]) / dw[..., 2]], -1)
            t1 = np.stack([(x1 - o[0]) / dw[..., 0], (y1 - o[1]) / dw[..., 1], (z1 - o[2]) / dw[..., 2]], -1)
        tn = np.nanmax(np.minimum(t0, t1), -1)
        tx = np.nanmin(np.maximum(t0, t1), -1)
        ok = (tx >= tn) & (tn > 0) & (tn < tbest)
        tbest[ok] = tn[ok]
        rgb[ok] = col
    depth = tbest * 1.0  # |dc_z| = 1 -> camera-z distance equals t
    return rgb, depth.astype(np.float32)


def test_backproject_project_roundtrip():
    K, T, hw = _camera()
    depth = np.full(hw, 4.0, np.float32)
    P3 = hd.backproject(depth, K, T)
    ui, vi, d, ok = hd.project(P3.reshape(-1, 3), K, T, hw)
    v, u = np.mgrid[0:hw[0], 0:hw[1]]
    assert ok.all() and np.array_equal(ui, u.ravel()) and np.array_equal(vi, v.ravel())
    assert np.allclose(d, 4.0)


def test_tall_white_blob_in_zone_is_detected_with_zone():
    K, T, hw = _camera()
    rgb, depth = _render([(2.9, 3.1, -0.2, 0.2, 0.0, 1.62, (225, 225, 225))], K, T, hw)
    r = hd.aggregate([hd.detect_view(rgb, depth, K, T, ZONES, P)], ZONES, P)
    assert r["Z"]["value"] == "detected" and r["Z"]["confidence"] in P["conf_bin_precision"]


def test_empty_visible_zone_is_not_detected_covered_never_absent():
    K, T, hw = _camera()
    rgb, depth = _render([], K, T, hw)
    r = hd.aggregate([hd.detect_view(rgb, depth, K, T, ZONES, P)], ZONES, P)
    assert r["Z"]["value"] == "not_detected_covered"
    assert all(v["value"] in hd.VALUES for v in r.values())


def test_wall_in_front_makes_zone_unobserved_occluded_even_with_resident_behind():
    K, T, hw = _camera()
    wall = (1.5, 1.6, -3.0, 3.0, 0.0, 3.0, (120, 80, 50))
    person = (2.9, 3.1, -0.2, 0.2, 0.0, 1.62, (225, 225, 225))
    rgb, depth = _render([wall, person], K, T, hw)
    r = hd.aggregate([hd.detect_view(rgb, depth, K, T, ZONES, P)], ZONES, P)
    assert r["Z"] == {"value": "unobserved", "confidence": None, "score": 0.0, "sub_reason": "occluded"}


def test_zone_outside_fov_is_unobserved_fov():
    K, T, hw = _camera()
    zones = {"B": {"x": -3.0, "y": 0.0, "r": 0.5}}
    rgb, depth = _render([], K, T, hw)
    r = hd.aggregate([hd.detect_view(rgb, depth, K, T, zones, P)], zones, P)
    assert r["B"]["value"] == "unobserved" and r["B"]["sub_reason"] == "fov"


def test_saturated_or_short_objects_are_not_residents():
    K, T, hw = _camera()
    red_tall = (2.9, 3.1, -0.2, 0.2, 0.0, 1.62, (200, 30, 30))
    white_short = (2.9, 3.1, -0.2, 0.2, 0.0, 0.3, (225, 225, 225))
    for obj in (red_tall, white_short):
        rgb, depth = _render([obj], K, T, hw)
        r = hd.aggregate([hd.detect_view(rgb, depth, K, T, ZONES, P)], ZONES, P)
        assert r["Z"]["value"] != "detected", obj


def test_confidence_bins():
    assert hd.confidence(0.6, P) == 0.8 and hd.confidence(0.9, P) == 0.95
    assert math.isclose(hd.confidence(0.5, P), 0.8)
