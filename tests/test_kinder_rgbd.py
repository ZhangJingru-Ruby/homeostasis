"""W09 P0-b RGB-D adapter tests (spec 2026-11-17 p0-unblock, task 5)."""

import dataclasses
import inspect

import numpy as np
import pytest

from homeostasis.adapters import kinder_rgbd
from homeostasis.adapters.kinder_rgbd import (
    FAR_M, NEAR_M, RGBDFrame, backproject, linearize_depth,
)

ENV_ID = "kinder/KinematicShelf3D-o1-v0"


def test_linearize_depth_endpoints_and_monotonic():
    z = np.linspace(0.0, 1.0, 101)
    d = linearize_depth(z)
    assert d[0] == pytest.approx(NEAR_M)
    assert d[-1] == pytest.approx(FAR_M, rel=1e-4)
    assert np.all(np.diff(d) > 0)


def test_backproject_roundtrip_identity_pose():
    K = np.array([[400.0, 0, 320.0], [0, 400.0, 180.0], [0, 0, 1]])
    depth = np.full((360, 640), 2.0, dtype=np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[100, 500] = True
    (pt,) = backproject(depth, K, np.eye(4), mask)
    # -Z forward, +Y up, +X right: pixel right of / above center -> +x / +y
    assert pt[2] == pytest.approx(-2.0)
    assert pt[0] == pytest.approx((500.5 - 320.0) / 400.0 * 2.0)
    assert pt[1] == pytest.approx(-(100.5 - 180.0) / 400.0 * 2.0)


def test_estimator_frame_has_no_oracle_fields():
    names = {f.name for f in dataclasses.fields(RGBDFrame)}
    assert names == {"camera_id", "rgb", "depth_m", "intrinsics", "cam_to_world",
                     "depth_source", "pose_source", "frame_convention"}
    src = inspect.getsource(kinder_rgbd.acquire_rgbd_frames)
    for forbidden in ("_cubes", "_shelf_id", "segmentation=True", "get_pose"):
        assert forbidden not in src


def test_acquire_rgbd_frames_seed0():
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics

    adapter, kin = KinderEnvironmentAdapter(ENV_ID), PinnedRobotKinematics()
    try:
        adapter.reset(0)
        frames = kinder_rgbd.acquire_rgbd_frames(adapter, kin)
        inner = adapter.env.unwrapped._object_centric_env
        refs = {"base": inner.render_base_camera(), "wrist": inner.render_ee_camera()}
        calib = {c.camera_id: c for c in kin.camera_calibration(adapter.robot_state)}
        assert set(frames) == {"base", "wrist"}
        for name, f in frames.items():
            assert f.rgb.shape == (360, 640, 3) and f.rgb.dtype == np.uint8
            assert f.depth_m.shape == (360, 640) and f.depth_m.dtype == np.float32
            assert np.isfinite(f.depth_m).all() and f.depth_m.min() >= NEAR_M * 0.999
            assert np.array_equal(f.rgb, refs[name])
            fx, fy, cx, cy = calib[name].intrinsics_fx_fy_cx_cy_px
            assert np.allclose(f.intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            assert np.allclose(f.cam_to_world[:3, 3], calib[name].cam_to_world_position_m)
    finally:
        kin.close()
        adapter.close()
