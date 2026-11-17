"""W09 P1 tests: scan/fusion/H5 boundary and conventions (spec 2026-11-17 p1-scan-fusion, task 8)."""

import dataclasses
import inspect

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from homeostasis.adapters import tiptop_h5
from homeostasis.adapters.kinder_rgbd import RGBDFrame, backproject
from homeostasis.perception import fusion, scan

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator_", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_")


@pytest.mark.parametrize("module", [scan, fusion, tiptop_h5])
def test_estimator_modules_have_no_oracle_access(module):
    src = inspect.getsource(module)
    for token in ORACLE_TOKENS:
        assert token not in src, (module.__name__, token)


def test_scan_types_have_no_oracle_fields():
    view_fields = {f.name for f in dataclasses.fields(scan.ScanView)}
    assert view_fields == {"index", "phase", "checkpoint", "env_step", "proprioception",
                           "frames", "self_masks"}
    assert {f.name for f in dataclasses.fields(scan.ScanBundle)} == {"protocol", "views", "controls"}


def test_protocol_actions_within_kinder_limits():
    p = scan.ScanProtocol()
    assert p.yaw_per_checkpoint_rad / p.substeps <= 0.2
    assert p.wrist_raise_step_rad <= 0.2
    assert p.base_checkpoints * p.yaw_per_checkpoint_rad == pytest.approx(2 * np.pi)
    assert p.wrist_checkpoints * p.yaw_per_checkpoint_rad == pytest.approx(2 * np.pi)


def _synthetic_frame(rng) -> RGBDFrame:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rng.uniform(-np.pi, np.pi, 3)).as_matrix()
    T[:3, 3] = rng.uniform(-2, 2, 3)
    K = np.array([[367.0, 0, 320.0], [0, 367.0, 180.0], [0, 0, 1]])
    return RGBDFrame(camera_id="wrist", rgb=rng.integers(0, 255, (360, 640, 3), dtype=np.uint8),
                     depth_m=rng.uniform(0.3, 4.0, (360, 640)).astype(np.float32),
                     intrinsics=K, cam_to_world=T)


def test_h5_roundtrip_and_tiptop_convention(tmp_path):
    frame = _synthetic_frame(np.random.default_rng(0))
    path = tmp_path / "v.h5"
    tiptop_h5.write_view_h5(path, frame, np.arange(7) * 0.1)
    back = tiptop_h5.read_view_h5(path)
    assert np.array_equal(back["rgb"], frame.rgb)
    assert np.array_equal(back["depth_m"], frame.depth_m)
    assert np.allclose(back["cam_to_world"], frame.cam_to_world, atol=1e-6)
    assert np.allclose(back["intrinsics"], frame.intrinsics)
    # Replicate TiPToP depth_to_xyz (OpenCV, pixel index) + pose WITHOUT its loader offset.
    fields = tiptop_h5.to_tiptop_fields(frame, np.zeros(7))
    K, d = fields["intrinsic_matrix"].astype(np.float64), fields["depth"].astype(np.float64)
    v, u = np.mgrid[0:360, 0:640]
    xyz = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1).reshape(-1, 3)
    w, x, y, z = fields["quat_w_ros"]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    tip = xyz @ R.T + fields["pos_w"]
    ours = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world)
    assert np.abs(tip - ours).max() < 1e-4


def test_voxelize_plane():
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(0, 1, 5000), rng.uniform(0, 1, 5000),
                           np.full(5000, 0.505)]).astype(np.float32)
    cols = rng.integers(0, 255, (5000, 3), dtype=np.uint8)
    mean_pts, mean_col, counts, inverse = fusion.voxelize(pts, cols, 0.01)
    assert counts.sum() == 5000 and len(inverse) == 5000
    assert np.allclose(mean_pts[:, 2], 0.505, atol=1e-6)
    assert mean_col.dtype == np.uint8


def test_self_mask_seed0_home_pose():
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import acquire_rgbd_frames, robot_self_mask

    adapter, kin = KinderEnvironmentAdapter(ENV_ID), PinnedRobotKinematics()
    try:
        adapter.reset(0)
        frames = acquire_rgbd_frames(adapter, kin)
        masks = {c: robot_self_mask(kin, adapter.robot_state, f) for c, f in frames.items()}
        assert masks["base"].sum() == 0  # base camera never sees the robot (P1 seed 0)
        assert masks["wrist"].sum() > 10_000  # wrist camera sees gripper/arm at home pose
    finally:
        kin.close()
        adapter.close()
