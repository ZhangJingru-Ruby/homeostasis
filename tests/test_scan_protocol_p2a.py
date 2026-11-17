"""W09 P2a tests: generalised scan protocol, P1 reproducibility, coverage geometry
(spec 2026-11-17 p2a-blindring, A4)."""

import hashlib
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

from homeostasis.adapters.kinder_proprioception import SimulatedProprioception
from homeostasis.perception import coverage, scan

ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator_", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_")
# sha256 of the 72x11 float32 action array of ScanProtocol() recorded with the
# pre-P2a scan.py (commit 19dd01e) and the FakeAdapter below.
P1_ACTIONS_SHA256 = "2f204f51ae4837d9677b9109f1803be73d414ea3b2761e0f37ace9a4e14262d0"


class FakeAdapter:
    """Integrates commanded deltas; records actions. No simulator."""

    def __init__(self):
        self.env = SimpleNamespace(action_space=SimpleNamespace(shape=(11,)))
        self.yaw = 0.0
        self.joints = [0.0, -0.35, -math.pi, -2.5, 0.0, -0.87, math.pi / 2]
        self.actions = []
        self._sync()

    def _sync(self):
        wrapped = (self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.robot_state = SimulatedProprioception(0.0, 0.0, wrapped, tuple(self.joints))

    def step_robot(self, action):
        self.actions.append(np.array(action, copy=True))
        self.yaw += float(action[2])
        for i in range(7):
            self.joints[i] += float(action[-8 + i])
        self._sync()


@pytest.fixture
def fake_scan(monkeypatch):
    monkeypatch.setattr(scan, "acquire_rgbd_frames", lambda ad, kin: {"base": None, "wrist": None})
    monkeypatch.setattr(scan, "robot_self_mask", lambda kin, st, f: None)

    def run(protocol):
        ad = FakeAdapter()
        bundle = scan.run_active_scan(ad, None, protocol)
        return ad, bundle
    return run


def test_p1_action_sequence_bit_identical(fake_scan):
    ad, bundle = fake_scan(scan.ScanProtocol())
    A = np.array(ad.actions)
    assert A.shape == (72, 11) and A.dtype == np.float32
    assert hashlib.sha256(A.tobytes()).hexdigest() == P1_ACTIONS_SHA256
    assert [(v.phase, v.checkpoint, v.env_step) for v in bundle.views][15:17] == [
        ("S1_base_sweep", 15, 30), ("S2_wrist_lookup", 0, 40)]
    assert list(bundle.controls) == ["S1_commanded_yaw_rad", "S1_achieved_yaw_rad",
                                     "S2_commanded_yaw_rad", "S2_achieved_yaw_rad",
                                     "wrist_commanded_raise_rad", "wrist_achieved_raise_rad",
                                     "env_steps"]
    assert bundle.controls["env_steps"] == 72


@pytest.mark.parametrize("protocol", list(scan.PROTOCOLS.values()), ids=list(scan.PROTOCOLS))
def test_planned_views_match_execution(fake_scan, protocol):
    ad, bundle = fake_scan(protocol)
    plan = scan.planned_views(protocol)
    assert [(v.phase, v.checkpoint, v.env_step) for v in bundle.views] == [
        (p["phase"], p["checkpoint"], p["env_step"]) for p in plan]
    assert bundle.controls["env_steps"] == scan.planned_env_steps(protocol) == len(ad.actions)
    for v, p in zip(bundle.views, plan):  # commanded yaw / wrist level reached at capture
        dyaw = (v.proprioception.base_yaw_rad - p["yaw_cmd_rad"] + math.pi) % (2 * math.pi) - math.pi
        assert abs(dyaw) < 1e-4
        raised = v.proprioception.arm_joints_rad[protocol.wrist_joint_index] - (-0.87)
        assert raised == pytest.approx(p["wrist_raise_steps"] * protocol.wrist_raise_step_rad, abs=1e-5)


@pytest.mark.parametrize("protocol", list(scan.PROTOCOLS.values()), ids=list(scan.PROTOCOLS))
def test_protocol_sweeps_within_limits(protocol):
    for sw in protocol.sweep_plan():
        assert sw.checkpoints * sw.yaw_per_checkpoint_rad == pytest.approx(2 * math.pi)
        assert sw.yaw_per_checkpoint_rad / sw.substeps <= scan.MAX_ACTION_MAG
    assert protocol.wrist_raise_step_rad <= scan.MAX_ACTION_MAG
    # total raise (=> final S2 wrist pose) is P1's 8 x 0.15 rad
    assert sum(sw.wrist_raise_steps for sw in protocol.sweep_plan()) == 8
    assert protocol.sweep_plan()[-1].phase == "S2_wrist_lookup"


def test_d6r2_capture_poses_superset_of_p1():
    """Rule-v2 choice must not drop any P1 capture pose (the v1 choice dropped the
    S1 wrist level-0 views and lost the near-robot ring)."""
    def poses(proto):
        return {(v["wrist_raise_steps"], round(v["yaw_cmd_rad"] % (2 * math.pi), 6))
                for v in scan.planned_views(proto)}
    p1, d6r2 = poses(scan.PROTOCOLS["W09-P1-D6r"]), poses(scan.PROTOCOLS["W09-P2-D6r2"])
    assert p1 < d6r2
    assert scan.planned_env_steps(scan.PROTOCOLS["W09-P2-D6r2"]) == 104
    assert len(scan.planned_views(scan.PROTOCOLS["W09-P2-D6r2"])) == 48


def test_full_sweep_min_substeps():
    assert scan.full_sweep("x", 0, 16).substeps == 2
    assert scan.full_sweep("x", 0, 32).substeps == 1
    assert scan.full_sweep("x", 0, 8).substeps == 4
    assert scan.full_sweep("x", 0, 12).substeps == 3


def test_coverage_module_has_no_oracle_access():
    src = inspect.getsource(coverage)
    for token in ORACLE_TOKENS:
        assert token not in src, token


def _down_camera(height: float, f: float = 800.0, w: int = 400, h: int = 320):
    """Camera at (0,0,height) looking straight down (-Z_cam = -Z_world), +Y_cam = +Y_world."""
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    T = np.eye(4)
    T[2, 3] = height
    return K, T, (h, w)


def test_box_visible_pixels_top_face_area():
    K, T, (h, w) = _down_camera(2.0)
    floor = np.full((h, w), 2.0, np.float32)
    half = (0.05, 0.025, 0.025)
    n = coverage.box_visible_pixels(floor, K, T, np.array([[0.0, 0.0, 0.025]]), [0.0], half)[0]
    d = 2.0 - 0.05  # depth of the top face
    expected = (2 * half[0] * K[0, 0] / d) * (2 * half[1] * K[1, 1] / d)
    assert abs(n - expected) / expected < 0.1
    # yaw by pi/2 swaps the footprint but keeps the area
    n90 = coverage.box_visible_pixels(floor, K, T, np.array([[0.0, 0.0, 0.025]]), [math.pi / 2], half)[0]
    assert abs(n90 - n) / n < 0.1


def test_box_visible_pixels_occlusion_and_out_of_frame():
    K, T, (h, w) = _down_camera(2.0)
    c = np.array([[0.0, 0.0, 0.025], [5.0, 0.0, 0.025]])  # second box far outside the frustum
    occluder = np.full((h, w), 2.0, np.float32)
    occluder[:, : w // 2] = 1.0  # e.g. robot body in front of the left image half
    full = coverage.box_visible_pixels(np.full((h, w), 2.0, np.float32), K, T, c, [0.0, 0.0],
                                       (0.05, 0.025, 0.025))
    part = coverage.box_visible_pixels(occluder, K, T, c, [0.0, 0.0], (0.05, 0.025, 0.025))
    assert full[1] == 0 and part[1] == 0
    assert abs(part[0] - full[0] / 2) <= 0.1 * full[0]
    near_only = coverage.box_visible_pixels(np.full((h, w), 2.0, np.float32), K, T, c[:1], [0.0],
                                            (0.05, 0.025, 0.025), min_depth_m=2.5)
    assert near_only[0] == 0


def test_floor_grid_and_radial_profile():
    grid = coverage.FloorGrid(cell_m=0.02, half_extent_m=3.5)
    ang = np.linspace(0, 2 * np.pi, 20000)
    ring = np.column_stack([1.5 * np.cos(ang), 1.5 * np.sin(ang), np.zeros_like(ang)])
    high = ring + [0, 0, 0.5]  # not floor
    obs = grid.cells_hit(np.concatenate([ring, high]))
    prof = {p["r_lo"]: p["observed_frac"] for p in coverage.radial_profile(obs, grid)}
    assert prof[1.4] > 0 and prof[1.0] == 0 and prof[2.0] == 0
    assert coverage.spawn_grid(-1, 1, 0.05).shape == (41 * 41, 2)
