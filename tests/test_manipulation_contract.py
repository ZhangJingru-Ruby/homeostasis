"""MC-v1 manipulation contract (W09 final sprint, Phase A): pure classification + real KinDER geometry."""

import math

import numpy as np
import pytest

from homeostasis.eval.manipulation_contract import (
    CONTRACT_VERSION, GAP_WINDOW_MM, ContractTracker, classify, footprint_local, support_margin_mm)


def rec(gap=0.4, margin=40.0, released=True, grasped=True, reverts=0, pen=0.0, minz=50.0, first_open=True,
        early=False, top3=-150.0, steps=200, budget=500):
    g = {"bottom_minus_board2_top_mm": gap, "top_minus_board3_bottom_mm": top3, "center_shelf_frame_mm": [0, 0],
         "center_z_m": 0.6, "support_margin_mm": margin}
    return {"final": g, "at_first_open": dict(g) if first_open else None, "penetration": {"max_penetration_mm": pen},
            "min_arm_aabb_z_mm": minz, "grasped": grasped, "released": released, "released_before_first_open": early,
            "n_reverts_manip": reverts, "official_env_success": released, "steps": steps, "step_budget": budget}


def test_valid_placement_is_strict_clean():
    c = classify(rec())
    assert c["strict_clean"] and c["on_target_layer"] and c["carry_success"] and c["failure_category"] == "strict_clean"


@pytest.mark.parametrize("kw,cat", [
    (dict(gap=5.2), "released_off_target"),                 # above the 5 mm window
    (dict(gap=-0.6), "released_below_top"),                 # cube bottom below the board top beyond float tolerance
    (dict(margin=-1.3), "released_off_target"),             # E1 y-50 seed 0: center 1.3 mm past the front edge
    (dict(reverts=2), "collision_reverted"),                # E1 z-3: KinDER reverted the colliding steps
    (dict(pen=0.8), "penetration"),
    (dict(minz=-12.0), "floor_penetration_proxy"),
    (dict(released=False), "release_refused"),
    (dict(released=False, first_open=False), "never_attempted_release"),
    (dict(grasped=False, released=False, first_open=False), "no_grasp"),
    (dict(steps=600), "step_budget"),
])
def test_invalid_placements(kw, cat):
    c = classify(rec(**kw))
    assert not c["strict_clean"] and c["failure_category"] == cat


def test_window_bounds_inclusive_and_frozen():
    assert GAP_WINDOW_MM == (-0.5, 5.0) and CONTRACT_VERSION == "MC-v1"
    assert classify(rec(gap=5.0))["strict_clean"] and classify(rec(gap=-0.5))["strict_clean"]


def test_carry_requires_cube_inside_layer_at_first_open():
    assert not classify(rec(top3=2.0))["carry_success"]        # cube pokes into board 3
    assert not classify(rec(early=True))["carry_success"]      # released before trying to place


def test_footprint_rotation():
    lx, ly = footprint_local((1.0, 2.1), (1.0, 2.0), math.pi / 2)   # +y world = -x shelf frame at yaw 90 deg
    assert abs(lx - 0.1) < 1e-12 and abs(ly) < 1e-12
    assert support_margin_mm((0.0, 0.127), 0.60198, 0.254) == pytest.approx(0.0, abs=1e-9)


@pytest.fixture(scope="module")
def inner():
    import kinder
    kinder.register_all_environments()
    env = kinder.make("kinder/KinematicShelf3D-o1-v0", render_mode="rgb_array")
    env.reset(seed=0)
    yield env.unwrapped._object_centric_env
    env.close()


def _put_cube(inner, xyz):
    from pybullet_helpers.geometry import Pose, set_pose
    set_pose(inner._cubes["cube0"], Pose(tuple(xyz), (0, 0, 0, 1)), inner.physics_client_id)


def test_real_geometry_board2(inner):
    t = ContractTracker(inner)
    sx, sy, _ = inner.config.shelf_pose.position
    hz = inner.config.block_half_extents[2]
    _put_cube(inner, (sx, sy, t.board_top + hz + 0.002))           # 2 mm above board 2, centered
    g = t.cube_geom()
    assert g["bottom_minus_board2_top_mm"] == pytest.approx(2.0, abs=0.05)
    assert g["support_margin_mm"] == pytest.approx(inner.config.shelf_depth / 2 * 1000, abs=0.1)
    assert t.penetration()["max_penetration_mm"] == 0.0
    _put_cube(inner, (sx, sy, t.board_top + hz - 0.003))           # 3 mm into board 2
    assert t.penetration()["max_penetration_mm"] == pytest.approx(3.0, abs=0.1)
    _put_cube(inner, (sx, sy - 0.16, t.board_top + hz))            # in front of the board (front-face release)
    assert t.cube_geom()["support_margin_mm"] < 0
    top = t.above_bottom + inner.config.shelf_height                # top board (link 3) is NOT the target
    _put_cube(inner, (sx, sy, top + hz + 0.001))
    assert t.cube_geom()["bottom_minus_board2_top_mm"] > 200
