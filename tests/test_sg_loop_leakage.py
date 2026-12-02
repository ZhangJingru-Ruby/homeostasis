"""Static leakage tests for the W11 sensor-grounded loop paths (no simulator needed).
The object channel (sg_objects.SGFullObserver) and the reconstructed planning input (loop_recon.plan_obs) must not read
simulator truth: no TruthAccess, no segmentation/pixel counts, no true placements, no simulator body ids."""

import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in ("a5", "a4", "recon", "g1"):
    sys.path.insert(0, str(REPO / "experiments" / "w11" / p))

import loop_recon  # noqa: E402
import sg_objects  # noqa: E402

FORBIDDEN = ("truth", "placement_of", "_eval_masks", "segmentation=True", "pixels", "getBasePositionAndOrientation",
             "human_zone")


def _src(obj):
    return inspect.getsource(obj)


def test_object_channel_reads_no_truth():
    src = _src(sg_objects.SGFullObserver.observe)
    # the parent vf object dict is kept ONLY as an eval-side diagnostic and then overwritten
    assert 'entry["_diag"]["vf_objects_for_eval_only"] = entry["objects"]' in src
    assert 'entry["objects"] = objs' in src
    body = src.split('entry["_diag"]["vf_objects_for_eval_only"] = entry["objects"]')[1]
    for tok in FORBIDDEN:
        assert tok not in body, tok


def test_region_uses_declared_geometry_only():
    src = _src(sg_objects.region)
    for tok in FORBIDDEN:
        assert tok not in src, tok
    assert "desk_floor_xy" in src and "board_top" in src and "shelf_xy" in src


def test_plan_obs_overwrites_every_cube_pose_field_from_perception():
    src = _src(loop_recon.plan_obs)
    for tok in FORBIDDEN:
        assert tok not in src, tok
    for f in ("pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"):
        assert f'"{f}"' in src


def test_capture_renders_without_segmentation():
    assert "segmentation=False" in _src(loop_recon.capture)
