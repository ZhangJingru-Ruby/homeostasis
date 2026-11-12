"""E2 real-file data-flow and leakage checks."""

from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pytest

from homeostasis.perception.e1db_scan import load_e1db_scan
from homeostasis.perception.e2_rgb import estimate_scene


E1DB = (Path(__file__).resolve().parents[3] / "weeks" /
        "W08_2026-11-16_from-privileged-state-to-robot-perception" /
        "experiments" / "E1dB" / "manifest.json")


def _manifest_copy(tmp_path: Path) -> tuple[dict, Path]:
    source = json.loads(E1DB.read_text())
    for record in source["records"]:
        for branch in ("yaw_scan", "wrist_scan"):
            for checkpoint in record[branch]:
                for camera in ("base", "wrist"):
                    name = checkpoint["cameras"][camera]["rgb"]["path"]
                    if not (tmp_path / name).exists():
                        (tmp_path / name).symlink_to(E1DB.parent / name)
    return source, tmp_path / "manifest.json"


def test_full_real_scan_only_whitelisted_inputs_and_separate_resets() -> None:
    scan = load_e1db_scan(E1DB, 0)
    assert len(scan.yaw_scan) == 8 and len(scan.wrist_scan) == 10
    assert scan.acquisition_note == "separate_resets_same_static_scene_offline_only"
    assert [x.checkpoint_index for x in scan.yaw_scan] == list(range(8))
    assert [x.checkpoint_index for x in scan.wrist_scan] == list(range(10))
    assert set(f.name for f in fields(scan.yaw_scan[0])) == {
        "seed", "phase", "checkpoint_index", "robot_state", "geometry_priors", "frames"}
    assert all(set(frame.camera_id for frame in checkpoint.frames) == {"base", "wrist"}
               for checkpoint in scan.all_checkpoints())
    assert all(frame.rgb_shape_hwc == (360, 640, 3) and len(frame.rgb_uint8) == 360 * 640 * 3
               for checkpoint in scan.all_checkpoints() for frame in checkpoint.frames)
    result = estimate_scene(scan)
    assert result.scene.objects[0].position_m is not None
    assert result.scene.objects[0].orientation_quat is None
    assert result.scene.placement_surfaces[0].is_unknown
    assert result.scene.placement_surfaces[0].center_m is None


def test_oracle_and_overview_mutations_cannot_change_inference(tmp_path: Path) -> None:
    source, path = _manifest_copy(tmp_path)
    path.write_text(json.dumps(source))
    baseline = load_e1db_scan(path, 0)
    estimate = estimate_scene(baseline)
    for checkpoint in source["records"][0]["yaw_scan"] + source["records"][0]["wrist_scan"]:
        checkpoint["offline_evaluator"] = {
            "target_geometry": {"cube0": {"position_m": [999, 999, 999]},
                                "shelf": {"position_m": [-999, -999, -999]}},
            "base": {"visible_instance_masks": "POISON", "best_view": True},
            "wrist": {"visible_instance_masks": "POISON"},
            "overview_rgb": "forbidden.png",
        }
        checkpoint["overview"] = "forbidden.png"
    source["offline_evaluator"] = "POISON"
    path.write_text(json.dumps(source))
    changed = load_e1db_scan(path, 0)
    assert changed == baseline
    changed_estimate = estimate_scene(changed)
    np.testing.assert_array_equal(changed_estimate.scene.objects[0].position_m,
                                  estimate.scene.objects[0].position_m)
    assert changed_estimate.cube_detection == estimate.cube_detection
    assert changed_estimate.shelf_detection == estimate.shelf_detection


def test_camera_pose_and_non_rgb_path_cannot_be_hidden_priors(tmp_path: Path) -> None:
    source, path = _manifest_copy(tmp_path)
    source["records"][0]["yaw_scan"][0]["cameras"]["base"]["calibration"][
        "cam_to_world_position_m"] = [9, 9, 9]
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="robot-only FK"):
        load_e1db_scan(path, 0)
    source, path = _manifest_copy(tmp_path)
    source["records"][0]["yaw_scan"][0]["cameras"]["base"]["rgb"]["path"] = "overview_seed0.png"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="RGB path"):
        load_e1db_scan(path, 0)


def test_rgb_hash_failure_and_incomplete_scan_fail_closed(tmp_path: Path) -> None:
    source, path = _manifest_copy(tmp_path)
    source["records"][0]["yaw_scan"][0]["cameras"]["base"]["rgb"]["sha256"] = "0" * 64
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="RGB hash mismatch"):
        load_e1db_scan(path, 0)
    source, path = _manifest_copy(tmp_path)
    source["records"][0]["wrist_scan"].pop()
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="incomplete fixed scan"):
        load_e1db_scan(path, 0)
