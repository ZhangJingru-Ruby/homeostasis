"""Evaluator-only E2 scoring and real-RGB overlays.

This script loads oracle labels only after ``estimate_scene`` returns. It does
not select frames, alter estimates, or supply labels to the RGB estimator.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from homeostasis.perception.e1db_scan import load_e1db_scan
from homeostasis.perception.e2_rgb import estimate_scene, ESTIMATOR_ID, GROUND_PRIOR


def oracle_for_seed(manifest_path: Path, seed: int) -> dict:
    """Evaluator-only oracle path; call after inference is finalized."""
    raw = json.loads(manifest_path.read_text())
    records = [record for record in raw["records"] if record["seed"] == seed]
    if len(records) != 1:
        raise ValueError("expected exactly one evaluator seed")
    return records[0]


def find_checkpoint(record: dict, phase: str, index: int) -> dict:
    matches = [x for x in record[f"{phase}_scan"] if x["checkpoint_index"] == index]
    if len(matches) != 1:
        raise ValueError("evaluator checkpoint alignment failure")
    return matches[0]


def project(calibration: dict, point: np.ndarray) -> tuple[float, float] | None:
    fx, fy, cx, cy = calibration["intrinsics_fx_fy_cx_cy_px"]
    origin = np.asarray(calibration["cam_to_world_position_m"])
    local = Rotation.from_quat(calibration["cam_to_world_quaternion_xyzw"]).inv().apply(point - origin)
    if local[2] >= -0.1:
        return None
    return (float(cx - fx * local[0] / local[2]),
            float(cy + fy * local[1] / local[2]))


def _cross(draw: ImageDraw.ImageDraw, uv: tuple[float, float] | None, color: str) -> None:
    if uv is None:
        return
    x, y = uv
    draw.line((x-7, y, x+7, y), fill=color, width=2)
    draw.line((x, y-7, x, y+7), fill=color, width=2)


def overlay(manifest_path: Path, checkpoint: dict, camera: str, detection,
            estimate: np.ndarray | None, truth: np.ndarray, out: Path,
            object_name: str) -> None:
    rgb_path = manifest_path.parent / checkpoint["cameras"][camera]["rgb"]["path"]
    with Image.open(rgb_path) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    if detection:
        draw.rectangle(detection.bbox_xyxy_px, outline="cyan", width=2)
    cal = checkpoint["cameras"][camera]["calibration"]
    _cross(draw, project(cal, estimate) if estimate is not None else None, "lime")
    _cross(draw, project(cal, truth), "magenta")
    legend = (f"{object_name}: cyan=RGB detection, " +
              ("lime=metric estimate, " if estimate is not None else "metric estimate=UNKNOWN, ") +
              "magenta=evaluator-only oracle")
    draw.rectangle((0, 0, min(639, len(legend) * 6 + 8), 16), fill="black")
    draw.text((4, 2), legend, fill="white")
    image.save(out)


def score_seed(manifest_path: Path, seed: int, out_dir: Path) -> dict:
    scan = load_e1db_scan(manifest_path, seed)
    result = estimate_scene(scan)
    # The privileged manifest is reopened only here, after inference returns.
    oracle = oracle_for_seed(manifest_path, seed)
    truth = oracle["yaw_scan"][0]["offline_evaluator"]["target_geometry"]
    cube_gt = np.asarray(truth["cube0"]["position_m"], dtype=float)
    shelf_gt = np.asarray(truth["shelf"]["position_m"], dtype=float)
    first_layer_gt = shelf_gt + np.array([0, 0, truth["shelf"]["spacing_m"] +
                                            truth["shelf"]["height_m"] / 2])
    cube_est = result.scene.objects[0].position_m
    cube_visible_count = sum(c["offline_evaluator"][camera]["visible_instance_masks"]["cube0"]["visible_pixels"] > 0
                             for branch in ("yaw_scan", "wrist_scan") for c in oracle[branch]
                             for camera in ("base", "wrist"))
    layer_visible_count = sum(c["offline_evaluator"]["wrist"]["visible_instance_masks"][
        "shelf_first_placement_layer"]["visible_pixels"] > 0 for c in oracle["wrist_scan"])
    if result.cube_detection:
        selected = find_checkpoint(oracle, result.cube_detection.phase,
                                   result.cube_detection.checkpoint_index)
        overlay(manifest_path, selected, "base", result.cube_detection, cube_est, cube_gt,
                out_dir / f"overlay_seed{seed}_cube.png", "cube0")
    if result.shelf_detection:
        selected = find_checkpoint(oracle, result.shelf_detection.phase,
                                   result.shelf_detection.checkpoint_index)
        overlay(manifest_path, selected, "wrist", result.shelf_detection, None, first_layer_gt,
                out_dir / f"overlay_seed{seed}_shelf.png", "first layer; estimate UNKNOWN")
    return {
        "seed": seed,
        "acquisition_note": scan.acquisition_note,
        "estimator_id": ESTIMATOR_ID,
        "ground_prior": GROUND_PRIOR,
        "cube0": {
            "visible_any_offline_mask": cube_visible_count > 0,
            "visible_frame_count_offline_mask_all_36": cube_visible_count,
            "rgb_candidate_frame_count_base_yaw_8": result.cube_candidate_frames,
            "rgb_detected": result.cube_detection is not None,
            "detection": None if result.cube_detection is None else result.cube_detection.__dict__,
            "position_estimate_world_m": None if cube_est is None else cube_est.tolist(),
            "position_oracle_world_m_evaluator_only": cube_gt.tolist(),
            "position_error_m": None if cube_est is None else float(np.linalg.norm(cube_est - cube_gt)),
            "orientation_estimate": None,
            "orientation_error_rad": None,
            "failure_reason": result.cube_failure_reason,
            "dependencies": ["full predefined base yaw RGB scan", "aligned simulated_proprioception",
                             "robot-only camera calibration", "declared cube half height", GROUND_PRIOR],
        },
        "shelf_first_placement_layer": {
            "visible_any_offline_mask": layer_visible_count > 0,
            "visible_frame_count_offline_mask_wrist_pitch_10": layer_visible_count,
            "shelf_rgb_candidate_frame_count_wrist_pitch_10": result.shelf_candidate_frames,
            "shelf_appearance_rgb_detected": result.shelf_detection is not None,
            "detection": None if result.shelf_detection is None else result.shelf_detection.__dict__,
            "center_estimate_world_m": None,
            "center_oracle_world_m_evaluator_only": first_layer_gt.tolist(),
            "position_error_m": None,
            "failure_reason": result.shelf_failure_reason,
            "dependencies": ["full predefined wrist pitch RGB scan", "robot-only camera calibration",
                             "declared shelf dimensions"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [score_seed(args.manifest, seed, args.out_dir) for seed in args.seeds]
    repo = Path(__file__).resolve().parents[2]
    sources = ["src/homeostasis/core/types.py", "src/homeostasis/perception/e1db_scan.py",
               "src/homeostasis/perception/e2_rgb.py", "experiments/w08/run_e2_offline_evaluation.py"]
    report = {
        "evaluation": "evaluator_only_after_inference",
        "source_head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in sources},
        "input_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "seeds": args.seeds,
        "results": results,
    }
    (args.out_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    for result in results:
        print(f"seed={result['seed']} cube_error_m={result['cube0']['position_error_m']} "
              f"cube_detected={result['cube0']['rgb_detected']} "
              f"shelf_detected={result['shelf_first_placement_layer']['shelf_appearance_rgb_detected']} "
              "shelf_metric=UNKNOWN", flush=True)


if __name__ == "__main__":
    main()
