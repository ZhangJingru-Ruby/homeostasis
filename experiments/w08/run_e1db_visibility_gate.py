"""E1d-B fixed cross-seed active-view diagnostic; no inference or E2 model.

Run from code/homeostasis with the three pinned checkouts. All object/fixture
geometry and segmentation are queried through evaluator-only adapter methods.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from run_e1b_offline_evaluator import project, projected_cube


ENV_ID = "kinder/KinematicShelf3D-o1-v0"
SEEDS = (0, 1, 2)
YAW_CHECKPOINTS = tuple(range(0, 360, 45))
YAW_STEP_RAD = math.pi / 16
ARM_JOINT_INDEX = 5
ARM_STEP_RAD = 0.15


def head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_rgb(rgb: np.ndarray, path: Path) -> dict:
    Image.fromarray(rgb).save(path)
    return {"path": path.name, "sha256": file_hash(path), "shape": list(rgb.shape)}


def grid(records: list[dict], camera: str, out: Path, columns: int) -> dict:
    tile_w, tile_h, header = 640, 360, 22
    rows = math.ceil(len(records) / columns)
    canvas = Image.new("RGB", (columns * tile_w, rows * (tile_h + header)), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, record in enumerate(records):
        x, y = (i % columns) * tile_w, (i // columns) * (tile_h + header)
        draw.text((x + 6, y + 4), record["label"], fill=(255, 255, 255))
        with Image.open(out.parent / record["cameras"][camera]["rgb"]["path"]) as image:
            canvas.paste(image, (x, y + header))
    return save_rgb(np.asarray(canvas), out)


def orientation_error(q1, q2) -> float:
    return float((Rotation.from_quat(q1).inv() * Rotation.from_quat(q2)).magnitude())


def scene_unchanged(original: dict, current: dict) -> bool:
    return all(
        np.linalg.norm(np.asarray(original[name]["position_m"]) - current[name]["position_m"]) < 1e-5
        and orientation_error(original[name]["quaternion_xyzw"],
                              current[name]["quaternion_xyzw"]) < 1e-5
        for name in ("cube0", "shelf")
    )


def control(adapter: KinderEnvironmentAdapter, index: int, delta: float,
            scene_initial: dict) -> dict:
    before = adapter.robot_state
    action = np.zeros(adapter.env.action_space.shape, dtype=np.float32)
    action[index] = delta
    achieved, terminated, truncated = adapter.step_robot(action)
    if index == 2:
        change = math.atan2(math.sin(achieved.base_yaw_rad - before.base_yaw_rad),
                            math.cos(achieved.base_yaw_rad - before.base_yaw_rad))
    else:
        change = achieved.arm_joints_rad[ARM_JOINT_INDEX] - before.arm_joints_rad[ARM_JOINT_INDEX]
    if abs(change - delta) > 1e-3 or terminated or truncated:
        raise RuntimeError(f"control rejected/ended: index={index} requested={delta} achieved={change}")
    if not scene_unchanged(scene_initial, adapter.offline_target_geometry()):
        raise RuntimeError("cube or shelf moved during active observation")
    return {"action_index": index, "command_delta_rad": delta,
            "achieved_delta_rad": change, "achieved_robot_state": asdict(achieved),
            "terminated": terminated, "truncated": truncated}


def checkpoint(adapter: KinderEnvironmentAdapter, seed: int, phase: str,
               index: int, label: str, out: Path) -> dict:
    packet = adapter.acquire_inference_payload()
    oracle_camera = adapter.offline_calibration_inputs()
    oracle_target = adapter.offline_target_geometry()
    record = {"seed": seed, "phase": phase, "checkpoint_index": index,
              "label": label, "robot_state": asdict(packet.robot_state),
              "geometry_priors": asdict(packet.geometry_priors),
              "cameras": {}, "offline_evaluator": {"target_geometry": oracle_target}}
    for frame in packet.frames:
        name = frame.camera_id
        rgb = np.frombuffer(frame.rgb_uint8, dtype=np.uint8).reshape(frame.rgb_shape_hwc)
        calibration = frame.calibration
        actual = oracle_camera[name]
        position_error = float(np.linalg.norm(np.asarray(calibration.cam_to_world_position_m) -
                                              actual["world_position_m"]))
        angle_error = orientation_error(calibration.cam_to_world_quaternion_xyzw,
                                        actual["world_quaternion_xyzw"])
        if position_error >= 1e-5 or angle_error >= 1e-4:
            raise RuntimeError(f"{name} camera pose transform failed: {position_error} m, {angle_error} rad")
        filename = out / f"{name}_seed{seed}_{phase}{index:02d}.png"
        record["cameras"][name] = {
            "rgb": save_rgb(rgb, filename), "calibration": asdict(calibration),
            "transform_error_vs_evaluator": {"translation_m": position_error,
                                              "rotation_rad": angle_error},
        }
        # All following geometry and segmentation stay in the offline evaluator.
        mask = adapter.offline_visibility_evidence(name, actual, rgb)
        record["offline_evaluator"][name] = {
            "visible_instance_masks": mask,
            "cube_projected_box": projected_cube(actual, oracle_target["cube0"]),
            "shelf_first_layer_center_uv_px": project(
                actual, np.asarray(oracle_target["shelf"]["position_m"]) +
                np.array([0.0, 0.0, oracle_target["shelf"]["spacing_m"] +
                          oracle_target["shelf"]["height_m"] / 2])),
        }
    return record


def run_seed(seed: int, out: Path) -> dict:
    seed_record = {"seed": seed, "yaw_scan": [], "yaw_controls": [],
                   "wrist_scan": [], "wrist_controls": [], "grids": {}}
    adapter = KinderEnvironmentAdapter(ENV_ID)
    try:
        adapter.reset(seed)
        initial = adapter.offline_target_geometry()
        for i, yaw_deg in enumerate(YAW_CHECKPOINTS):
            if i:
                for _ in range(4):
                    seed_record["yaw_controls"].append(control(adapter, 2, YAW_STEP_RAD, initial))
            achieved_yaw = adapter.robot_state.base_yaw_rad
            expected_yaw = math.radians(yaw_deg)
            if abs(math.atan2(math.sin(achieved_yaw - expected_yaw),
                              math.cos(achieved_yaw - expected_yaw))) > 1e-3:
                raise RuntimeError(f"seed {seed} yaw checkpoint {yaw_deg} not achieved")
            record = checkpoint(adapter, seed, "yaw", i, f"seed {seed} yaw {yaw_deg}", out)
            seed_record["yaw_scan"].append(record)
            print(f"seed={seed} yaw={yaw_deg} base_cube={record['offline_evaluator']['base']['visible_instance_masks']['cube0']['visible_pixels']} wrist_shelf_layer={record['offline_evaluator']['wrist']['visible_instance_masks']['shelf_first_placement_layer']['visible_pixels']}", flush=True)
        for _ in range(4):
            seed_record["yaw_controls"].append(control(adapter, 2, YAW_STEP_RAD, initial))
        if abs(math.atan2(math.sin(adapter.robot_state.base_yaw_rad),
                          math.cos(adapter.robot_state.base_yaw_rad))) > 1e-3:
            raise RuntimeError(f"seed {seed} full yaw turn failed closure")
        seed_record["yaw_closure_robot_state"] = asdict(adapter.robot_state)
    finally:
        adapter.close()
    adapter = KinderEnvironmentAdapter(ENV_ID)
    try:
        adapter.reset(seed)
        initial = adapter.offline_target_geometry()
        for _ in range(4):
            seed_record["wrist_controls"].append(control(adapter, 2, YAW_STEP_RAD, initial))
        for i in range(10):
            if i:
                seed_record["wrist_controls"].append(control(
                    adapter, -8 + ARM_JOINT_INDEX, ARM_STEP_RAD, initial))
            record = checkpoint(adapter, seed, "wrist", i,
                                f"seed {seed} wrist j6 +{i * ARM_STEP_RAD:.2f}", out)
            seed_record["wrist_scan"].append(record)
            print(f"seed={seed} wrist_step={i} base_cube={record['offline_evaluator']['base']['visible_instance_masks']['cube0']['visible_pixels']} wrist_shelf_layer={record['offline_evaluator']['wrist']['visible_instance_masks']['shelf_first_placement_layer']['visible_pixels']}", flush=True)
    finally:
        adapter.close()
    for phase, records, columns in (("yaw", seed_record["yaw_scan"], 4),
                                    ("wrist", seed_record["wrist_scan"], 5)):
        for camera in ("base", "wrist"):
            seed_record["grids"][f"{phase}_{camera}"] = grid(
                records, camera, out / f"grid_seed{seed}_{phase}_{camera}.png", columns)
    return seed_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    source_paths = (
        "src/homeostasis/adapters/kinder.py",
        "src/homeostasis/adapters/kinder_proprioception.py",
        "experiments/w08/run_e1db_visibility_gate.py",
    )
    manifest = {
        "experiment": "E1d-B", "env_id": ENV_ID, "seeds": list(args.seeds),
        "source_commits": {"homeostasis_input": head(repo),
                           "kindergarden": head(repo.parent / "kindergarden"),
                           "kinder_baselines": head(repo.parent / "kinder-baselines")},
        "source_sha256": {name: file_hash(repo / name) for name in source_paths},
        "fixed_controls": {"yaw_checkpoints_deg": list(YAW_CHECKPOINTS),
                           "yaw_steps_per_45deg": 4,
                           "yaw_command_per_step_rad": YAW_STEP_RAD,
                           "wrist_branch_yaw_deg": 45,
                           "arm_joint_index_zero_based": ARM_JOINT_INDEX,
                           "arm_steps": 9, "arm_command_per_step_rad": ARM_STEP_RAD,
                           "api": "public env.step; achieved state read from approved vector whitelist"},
        "provenance": {
            "rgb": "actual KinDER base/wrist camera images; no depth",
            "robot": "simulated_proprioception exact noise-free simulator localization",
            "camera": "pinned renderer config plus independent DIRECT-client tidybot-kinova FK",
            "geometry_priors": "declared cube/shelf dimensions only; no oracle poses",
            "offline_evaluator": "private simulator geometry and PyBullet instance/link segmentation, never inference",
        },
        "records": [],
    }
    path = args.out_dir / "manifest.json"
    try:
        for seed in args.seeds:
            manifest["records"].append(run_seed(seed, args.out_dir))
            path.write_text(json.dumps(manifest, indent=2) + "\n")
    except Exception as error:
        manifest["stop_reason"] = f"{type(error).__name__}: {error}"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
