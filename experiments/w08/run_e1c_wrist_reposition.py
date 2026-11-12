"""One offline wrist-pitch feasibility probe through real KinDER actions.

Seed 0 and yaw 45 degrees are fixed before this probe. Shelf geometry is used
only for offline evaluation, never to drive a deployable observation policy.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from run_e1b_offline_evaluator import marker_check, project


def head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def save_png(array: np.ndarray, path: Path) -> dict:
    Image.fromarray(array).save(path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(array.shape), "dtype": str(array.dtype)}


def source_hashes(repo: Path) -> dict[str, str]:
    paths = ("src/homeostasis/adapters/kinder.py",
             "experiments/w08/run_e1b_offline_evaluator.py",
             "experiments/w08/run_e1c_active_viewpoint.py",
             "experiments/w08/run_e1c_wrist_reposition.py")
    return {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    manifest = {"env_id": "kinder/KinematicShelf3D-o1-v0", "seed": 0,
                "source_commits": {"homeostasis_input": head(repo),
                                   "kindergarden": head(repo.parent / "kindergarden"),
                                   "kinder_baselines": head(repo.parent / "kinder-baselines")},
                "application_file_sha256": source_hashes(repo),
                "control": {"base_yaw_deg": 45, "base_yaw_steps": 4,
                            "arm_joint_index_zero_based": 5,
                            "arm_command_per_step_rad": 0.15,
                            "arm_max_steps": 9,
                            "api": "env.step via adapter; no teleport"},
                "provenance": {"rgb": "actual KinDER wrist camera",
                               "shelf_geometry": "offline evaluator only",
                               "robot_pose": "offline evaluator only"},
                "checkpoints": []}
    manifest_path = args.out_dir / "wrist_reposition_manifest.json"
    adapter = KinderEnvironmentAdapter(manifest["env_id"])
    try:
        adapter.reset(0)
        manifest["base_rotation_control"] = adapter.offline_rotate_base(math.pi / 4, 4)
        initial_target = adapter.offline_target_geometry()
        for step in range(10):
            control = None
            if step:
                control = adapter.offline_arm_joint_delta(5, 0.15)
                if abs(control["achieved_delta_radians"] - 0.15) > 1e-3:
                    manifest["stop_reason"] = "arm action rejected or joint limit reached"
                    manifest["rejected_control"] = control
                    break
            target_now = adapter.offline_target_geometry()
            if any(np.linalg.norm(np.array(target_now[obj]["position_m"])
                                      - initial_target[obj]["position_m"]) > 1e-5 or
                   2 * math.acos(min(1.0, abs(np.dot(
                       target_now[obj]["quaternion_xyzw"],
                       initial_target[obj]["quaternion_xyzw"])))) > 1e-5
                   for obj in ("cube0", "shelf")):
                raise RuntimeError("scene moved during wrist probe")
            frames = adapter.acquire_camera_frames()
            if set(frames) != {"base", "wrist"}:
                raise RuntimeError("sensor boundary violated")
            calib = adapter.offline_calibration_inputs()["wrist"]
            check = marker_check(adapter, "wrist", calib, frames["wrist"].image_rgb)
            shelf = initial_target["shelf"]
            layer_center = np.array(shelf["position_m"], dtype=float)
            layer_center[2] += shelf["spacing_m"]
            shelf_uv = project(calib, layer_center)
            rot = Rotation.from_quat(calib["world_quaternion_xyzw"])
            forward = rot.apply([0, 0, -1]).tolist()
            record = {"step": step, "cumulative_command_rad": step * 0.15,
                      "control": control, "wrist_camera_offline": calib,
                      "wrist_forward_world_offline": forward,
                      "shelf_first_layer_center_uv_offline": shelf_uv,
                      "marker_check": check,
                      "rgb": save_png(frames["wrist"].image_rgb,
                                      args.out_dir / f"wrist_reposition_step{step:02d}.png")}
            if step == 8:
                # Offline identity check: a temporary marker above the fixture's
                # first shelf layer reveals which rendered structure is the task
                # shelf. It is absent from the ordinary RGB frame above.
                marker_world = layer_center.copy()
                marker_world[2] += 0.06
                record["shelf_identity_marker_world_m_offline"] = marker_world.tolist()
                record["shelf_identity_marker_overview_offline"] = save_png(
                    adapter.render_offline_marker("overview", tuple(marker_world), radius=0.05),
                    args.out_dir / "overview_shelf_identity_marker_offline.png")
                record["shelf_identity_marker_wrist_offline"] = save_png(
                    adapter.render_offline_marker("wrist", tuple(marker_world), radius=0.05),
                    args.out_dir / "wrist_shelf_identity_marker_offline.png")
            manifest["checkpoints"].append(record)
            print(f"step={step} camera_forward_z={forward[2]:.3f} shelf_layer_uv={shelf_uv}", flush=True)
    finally:
        adapter.close()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    images = [Image.open(args.out_dir / cp["rgb"]["file"]).convert("RGB")
              for cp in manifest["checkpoints"]]
    canvas = Image.new("RGB", (5 * 640, 2 * 382), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, im in enumerate(images):
        x, y = (i % 5) * 640, (i // 5) * 382
        draw.text((x + 6, y + 4), f"wrist step {i}  +{i * 0.15:.2f} rad joint 6", fill=(255, 255, 255))
        canvas.paste(im, (x, y + 22))
        im.close()
    manifest["grid"] = save_png(np.asarray(canvas), args.out_dir / "grid_wrist_reposition.png")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
