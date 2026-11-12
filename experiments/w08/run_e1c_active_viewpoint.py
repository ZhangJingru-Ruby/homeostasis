"""E1c offline active-viewpoint diagnostic, not a scene estimator.

Privileged geometry is read only after each real robot-control checkpoint and
is used solely to evaluate the saved RGB observations. No view is chosen from
oracle geometry. Run from the Homeostasis repository with pinned dependencies.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from run_e1b_offline_evaluator import marker_check, project, projected_cube


ENV_ID = "kinder/KinematicShelf3D-o1-v0"
SEEDS = (0, 1, 2)
YAW_DEGREES = tuple(range(0, 360, 45))
STEPS_PER_INTERVAL = 4
STEP_RADIANS = math.pi / 16


def git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def save_png(rgb: np.ndarray, path: Path) -> dict:
    Image.fromarray(rgb).save(path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(rgb.shape), "dtype": str(rgb.dtype)}


def red_footprint(rgb: np.ndarray, projected: dict) -> dict:
    """Offline RGB threshold within the oracle projected bbox; not inference."""
    r, g, b = [rgb[:, :, i].astype(float) for i in range(3)]
    red = (r > 130) & (r > 1.5 * g) & (r > 1.5 * b)
    raw_count = int(red.sum())
    bbox = projected["bbox_px"]
    if bbox is None:
        return {"candidate_red_pixels_global": raw_count, "target_pixels_in_oracle_roi": None,
                "target_bbox_px": None, "note": "cube projection crosses near plane"}
    h, w = red.shape
    x0 = max(0, math.floor(bbox[0])); y0 = max(0, math.floor(bbox[1]))
    x1 = min(w, math.ceil(bbox[2]) + 1); y1 = min(h, math.ceil(bbox[3]) + 1)
    if x0 >= x1 or y0 >= y1:
        return {"candidate_red_pixels_global": raw_count, "target_pixels_in_oracle_roi": 0,
                "target_bbox_px": None, "note": "cube projected outside image"}
    roi = red[y0:y1, x0:x1]
    ys, xs = np.where(roi)
    if len(xs) == 0:
        box = None
    else:
        box = [int(xs.min()+x0), int(ys.min()+y0), int(xs.max()+x0), int(ys.max()+y0)]
    return {"candidate_red_pixels_global": raw_count,
            "target_pixels_in_oracle_roi": int(len(xs)), "target_bbox_px": box,
            "note": "offline oracle ROI plus fixed RGB threshold; not validated segmentation"}


def grid(image_paths: list[Path], labels: list[str], out: Path) -> dict:
    assert len(image_paths) == len(labels) == 8
    tile_w, tile_h, header = 640, 360, 22
    canvas = Image.new("RGB", (4 * tile_w, 2 * (tile_h + header)), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(zip(image_paths, labels)):
        x = (i % 4) * tile_w
        y = (i // 4) * (tile_h + header)
        draw.text((x + 6, y + 4), label, fill=(255, 255, 255))
        with Image.open(path) as im:
            canvas.paste(im, (x, y + header))
    arr = np.asarray(canvas)
    return save_png(arr, out)


def pose_delta_m(before: dict, after: dict, name: str) -> float:
    return float(np.linalg.norm(np.array(after[name]["position_m"]) -
                                np.array(before[name]["position_m"])))


def orientation_delta_rad(before: dict, after: dict, name: str) -> float:
    q0 = np.array(before[name]["quaternion_xyzw"], dtype=float)
    q1 = np.array(after[name]["quaternion_xyzw"], dtype=float)
    return float(2 * math.acos(min(1.0, abs(np.dot(q0, q1)))))


def source_hashes(repo: Path) -> dict[str, str]:
    paths = ("src/homeostasis/adapters/kinder.py",
             "experiments/w08/run_e1b_offline_evaluator.py",
             "experiments/w08/run_e1c_active_viewpoint.py",
             "experiments/w08/run_e1c_wrist_reposition.py")
    return {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in paths}


def wrapped_angle_error(actual: float, expected: float) -> float:
    return abs(math.atan2(math.sin(actual - expected), math.cos(actual - expected)))


def capture_checkpoint(adapter: KinderEnvironmentAdapter, seed: int, yaw_deg: int,
                       out_dir: Path) -> dict:
    frames = adapter.acquire_camera_frames()
    if set(frames) != {"base", "wrist"} or any(frame.depth is not None for frame in frames.values()):
        raise RuntimeError("ordinary sensor boundary must be RGB-only base/wrist")
    geometry = adapter.offline_calibration_inputs()
    target = adapter.offline_target_geometry()
    checks = {name: marker_check(adapter, name, geometry[name], frames[name].image_rgb)
              for name in ("base", "wrist")}
    record = {"yaw_command_deg": yaw_deg, "camera_calibration_offline": geometry,
              "marker_checks": checks, "target_geometry_offline": target,
              "cameras": {}}
    for name in ("base", "wrist"):
        projected = projected_cube(geometry[name], target["cube0"])
        record["cameras"][name] = {
            "rgb": save_png(frames[name].image_rgb, out_dir / f"{name}_seed{seed}_yaw{yaw_deg:03d}.png"),
            "cube_projection_offline": projected,
            "cube_footprint_offline": red_footprint(frames[name].image_rgb, projected),
            "shelf_anchor_projection_offline": project(
                geometry[name], np.array(target["shelf"]["position_m"])),
        }
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    manifest = {
        "env_id": ENV_ID, "seeds": list(SEEDS), "yaw_checkpoints_deg": list(YAW_DEGREES),
        "control": {"api": "ConstantObjectKinDEREnv.step via KinderEnvironmentAdapter.offline_rotate_base",
                    "steps_per_45deg": STEPS_PER_INTERVAL,
                    "command_per_step_radians": STEP_RADIANS,
                    "action_index": 2, "no_teleport": True},
        "source_commits": {"homeostasis_input": git_head(repo),
                           "kindergarden": git_head(repo.parent / "kindergarden"),
                           "kinder_baselines": git_head(repo.parent / "kinder-baselines")},
        "application_file_sha256": source_hashes(repo),
        "provenance": {"rgb": "actual base/wrist KinDER render after env.step controls",
                       "geometry": "private simulator state via offline evaluator only",
                       "overview": "not captured", "depth": None},
        "footprint_method": "R>130 and R>1.5G and R>1.5B inside offline oracle cube-projection bbox",
        "records": [],
    }
    manifest_path = args.out_dir / "manifest.json"
    for seed in SEEDS:
        adapter = KinderEnvironmentAdapter(ENV_ID)
        seed_record = {"seed": seed, "checkpoints": [], "controls": [], "closing_control": None}
        try:
            adapter.reset(seed)
            initial_target = adapter.offline_target_geometry()
            for i, yaw_deg in enumerate(YAW_DEGREES):
                if i > 0:
                    control = adapter.offline_rotate_base(math.pi / 4, STEPS_PER_INTERVAL)
                    expected = math.radians(yaw_deg)
                    if wrapped_angle_error(control["after_xytheta"][2], expected) > 1e-3:
                        raise RuntimeError(f"seed {seed} yaw {yaw_deg}: achieved pose mismatch")
                    if np.linalg.norm(np.array(control["after_xytheta"][:2])) > 1e-3:
                        raise RuntimeError(f"seed {seed} yaw {yaw_deg}: unexpected base translation")
                    seed_record["controls"].append(control)
                    target_now = adapter.offline_target_geometry()
                    if any(pose_delta_m(initial_target, target_now, obj) > 1e-5 or
                           orientation_delta_rad(initial_target, target_now, obj) > 1e-5
                           for obj in ("cube0", "shelf")):
                        raise RuntimeError(f"seed {seed} yaw {yaw_deg}: scene geometry moved")
                checkpoint = capture_checkpoint(adapter, seed, yaw_deg, args.out_dir)
                seed_record["checkpoints"].append(checkpoint)
                print(f"seed={seed} yaw={yaw_deg} base_red={checkpoint['cameras']['base']['cube_footprint_offline']['target_pixels_in_oracle_roi']} wrist_red={checkpoint['cameras']['wrist']['cube_footprint_offline']['target_pixels_in_oracle_roi']}", flush=True)
            closing = adapter.offline_rotate_base(math.pi / 4, STEPS_PER_INTERVAL)
            if wrapped_angle_error(closing["after_xytheta"][2], 0.0) > 1e-3:
                raise RuntimeError(f"seed {seed}: full-turn closure mismatch")
            seed_record["closing_control"] = closing
            closing_target = adapter.offline_target_geometry()
            if any(pose_delta_m(initial_target, closing_target, obj) > 1e-5 or
                   orientation_delta_rad(initial_target, closing_target, obj) > 1e-5
                   for obj in ("cube0", "shelf")):
                raise RuntimeError(f"seed {seed}: scene moved at full-turn closure")
            seed_record["closing_target_position_m"] = closing_target["cube0"]["position_m"]
        finally:
            adapter.close()
            manifest["records"].append(seed_record)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("base", "wrist"):
            paths = [args.out_dir / f"{name}_seed{seed}_yaw{a:03d}.png" for a in YAW_DEGREES]
            seed_record[f"{name}_grid"] = grid(paths,
                [f"{name} seed {seed} yaw {a} deg" for a in YAW_DEGREES],
                args.out_dir / f"grid_{name}_seed{seed}.png")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
