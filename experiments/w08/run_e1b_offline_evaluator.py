"""E1b offline calibration and visibility evidence; never an estimator input.

Run from code/homeostasis with pinned checkouts. All simulator geometry is
isolated behind KinderEnvironmentAdapter.offline_* methods.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from homeostasis.adapters.kinder import KinderEnvironmentAdapter


def git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def pinhole(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """OpenGL camera axes (+x right, +y up, -z forward) in world coordinates."""
    h, w = camera["height_px"], camera["width_px"]
    fy = h / (2 * math.tan(math.radians(camera["fov_vertical_deg"]) / 2))
    k = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
    rot = Rotation.from_quat(camera["world_quaternion_xyzw"]).as_matrix()
    return k, rot


def project(camera: dict, point_world: np.ndarray) -> list[float] | None:
    k, rot = pinhole(camera)
    point_cam = rot.T @ (point_world - camera["world_position_m"])
    if point_cam[2] >= -0.1:
        return None
    depth = -point_cam[2]
    return [float(k[0, 0] * point_cam[0] / depth + k[0, 2]),
            float(k[1, 2] - k[1, 1] * point_cam[1] / depth)]


def marker_check(adapter: KinderEnvironmentAdapter, camera_id: str,
                 camera: dict, plain: np.ndarray) -> dict:
    # The marker lies at a known off-axis coordinate, testing orientation,
    # projection handedness, focal length and principal point together.
    local = np.array([0.04, 0.025, -0.4])
    _, rot = pinhole(camera)
    world = np.array(camera["world_position_m"]) + rot @ local
    predicted = project(camera, world)
    marked = adapter.render_offline_marker(camera_id, tuple(world))
    delta = np.max(np.abs(marked.astype(int) - plain.astype(int)), axis=2)
    magenta = ((marked[:, :, 0] > 160) & (marked[:, :, 1] < 110)
               & (marked[:, :, 2] > 130) & (delta > 50))
    ys, xs = np.where(magenta)
    if len(xs) < 5:
        raise RuntimeError(f"{camera_id}: temporary marker not visible; transform unvalidated")
    measured = [float(np.mean(xs)), float(np.mean(ys))]
    error = float(np.linalg.norm(np.array(predicted) - measured))
    if error > 8:
        raise RuntimeError(f"{camera_id}: marker reprojection error {error:.2f}px > 8px")
    return {"local_marker_m": local.tolist(), "world_marker_m": world.tolist(),
            "predicted_uv_px": predicted, "observed_centroid_uv_px": measured,
            "magenta_pixel_count": int(len(xs)), "error_px": error,
            "pass_threshold_px": 8, "passed": True}


def projected_cube(camera: dict, target: dict) -> dict:
    center = np.array(target["position_m"])
    rotation = Rotation.from_quat(target["quaternion_xyzw"]).as_matrix()
    half = np.array(target["half_extents_m"])
    corners = [center + rotation @ (half * np.array([sx, sy, sz]))
               for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    pixels = [project(camera, point) for point in corners]
    if any(pixel is None for pixel in pixels):
        return {"bbox_px": None, "projected_area_px2": 0,
                "note": "at least one corner behind near plane"}
    arr = np.array(pixels)
    bbox = [float(arr[:, 0].min()), float(arr[:, 1].min()),
            float(arr[:, 0].max()), float(arr[:, 1].max())]
    area = max(0, bbox[2]-bbox[0]) * max(0, bbox[3]-bbox[1])
    return {"bbox_px": bbox, "projected_area_px2": float(area),
            "bbox_in_image": bool(bbox[0] >= 0 and bbox[1] >= 0 and
                                  bbox[2] < camera["width_px"] and
                                  bbox[3] < camera["height_px"]),
            "note": "offline oracle projection; does not measure visible pixels or occlusion"}


def save_png(array: np.ndarray, path: Path) -> dict:
    Image.fromarray(array).save(path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(array.shape), "dtype": str(array.dtype)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    manifest = {"env_id": "kinder/KinematicShelf3D-o1-v0", "seeds": [0, 1, 2],
                "kindergarden_commit": git_head(repo.parent / "kindergarden"),
                "kinder_baselines_commit": git_head(repo.parent / "kinder-baselines"),
                "homeostasis_source_commit": git_head(repo),
                "provenance": {"rgb": "actual KinDER base/wrist render at reset",
                               "overview": "offline visualization only",
                               "geometry": "privileged PyBullet evaluator only",
                               "camera_pose": "KinDER mount and simulator robot pose; marker-checked",
                               "intrinsics": "derived from PyBullet vertical FOV and image size; marker-checked",
                               "depth": None},
                "frame_convention": "OpenGL local +x right,+y up,-z forward; pixel u right,v down",
                "projection_model": "square pixels, center (W/2,H/2), PyBullet vertical FOV; near=0.1 m, far=100 m",
                "records": []}
    for seed in (0, 1, 2):
        adapter = KinderEnvironmentAdapter(manifest["env_id"])
        try:
            adapter.reset(seed)
            frames = adapter.acquire_camera_frames()
            if set(frames) != {"base", "wrist"} or any(f.depth is not None for f in frames.values()):
                raise RuntimeError("Sensor boundary violated: expected RGB-only base/wrist")
            geometry = adapter.offline_calibration_inputs()
            target = adapter.offline_target_geometry()
            # Fail closed: validate required transforms before writing any seed artifacts.
            checks = {camera: marker_check(adapter, camera, geometry[camera],
                                           frames[camera].image_rgb)
                      for camera in ("base", "wrist")}
            overview = adapter.acquire_offline_overview()
            active = None
            if seed == 0:
                control = adapter.offline_rotate_base(math.pi, 16)
                after_frames = adapter.acquire_camera_frames()
                after_geometry = adapter.offline_calibration_inputs()
                after_target = adapter.offline_target_geometry()
                after_checks = {camera: marker_check(
                    adapter, camera, after_geometry[camera], after_frames[camera].image_rgb)
                    for camera in ("base", "wrist")}
                active = {"control": control, "calibration": after_geometry,
                          "projection_checks": after_checks,
                          "offline_target_geometry": after_target,
                          "oracle_cube_projection": {}, "images": {},
                          "overview": adapter.acquire_offline_overview(),
                          "frames": after_frames}
        finally:
            adapter.close()
        record = {"seed": seed, "calibration": geometry,
                  "projection_checks": checks, "offline_target_geometry": target,
                  "oracle_cube_projection": {}, "offline_shelf_anchor_projection": {}, "images": {}}
        for camera in ("base", "wrist"):
            image = frames[camera].image_rgb
            record["images"][camera] = save_png(image, args.out_dir / f"{camera}_seed{seed}.png")
            record["oracle_cube_projection"][camera] = projected_cube(geometry[camera], target["cube0"])
            record["offline_shelf_anchor_projection"][camera] = project(
                geometry[camera], np.array(target["shelf"]["position_m"]))
            geometry[camera]["intrinsics_K"] = pinhole(geometry[camera])[0].tolist()
        record["images"]["overview_offline"] = save_png(overview, args.out_dir / f"overview_offline_seed{seed}.png")
        grid = np.hstack([overview, frames["base"].image_rgb, frames["wrist"].image_rgb])
        record["images"]["grid_offline"] = save_png(grid, args.out_dir / f"grid_offline_seed{seed}.png")
        manifest["records"].append(record)
        if active is not None:
            active_overview = active.pop("overview")
            active_frames = active.pop("frames")
            for camera in ("base", "wrist"):
                active["images"][camera] = save_png(active_frames[camera].image_rgb,
                    args.out_dir / f"{camera}_seed0_after_pi_control.png")
                active["oracle_cube_projection"][camera] = projected_cube(
                    active["calibration"][camera], active["offline_target_geometry"]["cube0"])
                active["calibration"][camera]["intrinsics_K"] = pinhole(active["calibration"][camera])[0].tolist()
            active["images"]["overview_offline"] = save_png(active_overview,
                args.out_dir / "overview_offline_seed0_after_pi_control.png")
            active_grid = np.hstack([active_overview, active_frames["base"].image_rgb,
                                     active_frames["wrist"].image_rgb])
            active["images"]["grid_offline"] = save_png(active_grid,
                args.out_dir / "grid_offline_seed0_after_pi_control.png")
            record["active_observation"] = active
        print(f"seed {seed}: marker errors " + ", ".join(
            f"{c}={checks[c]['error_px']:.2f}px" for c in ("base", "wrist")))
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
