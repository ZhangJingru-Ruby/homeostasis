"""Capture the three KinDER shelf cameras at reset, without planning.

Run: .venv/bin/python experiments/w08/run_e1_camera_capture.py --seed 0
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from homeostasis.adapters.kinder import KinderEnvironmentAdapter
from homeostasis.core.types import ObservedFrame


def git_head(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/e1"))
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    env_id = "kinder/KinematicShelf3D-o1-v0"
    adapter = KinderEnvironmentAdapter(env_id)
    try:
        adapter.reset(args.seed)
        frames = adapter.acquire_camera_frames()
        frames["overview"] = ObservedFrame(
            image_rgb=adapter.acquire_offline_overview(), depth=None,
            camera_id="overview", intrinsics=None, cam_to_world=None,
            cam_to_world_source="evaluator_only", timestamp=0.0,
            frame_convention="unknown",
        )
    finally:
        adapter.close()

    order = ("overview", "base", "wrist")
    if set(frames) != set(order):
        raise RuntimeError(f"Unexpected cameras: {sorted(frames)}")
    arrays = [frames[name].image_rgb for name in order]
    for name, array in zip(order, arrays):
        if array is None or array.ndim != 3 or array.shape[2] != 3:
            raise RuntimeError(f"Invalid RGB frame: {name}")
        if array.dtype != np.uint8 or not np.any(array != array.flat[0]):
            raise RuntimeError(f"Blank or non-uint8 RGB frame: {name}")
    if any(
        np.array_equal(arrays[i], arrays[j])
        for i in range(3)
        for j in range(i + 1, 3)
    ):
        raise RuntimeError("Camera views are identical")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, array in zip(order, arrays):
        path = args.out_dir / f"{name}_seed{args.seed}.png"
        Image.fromarray(array).save(path)
        saved[name] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "depth": None,
            "intrinsics": None,
            "cam_to_world": None,
        }

    grid_path = args.out_dir / f"camera_grid_seed{args.seed}.png"
    Image.fromarray(np.hstack(arrays)).save(grid_path)
    manifest = {
        "env_id": env_id,
        "seed": args.seed,
        "capture_step": 0,
        "camera_api": "KinderEnvironmentAdapter base/wrist render methods plus offline overview",
        "camera_api_stability": (
            "private wrapper attribute; verified only at pinned kindergarden commit"
        ),
        "frame_convention": "unknown",
        "timestamp_semantics": "elapsed simulation seconds at reset; no wall-clock timestamp",
        "kindergarden_commit": git_head(repo.parent / "kindergarden"),
        "kinder_baselines_commit": git_head(repo.parent / "kinder-baselines"),
        "homeostasis_commit": git_head(repo),
        "frames": saved,
        "grid": {
            "path": str(grid_path.resolve()),
            "sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(),
        },
    }
    manifest_path = args.out_dir / f"e1_manifest_seed{args.seed}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(frames)} cameras, grid, and manifest to {args.out_dir}")


if __name__ == "__main__":
    main()
