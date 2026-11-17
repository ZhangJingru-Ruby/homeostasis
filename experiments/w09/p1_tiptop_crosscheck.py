"""W09 P1 cross-env check: TiPToP's own H5 loader + depth_to_xyz vs our back-projection.

Runs in the TiPToP pixi env (read-only use of TiPToP; no edits):
  references/tiptop/.pixi/envs/default/bin/python experiments/w09/p1_tiptop_crosscheck.py \
      --data <W09>/experiments/P1/data --out <W09>/experiments/P1/crosscheck.json
Expected: per-pixel difference == TiPToP loader's documented +0.015 m z offset, ~0 otherwise.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tiptop.perception.utils import depth_to_xyz
from tiptop.tiptop_offline import load_h5_observation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    results = []
    for ours_path in sorted(args.data.glob("seed*/crosscheck_ours.npz")):
        ours = np.load(ours_path)
        h5 = Path(str(ours["h5"]))
        obs = load_h5_observation(h5)
        xyz_cam = depth_to_xyz(obs.frame.depth, obs.frame.intrinsics)
        T = obs.world_from_cam.astype(np.float64)
        tip = xyz_cam.reshape(-1, 3).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        tip = tip.reshape(xyz_cam.shape)
        both = (obs.frame.depth > 0) & np.isfinite(ours["xyz"]).all(-1)
        diff = tip[both] - ours["xyz"][both].astype(np.float64)
        resid = diff - np.array([0.0, 0.0, 0.015])
        results.append({
            "seed_dir": ours_path.parent.name, "h5": h5.name, "pixels_compared": int(both.sum()),
            "median_diff_xyz_m": np.median(diff, axis=0).tolist(),
            "median_abs_diff_m": float(np.median(np.linalg.norm(diff, axis=1))),
            "residual_after_documented_offset": {
                "median_m": float(np.median(np.linalg.norm(resid, axis=1))),
                "p95_m": float(np.percentile(np.linalg.norm(resid, axis=1), 95)),
                "max_m": float(np.linalg.norm(resid, axis=1).max())},
            "tiptop_world_from_cam_z_minus_ours_pos_z": float(T[2, 3] - h5_pos_z(h5))})
    args.out.write_text(json.dumps({"tiptop_commit": "d8f5afd", "results": results}, indent=1))
    print(json.dumps(results, indent=1))


def h5_pos_z(h5: Path) -> float:
    import h5py
    with h5py.File(h5, "r") as f:
        return float(f["pos_w"][2])


if __name__ == "__main__":
    main()
