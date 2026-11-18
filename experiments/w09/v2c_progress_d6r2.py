"""W09 viz safety pack V2c: 'map grows while the robot looks around' for the frozen D6r2 scan (GIF + MP4 + PNG).

Same figure as p1_progress_viz.py (P1 protocol), adapted to the P3 export format
(views/<idx>_<phase>_<cam>.{npz,json}; estimator-facing RGB-D + stored robot self-mask).
D6r2 saves the base camera only during S1_base_sweep, so later views show the last base frame (marked stale).
Dashed GT outlines come from evaluator/gt.json and are drawn for the viewer only.

Usage (venv): python experiments/w09/v2c_progress_d6r2.py --seed-dir <P3>/heldout/data/seed10 --out <dir> [--every 1]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "w09")]
from homeostasis.adapters.kinder_rgbd import RGBDFrame, backproject  # noqa: E402
from homeostasis.perception.scan import valid_mask  # noqa: E402
from p1_progress_viz import XLIM, YLIM, ZLIM, box_xy, frustum_xy  # noqa: E402


def load_views(seed_dir: Path) -> list[dict]:
    views: dict[int, dict] = {}
    rng = np.random.default_rng(0)
    for npz in sorted((seed_dir / "views").glob("*.npz")):
        meta = json.loads(npz.with_suffix(".json").read_text())
        z = np.load(npz)
        frame = RGBDFrame(camera_id=str(z["camera"]), rgb=z["rgb"], depth_m=z["depth"], intrinsics=z["K"],
                          cam_to_world=z["T"])
        mask = valid_mask(frame, z["self_mask"])
        pts = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
        keep = rng.random(len(pts)) < 0.03
        v = views.setdefault(int(npz.name.split("_")[0]), {"phase": meta["phase"], "checkpoint": meta["checkpoint"],
                                                           "cams": {}})
        v["cams"][frame.camera_id] = {"rgb": frame.rgb, "T": frame.cam_to_world, "K": frame.intrinsics,
                                      "pts": pts[keep].astype(np.float32), "cols": frame.rgb[mask][keep]}
        pr = meta["proprioception"]
        v["base"] = (pr["base_x_m"], pr["base_y_m"])
    return [views[k] for k in sorted(views)]


def gt_boxes(gt: dict) -> dict:
    conv = lambda b: {"center": b["center"], "half_extents": b["half"],  # noqa: E731
                      "quat_xyzw": Rotation.from_matrix(np.asarray(b["rot"])).as_quat().tolist()}
    return {"cube0": [conv(b) for b in gt["cube0"]], "shelf": [conv(b) for b in gt["shelf_links"]]}


def draw(fig, views, upto: int, gt: dict, seed: int, azim: float, title_extra: str = "") -> None:
    fig.clf()
    gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.0, 1.7])
    cur = views[min(upto, len(views) - 1)]
    for r, cam in enumerate(("base", "wrist")):
        ax = fig.add_subplot(gs[r, 0])
        last = next((v["cams"][cam] for v in reversed(views[: upto + 1]) if cam in v["cams"]), None)
        if last is not None:
            ax.imshow(last["rgb"])
        stale = cam not in cur["cams"]
        ax.set_title(f"{cam} camera" + (" (last base-sweep frame)" if stale else " (RGB; depth also captured)"),
                     fontsize=9, color="#898781" if stale else "#0b0b0b")
        ax.axis("off")
    seen = views[: upto + 1]
    P = np.concatenate([c["pts"] for v in seen for c in v["cams"].values()])
    C = np.concatenate([c["cols"] for v in seen for c in v["cams"].values()]) / 255.0
    ax = fig.add_subplot(gs[:, 1])
    o = np.argsort(P[:, 2])
    ax.scatter(P[o, 0], P[o, 1], c=C[o], s=0.4, linewidths=0)
    for b in gt["cube0"]:
        ax.plot(*box_xy(b).T, "--", color="magenta", lw=1.0)
    for b in gt["shelf"]:
        ax.plot(*box_xy(b).T, "--", color="deepskyblue", lw=0.8)
    for cam, color in (("base", "orange"), ("wrist", "red")):
        if cam in cur["cams"]:
            ax.plot(*frustum_xy(cur["cams"][cam]).T, color=color, lw=1.5, label=f"{cam} cam view")
    ax.plot(*cur["base"], "k^", ms=8)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("top view: map built so far\n(dashed = GT boxes, evaluator only)", fontsize=9)
    ax3 = fig.add_subplot(gs[:, 2], projection="3d")
    rng = np.random.default_rng(1)
    above = np.nonzero(P[:, 2] > 0.03)[0]
    floor = np.nonzero(P[:, 2] <= 0.03)[0]
    sel = np.concatenate([rng.permutation(above)[:50_000], rng.permutation(floor)[:8_000]])
    ax3.scatter(P[sel, 0], P[sel, 1], P[sel, 2], c=C[sel], s=0.5, linewidths=0, depthshade=False)
    ax3.set_xlim(*XLIM)
    ax3.set_ylim(*YLIM)
    ax3.set_zlim(*ZLIM)
    ax3.set_box_aspect((XLIM[1] - XLIM[0], YLIM[1] - YLIM[0], 3 * (ZLIM[1] - ZLIM[0])))
    ax3.view_init(elev=28, azim=azim)
    ax3.set_title("3D fused RGB-D map (robot-only estimate)", fontsize=9)
    ax3.set_xticklabels([])
    ax3.set_yticklabels([])
    fig.suptitle(f"Shelf3D-o1 seed {seed} | scan W09-P2-D6r2 | {cur['phase']} checkpoint {cur['checkpoint']} | "
                 f"view {upto + 1}/{len(views)} {title_extra}", fontsize=11)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1, help="draw every k-th view (always includes the last)")
    a = ap.parse_args()
    seed = int(a.seed_dir.name.removeprefix("seed"))
    gt = gt_boxes(json.loads((a.seed_dir / "evaluator" / "gt.json").read_text()))
    views = load_views(a.seed_dir)
    idx = sorted(set(range(0, len(views), a.every)) | {len(views) - 1})
    fig = plt.figure(figsize=(15, 7.2), dpi=72)
    frames = []
    for i in idx:
        draw(fig, views, i, gt, seed, azim=-60)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    n_scan = len(frames)
    for az in np.linspace(-60, 300, 25)[1:]:
        draw(fig, views, len(views) - 1, gt, seed, azim=az, title_extra="| fly-around")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"V2c_seed{seed}_D6r2_map_progress"
    imageio.mimsave(a.out / f"{stem}.gif", frames, duration=0.25, loop=0)
    with imageio.get_writer(a.out / f"{stem}.mp4", fps=4, codec="libx264", quality=8, macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)
    imageio.imwrite(a.out / f"{stem}_final.png", frames[n_scan - 1])
    print(len(views), "views,", len(frames), "frames")


if __name__ == "__main__":
    main()
