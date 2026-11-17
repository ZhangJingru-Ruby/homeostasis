"""W09 P1 'map grows while the robot looks around' visualization (GIF + MP4).

Reads only P1 exports: data/seed*/views/*.h5 (estimator-facing) and, for the dashed
GT outlines only, data/seed*/evaluator/gt_boxes.json. Self-masks are recomputed from
the robot proprioception stored in each H5 (robot self-model, no oracle).

Usage (from code/homeostasis/experiments/w09):
  ../../.venv/bin/python p1_progress_viz.py --data <P1>/data --out <P1>/viz --seed 0
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from homeostasis.adapters.kinder_proprioception import (  # noqa: E402
    PinnedRobotKinematics, SimulatedProprioception,
)
from homeostasis.adapters.kinder_rgbd import RGBDFrame, backproject, robot_self_mask  # noqa: E402
from homeostasis.adapters.tiptop_h5 import read_view_h5  # noqa: E402
from homeostasis.perception.scan import valid_mask  # noqa: E402

XLIM, YLIM, ZLIM = (-4.2, 3.6), (-6.2, 7.0), (0.0, 1.8)


def load_views(seed_dir: Path, kin) -> list[dict]:
    views = {}
    rng = np.random.default_rng(0)
    for h5 in sorted((seed_dir / "views").glob("*.h5")):
        d = read_view_h5(h5)
        a = d["attrs"]
        state = SimulatedProprioception(float(a["base_x"]), float(a["base_y"]), float(a["base_yaw"]),
                                        tuple(float(q) for q in d["q_init"]))
        frame = RGBDFrame(camera_id=str(a["camera_id"]), rgb=d["rgb"], depth_m=d["depth_m"],
                          intrinsics=d["intrinsics"], cam_to_world=d["cam_to_world"])
        mask = valid_mask(frame, robot_self_mask(kin, state, frame))
        pts = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
        cols = frame.rgb[mask]
        keep = rng.random(len(pts)) < 0.03
        v = views.setdefault(int(a["view_index"]), {"phase": str(a["phase"]),
                                                    "checkpoint": int(a["checkpoint"]), "cams": {}})
        v["cams"][frame.camera_id] = {"rgb": frame.rgb, "T": frame.cam_to_world, "K": frame.intrinsics,
                                      "pts": pts[keep].astype(np.float32), "cols": cols[keep]}
        v["base"] = (state.base_x_m, state.base_y_m)
    return [views[k] for k in sorted(views)]


def box_xy(box) -> np.ndarray:
    R = Rotation.from_quat(box["quat_xyzw"]).as_matrix()
    h = np.array(box["half_extents"])
    c = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 0]]) * h
    return (c @ R.T + np.array(box["center"]))[:, :2]


def frustum_xy(cam: dict, length: float = 1.6) -> np.ndarray:
    T, K = cam["T"], cam["K"]
    fwd = -T[:3, 2]
    f2 = fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9)
    half = np.arctan(K[0, 2] / K[0, 0])
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # noqa: E731
    p = T[:2, 3]
    return np.array([p, p + rot(half) @ f2 * length, p + rot(-half) @ f2 * length, p])


def draw(fig, views, upto: int, gt: dict, seed: int, azim: float, title_extra: str = ""):
    fig.clf()
    gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.0, 1.7])
    cur = views[min(upto, len(views) - 1)]
    for r, cam in enumerate(("base", "wrist")):
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(cur["cams"][cam]["rgb"])
        ax.set_title(f"{cam} camera (RGB; depth also captured)", fontsize=9)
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
        ax.plot(*frustum_xy(cur["cams"][cam]).T, color=color, lw=1.5, label=f"{cam} cam view")
    ax.plot(*cur["base"], "k^", ms=8)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("top view: map built so far\n(dashed = GT boxes, evaluator only)", fontsize=9)
    ax3 = fig.add_subplot(gs[:, 2], projection="3d")
    rng = np.random.default_rng(1)
    above = np.nonzero(P[:, 2] > 0.03)[0]  # de-emphasize floor so walls/shelf/object show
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
    fig.suptitle(f"Shelf3D-o1 seed {seed} | {cur['phase']} checkpoint {cur['checkpoint']} | "
                 f"views {upto + 1}/{len(views)} {title_extra}", fontsize=11)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_dir = args.data / f"seed{args.seed}"
    gt = json.loads((seed_dir / "evaluator" / "gt_boxes.json").read_text())
    kin = PinnedRobotKinematics()
    views = load_views(seed_dir, kin)
    kin.close()
    fig = plt.figure(figsize=(15, 7.2), dpi=72)
    frames = []
    for i in range(len(views)):
        draw(fig, views, i, gt, args.seed, azim=-60)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    for k, az in enumerate(np.linspace(-60, 300, 25)[1:]):
        draw(fig, views, len(views) - 1, gt, args.seed, azim=az, title_extra="| fly-around")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    args.out.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out / f"seed{args.seed}_map_progress.gif", frames, duration=0.35, loop=0)
    with imageio.get_writer(args.out / f"seed{args.seed}_map_progress.mp4", fps=4, codec="libx264",
                            quality=8, macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)
    imageio.imwrite(args.out / f"seed{args.seed}_map_final.png", frames[len(views) - 1])
    print(len(frames), "frames")


if __name__ == "__main__":
    main()
