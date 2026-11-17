"""W09 P1 evaluator: active scan + fusion + H5 export + visualizations (spec 2026-11-17 p1-scan-fusion).

ORACLE data (segmentation, cube/shelf geometry, overview camera) is used ONLY in
this script, for scoring and visualization. The scan, fusion and H5 export run
on estimator-facing modules (perception/scan.py, perception/fusion.py,
adapters/tiptop_h5.py), which never read it.

Usage (from code/homeostasis):
  .venv/bin/python experiments/w09/p1_scan_fusion.py --out <W09>/experiments/P1 [--seeds 0 1 2]
  [--protocol W09-P1-D6r|W09-P2-D6r2]   (P2a: default = frozen P1 protocol)
"""

import argparse
import dataclasses
import hashlib
import json
import subprocess
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from homeostasis.adapters.kinder import KinderEnvironmentAdapter  # noqa: E402
from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics  # noqa: E402
from homeostasis.adapters.kinder_rgbd import backproject, evaluator_segmentation  # noqa: E402
from homeostasis.adapters.tiptop_h5 import read_view_h5, write_view_h5  # noqa: E402
from homeostasis.perception.fusion import fuse_scan  # noqa: E402
from homeostasis.perception.scan import PROTOCOLS, ScanProtocol, run_active_scan, valid_mask, view_mask  # noqa: E402
from p0_render_check import box_abs_sdf, link_boxes  # noqa: E402

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
LABELS = ("background", "cube", "shelf", "robot", "static_other")
TIPTOP_DEPTH_TRUNC_M = 5.0


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Oracle:
    """Evaluator-only access to simulator truth for one env instance."""

    def __init__(self, adapter):
        self.adapter = adapter
        inner = adapter.env.unwrapped._object_centric_env
        self.inner, self.client = inner, inner.physics_client_id
        self.cube, self.shelf = inner._cubes["cube0"], inner._shelf_id
        self.robot = {inner.robot.base.robot_id, inner.robot.arm.robot_id}
        self.seg = {}  # (view_index, camera) -> seg

    def labels(self, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.where(seg < 0, -1, seg & ((1 << 24) - 1))
        link = np.where(seg < 0, -2, (seg >> 24) - 1)
        lab = np.full(seg.shape, 4, np.int8)
        lab[ids < 0] = 0
        lab[ids == self.cube] = 1
        lab[ids == self.shelf] = 2
        lab[np.isin(ids, list(self.robot))] = 3
        return lab, link

    def boxes(self) -> dict:
        out = {"cube0": link_boxes(self.cube, -1, self.client), "shelf": []}
        import pybullet as p
        for link in range(-1, p.getNumJoints(self.shelf, physicsClientId=self.client)):
            out["shelf"] += [(link, b) for b in link_boxes(self.shelf, link, self.client)]
        return out


def box_json(center, rot, half) -> dict:
    from scipy.spatial.transform import Rotation
    return {"center": center.tolist(), "half_extents": half.tolist(),
            "quat_xyzw": Rotation.from_matrix(rot).as_quat().tolist()}


def stats(d: np.ndarray) -> dict:
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "median_mm": float(np.median(d) * 1e3),
            "p95_mm": float(np.percentile(d, 95) * 1e3), "max_mm": float(d.max() * 1e3)}


def draw_box_2d(ax, center, rot, half, dims, **kw):
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    pts = corners @ rot.T + center
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7),
                 (0, 4), (1, 5), (2, 6), (3, 7)]:
        ax.plot(pts[[a, b], dims[0]], pts[[a, b], dims[1]], **kw)


def plot_map(fused, boxes, base_xy, out: Path, seed: int) -> None:
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(fused.points))[:250_000]
    P, C = fused.points[idx], fused.colors[idx] / 255.0
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, dims, title in ((axes[0], (0, 1), "top view (x-y)"), (axes[1], (0, 2), "side view (x-z)")):
        order = np.argsort(P[:, 2 if dims == (0, 1) else 1])
        ax.scatter(P[order, dims[0]], P[order, dims[1]], c=C[order], s=0.3, linewidths=0)
        for center, rot, half in boxes["cube0"]:
            draw_box_2d(ax, center, rot, half, dims, color="magenta", lw=1.2)
        for _, (center, rot, half) in boxes["shelf"]:
            draw_box_2d(ax, center, rot, half, dims, color="cyan", lw=0.8)
        if dims == (0, 1):
            ax.plot(*base_xy, "r^", ms=10, label="robot base (scan pose)")
            ax.legend(loc="lower right")
        ax.set_title(f"seed {seed} fused RGB-D map, {title}; GT boxes = evaluator only")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]" if dims == (0, 1) else "z [m]")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def run_seed(seed: int, args, kin, data: Path, viz: Path, protocol: ScanProtocol = ScanProtocol()) -> dict:
    t0 = time.time()
    adapter = KinderEnvironmentAdapter(ENV_ID)
    adapter.reset(seed)
    oracle = Oracle(adapter)
    overview = [oracle.inner.render()]
    view_stats = []

    def on_step(_):
        overview.append(oracle.inner.render())

    def on_view(view):
        for cam in ("base", "wrist"):
            seg = evaluator_segmentation(adapter, cam)
            oracle.seg[(view.index, cam)] = seg
            lab, link = oracle.labels(seg)
            depth_ok = valid_mask(view.frames[cam])
            selfm = view.self_masks[cam]
            view_stats.append({"view": view.index, "phase": view.phase, "checkpoint": view.checkpoint,
                               "camera": cam, "cube_px": int((lab == 1).sum()),
                               "shelf_px": int((lab == 2).sum()),
                               "shelf_layer1_px": int(((lab == 2) & (link == 1)).sum()),
                               "robot_px": int((lab == 3).sum()),
                               "robot_px_after_depth_filter": int(((lab == 3) & depth_ok).sum()),
                               "robot_px_missed_by_selffilter": int(((lab == 3) & depth_ok & ~selfm).sum()),
                               "scene_px_removed_by_selffilter": int(((lab != 3) & depth_ok & selfm).sum()),
                               "valid_depth_px": int(view_mask(view, cam).sum())})

    bundle = run_active_scan(adapter, kin, protocol, on_view=on_view, on_step=on_step)
    fused = fuse_scan(bundle, voxel_m=0.01)
    boxes = oracle.boxes()

    # --- raw-point labels and geometric fidelity (oracle) ---
    cam_names = ("base", "wrist")
    raw_lab = np.empty(len(fused.raw_view), np.int8)
    raw_link = np.empty(len(fused.raw_view), np.int32)
    for (vi, cam), seg in oracle.seg.items():
        sel = (fused.raw_view == vi) & (fused.raw_camera == cam_names.index(cam))
        lab, link = oracle.labels(seg)
        v, u = fused.raw_pixel[sel, 0], fused.raw_pixel[sel, 1]
        raw_lab[sel], raw_link[sel] = lab[v, u], link[v, u]
    raw_pts = fused.raw_points.astype(np.float64)
    cube_d = box_abs_sdf(raw_pts[raw_lab == 1], boxes["cube0"])
    shelf_d = []
    for link in np.unique(raw_link[raw_lab == 2]):
        sel = (raw_lab == 2) & (raw_link == link)
        lb = [b for lk, b in boxes["shelf"] if lk == link]
        if lb:
            shelf_d.append(box_abs_sdf(raw_pts[sel], lb))
    shelf_d = np.concatenate(shelf_d) if shelf_d else np.zeros(0)
    M = len(fused.points)
    vox_lab = np.bincount(fused.raw_to_voxel * len(LABELS) + raw_lab,
                          minlength=M * len(LABELS)).reshape(M, len(LABELS)).argmax(1)
    vox_cube_d = box_abs_sdf(fused.points[vox_lab == 1].astype(np.float64), boxes["cube0"])
    vox_shelf_d = box_abs_sdf(fused.points[vox_lab == 2].astype(np.float64),
                              [b for _, b in boxes["shelf"]])

    # --- exports: H5 per view/camera, fused map (estimator), evaluator labels/GT ---
    sd = data / f"seed{seed}"
    (sd / "views").mkdir(parents=True, exist_ok=True)
    h5_roundtrip_max = 0.0
    for view in bundle.views:
        pr = view.proprioception
        for cam in cam_names:
            path = sd / "views" / f"{view.index:02d}_{view.phase}_{cam}.h5"
            write_view_h5(path, view.frames[cam], pr.arm_joints_rad, attrs={
                "seed": seed, "view_index": view.index, "phase": view.phase,
                "checkpoint": view.checkpoint, "env_step": view.env_step,
                "base_x": pr.base_x_m, "base_y": pr.base_y_m, "base_yaw": pr.base_yaw_rad})
            back = read_view_h5(path)
            f = view.frames[cam]
            h5_roundtrip_max = max(h5_roundtrip_max,
                                   float(np.abs(back["cam_to_world"] - f.cam_to_world).max()),
                                   float(np.abs(back["intrinsics"] - f.intrinsics).max()),
                                   float(np.abs(back["depth_m"] - f.depth_m).max()),
                                   float(np.abs(back["rgb"].astype(int) - f.rgb.astype(int)).max()))
    np.savez_compressed(sd / "fused_map.npz", points=fused.points, colors=fused.colors,
                        counts=fused.counts, voxel_m=fused.voxel_m)
    (sd / "evaluator").mkdir(exist_ok=True)
    np.savez_compressed(sd / "evaluator" / "voxel_labels.npz", labels=vox_lab.astype(np.int8),
                        label_names=np.array(LABELS))
    gt = {"cube0": [box_json(*b) for b in boxes["cube0"]],
          "shelf": [{"link": int(lk), **box_json(*b)} for lk, b in boxes["shelf"]]}
    (sd / "evaluator" / "gt_boxes.json").write_text(json.dumps(gt, indent=1))

    # cross-env check input: per-pixel xyz for the S2 wrist view with most shelf pixels
    s2 = [s for s in view_stats if s["phase"] == "S2_wrist_lookup" and s["camera"] == "wrist"]
    best = max(s2, key=lambda s: s["shelf_layer1_px"])
    frame = bundle.views[best["view"]].frames["wrist"]
    mask = view_mask(bundle.views[best["view"]], "wrist") & (frame.depth_m < TIPTOP_DEPTH_TRUNC_M)
    xyz = np.full(frame.depth_m.shape + (3,), np.nan, np.float32)
    xyz[mask] = backproject(frame.depth_m, frame.intrinsics, frame.cam_to_world, mask)
    cc_h5 = sd / "views" / f"{best['view']:02d}_S2_wrist_lookup_wrist.h5"
    np.savez_compressed(sd / "crosscheck_ours.npz", xyz=xyz, h5=str(cc_h5))

    # --- visualizations ---
    small = lambda im: np.asarray(Image.fromarray(im).resize((320, 180)))  # noqa: E731
    s1 = [small(v.frames["base"].rgb) for v in bundle.views if v.phase == "S1_base_sweep"]
    s2w = [small(v.frames["wrist"].rgb) for v in bundle.views if v.phase == "S2_wrist_lookup"]
    imageio.mimsave(viz / f"seed{seed}_S1_base_sweep.gif", s1, duration=0.25, loop=0)
    imageio.mimsave(viz / f"seed{seed}_S2_wrist_lookup.gif", s2w, duration=0.25, loop=0)
    imageio.mimsave(viz / f"seed{seed}_overview_scan.gif", [small(o) for o in overview],
                    duration=0.1, loop=0)
    pr0 = bundle.views[0].proprioception
    plot_map(fused, boxes, (pr0.base_x_m, pr0.base_y_m), viz / f"seed{seed}_fused_map.png", seed)
    best_cube = max((s for s in view_stats if s["phase"] == "S1_base_sweep"), key=lambda s: s["cube_px"])
    f_cube = bundle.views[best_cube["view"]].frames[best_cube["camera"]]
    Image.fromarray(np.concatenate([f_cube.rgb, frame.rgb], axis=1)).save(
        viz / f"seed{seed}_best_cube_and_shelf_views.png")

    adapter.close()
    n_raw = len(raw_lab)
    s1v = [s for s in view_stats if s["phase"] == "S1_base_sweep"]
    s2v = [s for s in view_stats if s["phase"] == "S2_wrist_lookup"]
    return {
        "seed": seed, "controls": bundle.controls, "n_views": len(bundle.views),
        "coverage": {
            "S1_views_cube_ge500px": sum(s["cube_px"] >= 500 for s in s1v),
            "S1_max_cube_px": max(s["cube_px"] for s in s1v),
            "S2_views_shelf_layer1_visible": sum(s["shelf_layer1_px"] > 0 for s in s2v),
            "S2_max_shelf_layer1_px": max(s["shelf_layer1_px"] for s in s2v),
            "S2_views_shelf_any": sum(s["shelf_px"] > 0 for s in s2v),
            "S1_views_shelf_any": sum(s["shelf_px"] > 0 for s in s1v)},
        "map": {"raw_points": n_raw, "voxels": int(M),
                "raw_label_fraction": {LABELS[i]: float((raw_lab == i).mean()) for i in range(5)},
                "voxel_label_fraction": {LABELS[i]: float((vox_lab == i).mean()) for i in range(5)},
                "raw_cube_dist": stats(cube_d), "raw_shelf_dist": stats(shelf_d),
                "voxel_cube_dist": stats(vox_cube_d), "voxel_shelf_dist": stats(vox_shelf_d)},
        "h5_roundtrip_max_abs": h5_roundtrip_max,
        "crosscheck_view": best, "view_stats": view_stats, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="W09-P1-D6r")
    args = ap.parse_args()
    protocol = PROTOCOLS[args.protocol]
    if any(s >= 10 for s in args.seeds):
        raise SystemExit("held-out seeds 10-19 are not allowed in P1")
    data, viz = args.out / "data", args.out / "viz"
    data.mkdir(parents=True, exist_ok=True)
    viz.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    kin = PinnedRobotKinematics()
    results = []
    for seed in args.seeds:
        r = run_seed(seed, args, kin, data, viz, protocol)
        results.append(r)
        print(json.dumps({k: r[k] for k in ("seed", "controls", "coverage", "map",
                                             "h5_roundtrip_max_abs", "elapsed_s")}), flush=True)
    kin.close()
    meta = {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p1-scan-fusion.md",
            "env_id": ENV_ID, "protocol": dataclasses.asdict(protocol),
            "homeostasis_head": git_head(root), "kindergarden_head": git_head(root.parent / "kindergarden")}
    (args.out / "metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))


if __name__ == "__main__":
    main()
