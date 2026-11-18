"""W09 P2c visuals (meeting V3): PNG panels (any env with matplotlib) and Rerun .rrd (pixi env).

  <py> experiments/w09/p2c_viz.py png --root <P2c>
  <pixi py> experiments/w09/p2c_viz.py rrd --root <P2c> --units N_seed0 S_corner_a
Estimated geometry comes from scene*.json; GT (evaluator/gt.json) is drawn only as a
separate, labeled overlay.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from homeostasis.perception.scene import ShelfModel  # noqa: E402


def yaw_R(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def est_boxes(sc: dict) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    out = []
    if sc.get("cube"):
        c = sc["cube"]
        out.append(("est_cube", np.array(c["pose"]["position"]), np.array(c["half_extents"]), c["yaw"]))
    if sc.get("shelf"):
        s = sc["shelf"]
        m = ShelfModel(**{k: s_v for k, s_v in sc["shelf_model"].items()})
        t, R = np.array(s["pose"]["position"]), yaw_R(s["yaw"])
        for n, cc, hh in m.boxes():
            out.append((f"est_shelf_{n}", R @ cc + t, hh, s["yaw"]))
    return out


def gt_boxes(gt: dict) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    out = [("gt_cube", np.array(b["center"]), np.array(b["half"]), math.atan2(b["rot"][1][0], b["rot"][0][0]))
           for b in gt["cube0"]]
    out += [(f"gt_shelf_link{b['link']}", np.array(b["center"]), np.array(b["half"]),
             math.atan2(b["rot"][1][0], b["rot"][0][0])) for b in gt["shelf_links"]]
    return out


def rect_xy(c, h, yaw):
    R = yaw_R(yaw)[:2, :2]
    pts = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * h[:2]
    return pts @ R.T + c[:2]


def stage_png(root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = root / "data"
    units = ["N_seed0", "S_corner_a", "S_near_a"]
    met = json.loads((root / "metrics.json").read_text())
    rows = {r["unit"]: r for r in met["scene.json"]["per_unit"]}
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    for j, u in enumerate(units):
        sc = json.loads((data / u / "scene.json").read_text())
        gt = json.loads((data / u / "evaluator" / "gt.json").read_text())
        P = np.load(data / u / "fused_1cm.npz")["points"]
        P = P[(P[:, 2] > 0.004) & (P[:, 2] < 1.2)][::3]
        ax = axes[0, j]
        ax.scatter(P[:, 0], P[:, 1], s=0.3, c=P[:, 2], cmap="viridis", alpha=0.5)
        for name, c, h, yaw in gt_boxes(gt):
            if name == "gt_cube" or name.endswith("link0"):
                ax.plot(*rect_xy(c, h, yaw).T, "--", color="lime", lw=1.6)
        for name, c, h, yaw in est_boxes(sc):
            if name == "est_cube" or name.endswith("layer0"):
                ax.plot(*rect_xy(c, h, yaw).T, "-", color="red" if "cube" in name else "deepskyblue", lw=1.2)
        ax.plot(0, 0, "k^", ms=9)
        r = rows[u]
        ax.set_title(f"{u}: cube err {r['cube_center_mm']:.1f} mm, shelf err {r['shelf_pos_mm']:.1f} mm\n"
                     f"hypotheses kept {r['n_alive']}/{r['n_hyp']}, phantoms {len(r['phantoms'])}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 2.6)
        ax.set_ylim(-1.3, 2.8)
        # zoom on the cube
        ax2 = axes[1, j]
        cg = np.array(gt["cube0"][0]["center"])
        Q = P[np.linalg.norm(P[:, :2] - cg[:2], axis=1) < 0.15]
        ax2.scatter(Q[:, 0], Q[:, 1], s=2, c=Q[:, 2], cmap="viridis")
        for name, c, h, yaw in gt_boxes(gt):
            if name == "gt_cube":
                ax2.plot(*rect_xy(c, h, yaw).T, "--", color="lime", lw=2, label="GT (evaluator)")
        for name, c, h, yaw in est_boxes(sc):
            if name == "est_cube":
                ax2.plot(*rect_xy(c, h, yaw).T, "-", color="red", lw=1.5, label="estimate")
        ax2.set_aspect("equal")
        ax2.set_title(f"cube zoom: yaw err {r['cube_yaw_deg']:.1f}°, half-extent err {r['cube_extent_err_mm']} mm", fontsize=9)
        ax2.legend(fontsize=8, loc="upper right")
    fig.suptitle("P2c perceived scene (Gemini-ER-2 boxes → SAM-2 → depth lift → association/filter → cube box fit, "
                 "shelf = known furniture model ICP). Top-down; red/blue = estimate, green dashed = GT", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    (root / "viz").mkdir(exist_ok=True)
    fig.savefig(root / "viz" / "V3_topdown_estimates.png", dpi=110)

    # ablation panel: phantom hypotheses with both defenses removed
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for k, (name, title) in enumerate((("scene.json", "full pipeline"),
                                       ("scene_noclean_nofilter.json", "no self-mask / floor band AND no 3D filter"))):
        tot = 0
        for u in sorted(d.name for d in data.iterdir() if d.is_dir()):
            sc = json.loads((data / u / name).read_text())
            for h in sc["hypotheses"]:
                if h["rejected"]:
                    continue
                c = h["centroid"]
                ax[k].plot(c[0], c[1], "o" if h["noun"] == "book" else "s", ms=4,
                           color="red" if h["noun"] == "book" else "deepskyblue" if h["noun"] == "shelf" else "orange")
                tot += 1
        ax[k].plot(0, 0, "k^", ms=9)
        ax[k].set_title(f"{title}: {tot} surviving hypotheses over 11 dev scans", fontsize=10)
        ax[k].set_aspect("equal")
        ax[k].set_xlim(-1.5, 3.0)
        ax[k].set_ylim(-1.5, 3.0)
    fig.tight_layout()
    fig.savefig(root / "viz" / "V3_ablation_hypotheses.png", dpi=110)
    print("png written")


def stage_rrd(root: Path, units: list[str]) -> None:
    import rerun as rr
    data = root / "data"
    for u in units:
        sc = json.loads((data / u / "scene.json").read_text())
        gt = json.loads((data / u / "evaluator" / "gt.json").read_text())
        rr.init(f"homeostasis_W09_P2c_{u}")
        out = root / "viz" / f"{u}_scene.rrd"
        out.parent.mkdir(exist_ok=True)
        rr.save(str(out))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        P = np.load(data / u / "fused_1cm.npz")["points"]
        z = np.clip(P[:, 2] / 1.0, 0, 1)
        cols = (np.stack([z, 0.6 * np.ones_like(z), 1 - z], 1) * 255).astype(np.uint8)
        rr.log("world/map/fused_1cm", rr.Points3D(P, colors=cols, radii=0.004), static=True)
        for tag, boxes, col in (("estimate", est_boxes(sc), None), ("evaluator_gt", gt_boxes(gt), (0, 255, 0))):
            rr.log(f"world/{tag}", rr.Boxes3D(
                centers=[c for _, c, _, _ in boxes], half_sizes=[h for _, _, h, _ in boxes],
                quaternions=[rr.Quaternion(xyzw=[0, 0, math.sin(y / 2), math.cos(y / 2)]) for _, _, _, y in boxes],
                colors=[col or ((255, 40, 40) if "cube" in n else (40, 160, 255)) for n, _, _, _ in boxes],
                labels=[n for n, _, _, _ in boxes]), static=True)
        hy = sc["hypotheses"]
        rr.log("world/hypotheses", rr.Points3D([h["centroid"] for h in hy], radii=0.03,
                                               colors=[(255, 200, 0) if h["rejected"] else (255, 255, 255) for h in hy],
                                               labels=[f"{h['noun']} v{h['n_views']}{' REJ' if h['rejected'] else ''}" for h in hy]),
               static=True)
        if sc.get("goal"):
            rr.log("world/goal", rr.TextLog(f"goal: on({', '.join(sc['goal']['args'])}) bound to {sc['goal']['bound']}"), static=True)
        print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["png", "rrd"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--units", nargs="*", default=["N_seed0", "S_corner_a"])
    a = ap.parse_args()
    stage_png(a.root) if a.stage == "png" else stage_rrd(a.root, a.units)


if __name__ == "__main__":
    main()
