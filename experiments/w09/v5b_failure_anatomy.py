"""W09 viz safety pack V5b: anatomy of the pre-registered R2f failure (P3 dev, frozen v1.0 + unpatched planner).

1. diag  (venv): re-runs P3's single-factor diagnosis, planning only, UNPATCHED planner, privileged state after the
   cached D6r2 scan replay, dev seeds 0-2. Factors taken from the frozen v1.0 dev estimate (scene_v10.json):
     z_only   shelf z = v1.0 estimate, yaw 0
     yaw_only shelf z = true, quat = v1.0 estimate (yaw -pi)
   Shelf pose goes into the obs AND the planner-sim config (as R2f did). Real env = default. Writes diag.json.
2. plot (venv): two panels -> V5b_failure_anatomy.png
   (a) layer-2 cross-section to scale (mm): true board, believed board, unpatched and D1-patched place heights,
       KinDER release window; g0 from E1.
   (b) top view: the place skill's base target for shelf yaw 0 vs -pi (planner's own function, place params = 0).
Usage: python experiments/w09/v5b_failure_anatomy.py {diag|plot} --out <dir>
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "w09")]
from p3_run import AGENT_KWARGS, ENV_ID, NUM_OBJECTS  # noqa: E402

W09 = ROOT.parents[1] / "weeks" / "W09_2026-11-23_perception-integration" / "experiments"
P3_DEV = W09 / "P3" / "dev"
E1 = W09 / "E1"


def v10_shelf(seed: int) -> dict:
    return json.loads((P3_DEV / "data" / f"seed{seed}" / "scene_v10.json").read_text())["shelf"]["pose"]


def plan_only(job) -> dict:
    import kinder
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from pybullet_helpers.geometry import Pose
    from homeostasis.perception.perceived_state import field_index

    seed, factor = job["seed"], job["factor"]
    base = Shelf3DEnvConfig()
    v10 = v10_shelf(seed)
    pos, quat = list(base.shelf_pose.position), tuple(base.shelf_pose.orientation)
    if factor == "z_only":
        pos[2] = v10["position"][2]
    elif factor == "yaw_only":
        quat = tuple(v10["quat_xyzw"])
    kinder.register_all_environments()
    env = kinder.make(ENV_ID, render_mode="rgb_array")
    try:
        assert env.unwrapped._object_centric_env.config == base
        obs, info = env.reset(seed=seed)
        for a in np.load(P3_DEV / "data" / f"seed{seed}" / "scan_actions.npy"):
            obs, *_ = env.step(a)
        idx = field_index(env.observation_space)
        plan_obs = np.array(obs, copy=True)
        for k, v in zip(("pose_x", "pose_y", "pose_z"), pos):
            plan_obs[idx[("shelf", k)]] = v
        for k, v in zip(("pose_qx", "pose_qy", "pose_qz", "pose_qw"), quat):
            plan_obs[idx[("shelf", k)]] = v
        config = Shelf3DEnvConfig(shelf_pose=Pose(tuple(pos), quat))
        models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                                num_objects=NUM_OBJECTS, config=config)
        agent = BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)
        try:
            agent.reset(plan_obs, info)
            out = {"plan_found": True}
        except BaseException as e:  # noqa: BLE001
            out = {"plan_found": False, "exception": f"{type(e).__name__}: {e}"[:200]}
    finally:
        env.close()
    return {"seed": seed, "factor": factor, "planner": "unpatched", "shelf_pos": pos, "shelf_quat": list(quat), **out}


def diag(out: Path) -> None:
    jobs = [{"seed": s, "factor": f} for f in ("z_only", "yaw_only") for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        res = pool.map(plan_only, jobs)
    for r in res:
        print(r["factor"], r["seed"], r["plan_found"], r.get("exception", ""))
    (out / "V5b_diag.json").write_text(json.dumps(res, indent=1))


def plot(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_models.kinematic3d.utils import get_target_robot_pose_from_parameters
    from pybullet_helpers.geometry import SE2Pose
    from scipy.spatial.transform import Rotation

    INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
    BLUE, RED, GRAY = "#2a78d6", "#d03b3b", "#c3c2b7"
    cfg = Shelf3DEnvConfig()
    s, h, z0 = cfg.shelf_spacing, cfg.shelf_height, cfg.shelf_pose.position[2]
    diag_res = json.loads((out / "V5b_diag.json").read_text())
    g0 = float(np.mean(list(json.loads((E1 / "results.json").read_text())["g0_release_gap_mm"].values())))
    zb = v10_shelf(0)["position"][2]
    top_true = (z0 + 2 * (s + h) + h / 2) * 1000
    top_bel = top_true + (zb - z0) * 1000
    cube_unp = top_true + g0                    # unpatched place height ignores shelf z
    cube_d1 = cube_unp + (zb - z0) * 1000       # D1: place height follows the believed shelf z

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in (a, b):
        ax.set_facecolor(SURF)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRAY)
        ax.tick_params(colors=INK2, labelsize=9)
    # (a) cross-section
    a.add_patch(Rectangle((0, top_true - h * 1000), 10, h * 1000, facecolor="#e1e0d9", edgecolor=INK2, lw=1))
    a.add_patch(Rectangle((0, top_bel - h * 1000), 10, h * 1000, facecolor="none", edgecolor=RED, lw=1.2, ls="--"))
    a.add_patch(Rectangle((0, top_true), 10, 5.0, facecolor="none", edgecolor=MUTED, hatch="..", lw=0))
    a.axhline(top_true + 5.0, color=MUTED, lw=0.8, ls=":")
    for y, col, lab in ((cube_unp, RED, f"unpatched place: cube bottom {cube_unp - top_bel:+.1f} mm vs believed top\n"
                                         f"→ inside the believed board → collision → no plan"),
                        (cube_d1, BLUE, f"D1 place: cube bottom {cube_d1 - top_bel:+.2f} mm vs believed top,\n"
                                        f"{cube_d1 - top_true:+.1f} mm vs true top → released (< 5 mm)")):
        a.plot([2.5, 7.5], [y, y], color=col, lw=2.5, solid_capstyle="butt")
        a.text(10.3, y, lab, color=INK, fontsize=8.5, va="center")
    a.text(10.3, top_true - 4, f"true layer-2 board (top {top_true:.2f} mm)", color=INK2, fontsize=8.5, va="center")
    a.text(10.3, top_bel - 9.5, f"believed board, frozen v1.0 shelf z {zb * 1000:.1f} mm\n(true {z0 * 1000:.1f} mm; +{(zb - z0) * 1000:.1f} mm)",
           color=RED, fontsize=8.5, va="center")
    a.text(10.3, top_true + 5.6, "KinDER release window (≤ 5 mm above a surface)", color=MUTED, fontsize=8.5, va="bottom")
    a.set_xlim(0, 32)
    a.set_ylim(top_true - 16, top_true + 9)
    a.set_xticks([])
    a.set_ylabel("height (mm), to scale", color=INK2, fontsize=10)
    a.set_title("(a) shelf z +3.1 mm: the unpatched place target is inside the believed board", loc="left",
                color=INK, fontsize=10.5)
    # (b) top view
    sx, sy = cfg.shelf_pose.position[:2]
    w, d = cfg.shelf_width, cfg.shelf_depth
    b.add_patch(Rectangle((sx - w / 2, sy - d / 2), w, d, facecolor="#e1e0d9", edgecolor=INK2, lw=1))
    b.text(sx, sy, "shelf (true)", ha="center", va="center", fontsize=8.5, color=INK2)
    b.annotate("", (sx, sy - d / 2), (sx, sy - d / 2 - 0.35), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.2})
    b.text(sx + 0.05, sy - d / 2 - 0.3, "hard-coded world-frame place approach\n(pre-place at −0.1 m in y, fixed gripper rpy)",
           fontsize=8, color=INK2, va="center")
    for yaw, col, lab in ((0.0, BLUE, "shelf yaw 0 (v1.1): base target in front"),
                          (-np.pi, RED, "shelf yaw −π (v1.0): base target behind")):
        t = get_target_robot_pose_from_parameters(SE2Pose(sx, sy, yaw), 0.8, np.pi / 2)
        b.plot(t.x, t.y, "o", color=col, ms=11, mec=SURF, mew=2)
        b.annotate("", (t.x + 0.3 * np.cos(t.rot), t.y + 0.3 * np.sin(t.rot)), (t.x, t.y),
                   arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2})
        b.text(t.x + 0.12, t.y + (0.12 if yaw == 0 else -0.12), lab, color=INK, fontsize=8.5,
               va="top" if yaw == 0 else "bottom")
    yaw_res = [r for r in diag_res if r["factor"] == "yaw_only"]
    z_res = [r for r in diag_res if r["factor"] == "z_only"]
    k = lambda rs: f"{sum(r['plan_found'] for r in rs)}/{len(rs)} plans found"  # noqa: E731
    b.set_xlim(sx - 1.2, sx + 1.4)
    b.set_ylim(sy - 1.3, sy + 1.3)
    b.set_aspect("equal")
    b.set_xlabel("x (m)", color=INK2, fontsize=10)
    b.set_ylabel("y (m)", color=INK2, fontsize=10)
    b.set_title("(b) shelf yaw −π: the place skill parks the robot behind the shelf", loc="left", color=INK, fontsize=10.5)
    yaw_deg = np.degrees(Rotation.from_quat(v10_shelf(0)["quat_xyzw"]).as_euler("xyz")[2])
    fig.suptitle("V5b · Why the pre-registered perceived loop (R2f: frozen v1.0, unpatched planner) found no plan on 3/3 dev seeds",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.015,
             f"Single-factor re-run (unpatched planner, privileged state after the D6r2 scan, dev seeds 0–2): z only → {k(z_res)}; "
             f"yaw only (v1.0 yaw {yaw_deg:.0f}°) → {k(yaw_res)}.  g0 = {g0:.2f} mm from E1.  Place params = 0 in (b).",
             fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.12, wspace=0.12)
    fig.savefig(out / "V5b_failure_anatomy.png", dpi=170, facecolor=SURF)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["diag", "plot"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    diag(a.out) if a.phase == "diag" else plot(a.out)


if __name__ == "__main__":
    main()
