"""G0 visualization evidence (addendum A6). Every figure is a PRIVILEGED FEASIBILITY DIAGNOSTIC; captions say so.

  V-G0a  multi-object RGB-D contact sheet (D6r2 scan frames, o2/o3, seeds 0-2; best view per cube)
  V-G0b  selective MOVE GIF/MP4 -> produced by g0_moves.py (runs/critical/g03_o2_s0_cube1_L3/move.{gif,mp4}); not rebuilt
  V-G0c  destination-specific placement comparison (L2 / L3 / L4, seed 0, fixed shelf camera, requested board outlined)
  V-G0d  consecutive-MOVE state-continuity trace (runs/critical/g06_o2_s0_new_c1L3_c0L3/traj.npz)
  V-G0e  human proxy in actual robot camera frames (runs/g07/A, B)
  python experiments/w11/g0/g0_viz.py --g0 <G0>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]
SERIES = {"cube0": "#2a78d6", "cube1": "#eb6834", "cube2": "#1baf7a"}  # validated categorical slots 1-3 (light)
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
TAG = "privileged feasibility diagnostic"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK})
    return plt


def depth_img(d):
    d = np.asarray(d, dtype=np.float32)
    lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


def v_g0a(g0: Path, out: Path) -> None:
    plt = _plt()
    runs = [(n, s) for n in (2, 3) for s in (0, 1, 2)]
    fig, axes = plt.subplots(len(runs), 6, figsize=(15, 2.0 * len(runs)))
    for r, (n, s) in enumerate(runs):
        d = g0 / "frames" / f"o{n}_seed{s}"
        vis = json.loads((d / "visibility.json").read_text())
        for k, cube in enumerate(["cube0", "cube1", "cube2"]):
            a_rgb, a_d = axes[r, 2 * k], axes[r, 2 * k + 1]
            for ax in (a_rgb, a_d):
                ax.set_xticks([]); ax.set_yticks([])
            if cube not in vis["per_cube"]:
                a_rgb.axis("off"); a_d.axis("off")
                continue
            pc = vis["per_cube"][cube]
            z = np.load(d / "views" / f"{pc['best_view']}.npz")
            a_rgb.imshow(z["rgb"]); a_d.imshow(depth_img(z["depth"]), cmap="gray")
            a_rgb.set_title(f"o{n} s{s} {cube}: {pc['best_view']}", fontsize=6.5, color=INK)
            a_d.set_title(f"depth | {pc['n_views_visible']}/64 views, max {pc['max_pixels']} px", fontsize=6.5, color=INK2)
            for sp_ in a_rgb.spines.values():
                sp_.set_edgecolor(SERIES[cube]); sp_.set_linewidth(2)
    fig.suptitle("V-G0a  Shelf3D-o2/o3 frozen D6r2 scan: best robot RGB-D view per cube (seeds 0-2). "
                 f"{TAG}; pixel counts from evaluator-only segmentation; no detector run.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "V-G0a_contact_sheet.png", dpi=110)
    plt.close(fig)


def _shelf_cam(inner):
    import pybullet as p
    sx, sy, _ = inner.config.shelf_pose.position
    view = p.computeViewMatrix([sx - 0.35, sy - 1.25, 0.75], [sx, sy, 0.5], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(55, 4 / 3, 0.05, 6.0)
    return view, proj, 480, 360


def _project(pts, view, proj, w, h):
    V = np.array(view).reshape(4, 4).T
    P = np.array(proj).reshape(4, 4).T
    X = np.c_[np.asarray(pts), np.ones(len(pts))] @ (P @ V).T
    X = X[:, :3] / X[:, 3:4]
    return np.c_[(X[:, 0] + 1) / 2 * w, (1 - X[:, 1]) / 2 * h]


def v_g0c(g0: Path, out: Path) -> dict:
    """Re-executes the seed-0 MOVE cube1 -> L2 / L3 / L4 (same code path as G0.4) and renders a fixed shelf view."""
    import pybullet as p
    import shelfplus as sp
    from homeostasis.planning.place_refinement import GDRParams, GDR_DEFAULTS
    plt = _plt()
    sp.apply_layer_place_patch()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    summary = {}
    for ax, board in zip(axes, (1, 2, 3)):
        env = sp.make_env(2)
        obs, info = env.reset(seed=0)
        inner = sp.inner_env(env)
        mon = sp.MultiObjectMonitor(env)
        rec, obs, info = sp.execute_move(env, obs, info, mon, "cube1", board, 0, gdr=GDRParams.from_dict(GDR_DEFAULTS))
        view, proj, w, h = _shelf_cam(inner)
        _, _, px, _, _ = p.getCameraImage(w, h, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL,
                                          physicsClientId=inner.physics_client_id)
        ax.imshow(np.asarray(px, dtype=np.uint8).reshape(h, w, 4)[:, :, :3])
        lo, hi = p.getAABB(inner._shelf_id, board, physicsClientId=inner.physics_client_id)
        top = hi[2]
        corners = [[lo[0], lo[1], top], [hi[0], lo[1], top], [hi[0], hi[1], top], [lo[0], hi[1], top], [lo[0], lo[1], top]]
        uv = _project(corners, view, proj, w, h)
        ax.plot(uv[:, 0], uv[:, 1], color=SERIES["cube1"], lw=2)
        e = rec["eval"]
        g = e["A1e_mc_v1_dest"]["final"]["bottom_minus_board2_top_mm"]
        ax.set_title(f"requested {sp.BOARDS[board]} -> measured region {e['A1b_destination']['target_region']}\n"
                     f"gap {g} mm | cube0 max disp {e['A1c_nontarget']['nontargets']['cube0']['max_translation_mm']} mm | "
                     f"strict(W09 window) {e['selective_strict']}", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        summary[sp.BOARDS[board]] = {"region": e["A1b_destination"]["target_region"], "gap_mm": g,
                                     "selective_strict": e["selective_strict"],
                                     "plan_actions_sha256": rec["plan_actions_sha256"]}
        env.close()
    fig.suptitle("V-G0c  Destination-specific placement, seed 0, MOVE(cube1 -> layer); orange outline = requested board top. "
                 f"{TAG}; fixed evaluator camera (not a robot camera).", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "V-G0c_destinations.png", dpi=120)
    plt.close(fig)
    return summary


def v_g0d(g0: Path, out: Path) -> None:
    plt = _plt()
    run = g0 / "runs" / "critical" / "g06_o2_s0_new_c1L3_c0L3"
    t = np.load(run / "traj.npz")
    res = json.loads((run / "result.json").read_text())
    n, P, names, held = t["n"], t["poses"], [str(x) for x in t["names"]], [str(x) for x in t["held"]]
    b = res["moves"][0]["last_step"]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.2), sharex=True)
    for ax, k, lab in zip(axes, (0, 1, 2), ("x (m)", "y (m)", "z (m)")):
        for j, c in enumerate(names):
            ax.plot(n, P[:, j, k], color=SERIES[c], lw=2)
        ends = sorted((float(P[-1, j, k]), c) for j, c in enumerate(names))
        span = float(P[:, :, k].max() - P[:, :, k].min()) or 1.0
        ys = [ends[0][0]]
        for v, _ in ends[1:]:
            ys.append(max(v, ys[-1] + 0.12 * span))  # nudge apart colliding end labels
        for (v, c), y in zip(ends, ys):
            ax.text(n[-1] + 6, y, c, color=INK2, fontsize=7, va="center")
        ax.axvline(b, color=INK2, lw=1, ls="--")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for c in names:
            on = np.array([h == c for h in held])
            if on.any():
                ax.fill_between(n, ax.get_ylim()[0], ax.get_ylim()[1], where=on, color=SERIES[c], alpha=0.08, lw=0)
    m0, m1 = res["moves"]
    axes[0].set_title(f"V-G0d  Two MOVEs in one env instance, no reset (seed 0): MOVE1 cube1->L3 | MOVE2 cube0->L3\n"
                      f"(dashed = boundary, step {b}). Shading = held object (sim grasp state).\n"
                      f"end(MOVE1) vs start(MOVE2) max|diff| = {m1['A1d_continuity']['prev_end_vs_pre_plan']['max_abs_diff']}; "
                      f"planning touched real env: {m1['planning_vs_real_env']['max_abs_diff']}; non-target max disp "
                      f"{m0['eval']['A1c_nontarget']['nontargets']['cube0']['max_translation_mm']} / "
                      f"{m1['eval']['A1c_nontarget']['nontargets']['cube1']['max_translation_mm']} mm. {TAG}.", fontsize=7)
    axes[-1].set_xlabel("env step (both MOVEs, one instance)")
    fig.tight_layout()
    fig.savefig(out / "V-G0d_continuity.png", dpi=130)
    plt.close(fig)


def v_g0e(g0: Path, out: Path) -> None:
    plt = _plt()
    A = json.loads((g0 / "runs" / "g07" / "result_A.json").read_text())
    best = sorted([v for v in A["views"] if v["pixels"]["proxy"] > 0], key=lambda v: -v["pixels"]["proxy"])
    picks = [next(v for v in best if v["camera"] == "base")] + [v for v in best if v["camera"] == "wrist"][:2]
    fig, axes = plt.subplots(1, 5, figsize=(16, 2.9))
    for ax, v in zip(axes[:3], picks):
        z = np.load(g0 / "runs" / "g07" / "A" / "views" / f"DESK_{v['view']}.npz")
        ax.imshow(z["rgb"])
        ax.set_title(f"DESK | {v['view']}\nproxy {v['pixels']['proxy']} px (evaluator seg.)", fontsize=7)
    for ax, cam in zip(axes[3:], ("base", "wrist")):
        z = np.load(g0 / "runs" / "g07" / "A" / "views" / f"SHELF_SIDE_postscan_{cam}.npz")
        ax.imshow(z["rgb"])
        ax.set_title(f"after teleport to SHELF_SIDE | {cam}\nproxy {A['post_scan_shelf_side_pixels'][cam]['proxy']} px "
                     "(out of view: negative case)", fontsize=7)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"V-G0e  Human proxy (humanoid.urdf x0.25, 1.62 m, kinematic teleport) in the robot's own base/wrist "
                 f"cameras, seed 0. Visible in {len(A['proxy_visible_views_desk'])}/64 D6r2 views at DESK. Proxy is NOT in "
                 f"KinDER's collision set. {TAG}; no detector run.", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "V-G0e_human_proxy.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", type=Path, required=True)
    a = ap.parse_args()
    out = a.g0 / "viz"
    out.mkdir(parents=True, exist_ok=True)
    v_g0a(a.g0, out)
    v_g0d(a.g0, out)
    v_g0e(a.g0, out)
    s = v_g0c(a.g0, out)
    (out / "V-G0c_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
