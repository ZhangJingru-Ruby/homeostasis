"""W09 viz V1 (plan 2.0 §5): pipeline diagram with the privilege boundary and repo ownership (matplotlib, static PNG).

Edge rule (CONTEXT/ARCHITECTURE.md): solid = validated at the stated scope, dashed = implemented without integration
validation, dotted = proposed. Usage: python experiments/w09/s1_v1_diagram.py --out <S1>/viz --sha <short sha>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
OURS, PRPL, EXT = "#2a78d6", "#52514e", "#eb6834"  # border colors = repo ownership


def box(ax, x, y, w, h, title, sub, owner, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#ffffff",
                                edgecolor=owner, lw=2, ls=ls))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.8, color=INK2, linespacing=1.25)
    return (x, y, w, h)


def edge(ax, a, b, ls="-", label=None, side="h", color=INK2):
    (ax0, ay0, aw, ah), (bx0, by0, bw, bh) = a, b
    if side == "h":
        p0, p1 = (ax0 + aw, ay0 + ah / 2), (bx0, by0 + bh / 2)
    elif side == "down":
        p0, p1 = (ax0 + aw / 2, ay0), (bx0 + bw / 2, by0 + bh)
    else:
        p0, p1 = (ax0 + aw / 2, ay0 + ah), (bx0 + bw / 2, by0)
    ax.annotate("", p1, p0, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "ls": ls,
                                        "shrinkA": 2, "shrinkB": 2})
    if label:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.12, label, ha="center", fontsize=7.5, color=INK2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(15, 7.4), facecolor=SURF)
    ax.set_facecolor(SURF)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    W, H, y = 1.75, 1.15, 3.55
    scan = box(ax, 0.3, y, W, H, "Scan", "D6r2: base sweep +\nwrist look-up; RGB-D,\nrobot self-mask", OURS)
    det = box(ax, 2.45, y, W, H, "Detect", "Gemini-ER-2-preview\n+ SAM-2 (pixi env)\ncached or fresh (paid)", EXT)
    scene = box(ax, 4.6, y, W, H, "Scene", "P2c v1.1: cube box fit,\nshelf = D3a dims + ICP\n+ front rule", OURS)
    state = box(ax, 6.75, y, W, H, "State", "perceived obs + config\n(robot fields only\nfrom the obs)", OURS)
    plan = box(ax, 8.9, y, W, H, "Plan", "KinDER bilevel planner\n(SESAME) + D1 patch\n(runtime, ours)", PRPL)
    exe = box(ax, 11.05, y, W, H, "Execute", "open loop in the\nKinDER Shelf3D sim", PRPL)
    ev = box(ax, 13.1, 1.0, 1.75, H, "Evaluate", "kinder_probe: reverts,\nrelease gap, on_top,\nclean (evaluator only)", OURS)
    env = box(ax, 5.2, 5.85, 4.6, 1.05, "KinDER Shelf3D env (pinned, read-only)", "RGB-D render, idealized proprioception, "
              "kinematic execution\n5 mm release rule, collision revert", PRPL)
    for s_, t_ in ((scan, det), (det, scene), (scene, state), (state, plan), (plan, exe)):
        edge(ax, s_, t_)
    ax.annotate("", (scan[0] + W / 2, y + H), (env[0], env[1] + 0.5),
                arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.6, "connectionstyle": "arc3,rad=0.25"})
    ax.annotate("", (env[0] + env[2], env[1] + 0.5), (exe[0] + W / 2, y + H),
                arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.6, "connectionstyle": "arc3,rad=0.25"})
    ax.text(3.0, 6.1, "RGB-D + proprioception", fontsize=8, color=INK2)
    ax.text(10.6, 6.1, "actions", fontsize=8, color=INK2)
    # privilege boundary
    ax.plot([0.2, 14.9], [2.75, 2.75], color="#d03b3b", lw=1.4, ls=(0, (6, 4)))
    ax.text(0.25, 2.85, "estimator side (above): no simulator truth", fontsize=8.5, color="#d03b3b", va="bottom")
    ax.text(0.25, 2.62, "evaluator / privileged side (below)", fontsize=8.5, color="#d03b3b", va="top")
    gt = box(ax, 0.3, 1.0, 2.3, H, "Evaluator truth", "gt.json, oracle masks,\ntrue post-scan obs", PRPL)
    r1 = box(ax, 6.75, 1.0, W, H, "R1 privileged obs", "reference arm only\n(crosses the boundary)", PRPL)
    edge(ax, r1, plan, side="up", color=MUTED)
    edge(ax, exe, ev, side="down")
    ax.annotate("", (gt[0] + gt[2] + 0.05, gt[1] + H / 2), (scene[0] + 0.2, y), arrowprops={
        "arrowstyle": "-|>", "color": MUTED, "lw": 1.2})
    ax.text(2.75, 1.95, "scored against truth\n(evaluator only)", fontsize=7.5, color=MUTED)
    # hooks and proposed
    cut = box(ax, 8.9, 1.0, W, H, "cuTAMP (TiPToP)", "second planner,\nFranka, plan-only?", EXT, ls=":")
    edge(ax, state, cut, side="down", ls=":", color=MUTED)
    ax.text(4.65, 5.05, "E3 depth_noise hook (dashed: smoke only)", fontsize=7.8, color=INK2)
    ax.annotate("", (scene[0] + W / 2, y + H), (scene[0] + W / 2, 5.0), arrowprops={"arrowstyle": "-|>", "color": INK2,
                                                                                     "lw": 1.3, "ls": "--"})
    ax.text(11.5, 4.78, "E2 env_overrides\n(dashed: smoke only)", fontsize=7.8, color=INK2)
    ax.annotate("", (env[0] + env[2] - 0.2, env[1]), (11.3, 5.2), arrowprops={"arrowstyle": "-|>", "color": INK2,
                                                                             "lw": 1.3, "ls": "--"})
    ax.text(state[0] + W / 2, y - 0.12, "+ E1 belief deltas (S1 A2)", fontsize=7.6, color=INK2, ha="center", va="top")
    # legend
    lx, ly = 0.3, 0.25
    for i, (c, lab) in enumerate(((OURS, "homeostasis (ours)"), (PRPL, "PRPL KinDER / baselines (read-only)"),
                                  (EXT, "TiPToP env / external API"))):
        ax.add_patch(FancyBboxPatch((lx + i * 3.6, ly), 0.35, 0.22, boxstyle="round,pad=0.01", facecolor="#ffffff",
                                    edgecolor=c, lw=2))
        ax.text(lx + i * 3.6 + 0.45, ly + 0.11, lab, fontsize=8.5, color=INK2, va="center")
    ax.text(11.2, ly + 0.11, "edges: solid = validated · dashed = implemented · dotted = proposed", fontsize=8.5,
            color=INK2, va="center")
    ax.set_title("V1 · W09 closed loop as one run_episode(EpisodeConfig): stages, privilege boundary, repo ownership",
                 loc="left", color=INK, fontsize=12.5)
    fig.text(0.01, 0.005, f"homeostasis {a.sha}. Validated scope: one static scene, one object, default shelf, idealized "
             "depth and proprioception (P3 held-out 10/10; S1 regression 65/65 byte-identical). "
             "Not an approved architecture version.", fontsize=7.8, color=MUTED)
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "V1_pipeline.png", dpi=160, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
