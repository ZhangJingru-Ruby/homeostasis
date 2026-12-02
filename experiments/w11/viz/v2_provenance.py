"""V2: three worlds + information provenance of the W11 closed loop, as implemented on w11-integration.
Edge style (CONTEXT/ARCHITECTURE.md): solid = validated at stated scope (execution receipt), dashed = implemented but not
integrated / structural test only, dotted = design only. Red = PRIVILEGED path (simulator truth), labelled.
  python experiments/w11/viz/v2_provenance.py --out <dir> --sha <sha>
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
PRIV, PUB, RES, EVAL = "#d03b3b", "#2a78d6", "#1baf7a", "#8a8a85"

B = {  # name: (x, y, w, h, colour, text)
    "exec": (0.02, 0.02, 0.96, 0.09, "#f1efe9", "EXECUTION WORLD  -  KinDER Shelf3D+ (2 cubes, robot, visual resident proxy): simulator truth"),
    "res": (0.02, 0.76, 0.16, 0.18, "#e8f6ef", "RESIDENT (private)\nintentions, θ, commitment,\nmemory (own sight /\nwitnessed / informed)"),
    "rgbd": (0.23, 0.60, 0.15, 0.13, "#eef4fc", "robot RGB-D\n+ FK camera pose\n(fixed poses)"),
    "vf": (0.23, 0.30, 0.15, 0.15, "#fbeeee", "vf observer\nseg-pixel gating ≥ τ\n+ sim identity\n(PRIVILEGED)"),
    "a4": (0.44, 0.86, 0.16, 0.09, "#eef4fc", "A4 instance tracker\n(identity / ambiguity sets)"),
    "a5": (0.44, 0.64, 0.16, 0.12, "#eef4fc", "A5 human detector\n(proxy-specific)\n→ human zone values"),
    "hist": (0.44, 0.38, 0.16, 0.17, "#eef4fc", "PublicHistory\nrobot's own obs + own\nactions / reports\n(schema + token tests)"),
    "trk": (0.44, 0.17, 0.16, 0.12, "#eef4fc", "A6 WorldTracker\nbelief + staleness\n+ pre-MOVE glance"),
    "polE": (0.65, 0.76, 0.14, 0.11, "#fbeeee", "E1-E reference\n(true commitment)\nPRIVILEGED diag."),
    "pol": (0.65, 0.38, 0.14, 0.17, "#eef4fc", "Policy (decides WHEN)\nNever / Immediate /\nHistory-v0 / E1 A–D /\nBeliefDwell"),
    "recon": (0.65, 0.15, 0.14, 0.13, "#f7f7f5", "PlanningSceneBuilder\nbelief + D3a priors\n(W09 R2: 1 cube only)"),
    "ev": (0.87, 0.70, 0.11, 0.24, "#f2f2f0", "EVALUATOR\nreads everything\n(truth + traces)\nA4 vector + effort;\nreal A4 evaluate()\n1794/1794"),
    "exe": (0.85, 0.38, 0.13, 0.17, "#f1efe9", "bilevel planner\n+ GDR executor\n(KinDER)\nMOVE(o, L4)"),
    "plan": (0.85, 0.15, 0.08, 0.15, "#fbeeee", "planning\nworld =\nTRUE obs\n(PRIV.)"),
}


def box(ax, k):
    x, y, w, h, c, t = B[k]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006", fc=c, ec=INK2, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, color=INK)


def anchor(k, side):
    x, y, w, h = B[k][:4]
    return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[side]


def poly(ax, pts, style="solid", col=PUB, lab=None, at=None, lw=1.4):
    ls = {"solid": "-", "dashed": (0, (5, 3)), "dotted": (0, (1, 2.5))}[style]
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=col, lw=lw, linestyle=ls)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, color=col, lw=lw, linestyle=ls))
    if lab:
        x, y = at if at else ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2 + 0.012)
        ax.text(x, y, lab, fontsize=6.6, color=col, ha="center", va="bottom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    f, ax = plt.subplots(figsize=(15, 8.4), facecolor=SURF)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for k in B:
        box(ax, k)
    poly(ax, [(0.035, 0.76), (0.035, 0.11)], col=RES, lab="resident acts\n(take / put / search)", at=(0.12, 0.25))
    poly(ax, [(0.305, 0.11), (0.305, 0.30)], col=PRIV, lab="seg ids + true placement", at=(0.24, 0.20))
    poly(ax, [(0.36, 0.11), (0.36, 0.60)], lab="render", at=(0.395, 0.50))
    poly(ax, [(0.38, 0.67), (0.44, 0.70)], lab="sg_human", at=(0.41, 0.705))
    poly(ax, [(0.305, 0.73), (0.305, 0.905), (0.44, 0.905)], style="dashed", lab="structural suite only (not in loop)",
         at=(0.36, 0.915))
    poly(ax, [(0.52, 0.64), (0.52, 0.55)], lab="human channel (Stage 3)", at=(0.565, 0.585))
    poly(ax, [(0.38, 0.40), (0.44, 0.44)], col=PRIV, lab="objects (+ human in vf)", at=(0.41, 0.455))
    poly(ax, [(0.60, 0.465), (0.65, 0.465)])
    poly(ax, [(0.52, 0.38), (0.52, 0.29)], lab="A6 runs", at=(0.545, 0.33))
    poly(ax, [(0.60, 0.23), (0.625, 0.23), (0.625, 0.40), (0.65, 0.40)])
    poly(ax, [(0.18, 0.82), (0.65, 0.82)], col=PRIV, lab="true commitment (E1-E reference only)", at=(0.41, 0.825))
    poly(ax, [(0.79, 0.465), (0.85, 0.465)], lab="WAIT/MOVE", at=(0.82, 0.475))
    poly(ax, [(0.79, 0.80), (0.835, 0.80), (0.835, 0.53), (0.85, 0.53)], col=PRIV)
    poly(ax, [(0.89, 0.11), (0.89, 0.15)], col=PRIV)
    poly(ax, [(0.89, 0.30), (0.89, 0.38)], col=PRIV, lab="plans on truth", at=(0.89, 0.32))
    poly(ax, [(0.965, 0.38), (0.965, 0.11)], lab="executes\n(563+\nfull-MOVE)", at=(0.95, 0.20))
    poly(ax, [(0.60, 0.19), (0.65, 0.19)], style="dotted", lab="not connected", at=(0.625, 0.135))
    poly(ax, [(0.79, 0.215), (0.85, 0.215)], style="dotted")
    poly(ax, [(0.85, 0.52), (0.82, 0.52), (0.82, 0.985), (0.13, 0.985), (0.13, 0.94)], col=RES,
         lab="robot report (informed) / sight (witnessed) → resident memory", at=(0.47, 0.988))
    ax.text(0.01, 1.03, "V2  Three worlds of the W11 closed loop and where every input comes from", fontsize=12.5, color=INK,
            va="top")
    leg = [("solid = validated at stated scope", "-", INK), ("dashed = implemented, not in the loop", (0, (5, 3)), INK),
           ("dotted = design only", (0, (1, 2.5)), INK), ("red = PRIVILEGED (simulator truth), labelled", "-", PRIV),
           ("blue = robot-side / public", "-", PUB), ("green = resident side", "-", RES)]
    for i, (t, ls, c) in enumerate(leg):
        ax.plot([0.05, 0.075], [0.68 - 0.028 * i] * 2, color=c, linestyle=ls, lw=1.6)
        ax.text(0.08, 0.68 - 0.028 * i, t.replace(", labelled", ""), fontsize=6.6, va="center", color=INK)
    ax.text(0.01, -0.03, "Planning world = Execution world truth in every W11 run (MOVE planning privileged); the W09 reconstructed "
            "planning path (R2) exists for one cube and is not connected to W11 beliefs. Objects: vf (privileged gating, "
            "privileged identity). Human: sensor-grounded only in sg_human runs. " f"App {a.sha}.", fontsize=7, color=INK2)
    a.out.mkdir(parents=True, exist_ok=True)
    f.savefig(a.out / "V2_three_worlds_provenance.png", dpi=130, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
