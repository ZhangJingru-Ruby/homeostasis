"""V9-0: MC-v1 manipulation-contract schematic (valid vs invalid placements). SCHEMATIC, not data.

Side view (shelf frame y-z) of boards 2 and 3; the 5 mm release band is drawn exaggerated. Each case cites the run
where it was observed (E1, evaluator AABB logs) so the figure stays tied to evidence.
Usage: f_viz_contract.py --out <png>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
GOOD, WARN, SERIOUS, CRIT = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"
BOARD, BAND = "#8a8780", "#cfe6cf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fig = plt.figure(figsize=(13, 6.2), facecolor=SURF)
    ax = fig.add_axes([0.03, 0.08, 0.56, 0.80], facecolor=SURF)
    D, H, SP = 25.4, 1.27, 25.4  # cm: board depth, thickness, spacing (Shelf3D defaults)
    ax.add_patch(Rectangle((-D / 2, -H), D, H, color=BOARD))
    ax.add_patch(Rectangle((-D / 2, SP - H), D, H, color=BOARD))
    ax.add_patch(Rectangle((-D / 2, 0), D, 1.6, color=BAND, lw=0))  # 0-5 mm band, exaggerated x3
    ax.text(D / 2 + 0.4, -0.7, "board 2 (target, link 2)", color=INK2, fontsize=9, va="center")
    ax.text(D / 2 + 0.4, SP - 0.7, "board 3 (open top board)", color=INK2, fontsize=9, va="center")
    ax.text(D / 2 + 0.4, 2.6, "release band 0-5 mm (drawn 3x)", color=INK2, fontsize=8, va="center")

    def cube(x, z, w, h, col, label, num):
        ax.add_patch(Rectangle((x, z), w, h, fill=False, ec=col, lw=2.2))
        ax.text(x + w / 2, z + h / 2, num, color=col, fontsize=12, ha="center", va="center", weight="bold")
        ax.text(x + w / 2, z + h + 0.5, label, color=INK, fontsize=8.5, ha="center", va="bottom")

    cube(-9.0, 0.35, 5, 10, GOOD, "valid", "1")                  # standing book, gap in band, inside footprint
    cube(-2.5, 3.6, 5, 10, WARN, "too high", "2")                # gap > 5 mm: release refused
    cube(4.0, -0.9, 5, 10, CRIT, "path into board", "3")        # below top: KinDER reverts step
    cube(-18.0, -4.0, 5, 10, SERIOUS, "front face", "4")         # center outside footprint, touches front face
    cube(-3.0, SP + 0.1, 5, 10, SERIOUS, "wrong layer", "5")
    ax.add_patch(FancyArrowPatch((-25, 15.5), (-14.5, 15.5), arrowstyle="-|>", mutation_scale=14, color=INK2))
    ax.text(-25, 16.3, "insertion from the front (-y)", color=INK2, fontsize=8.5)
    ax.set_xlim(-26, 26)
    ax.set_ylim(-6, SP + 13)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Shelf3D layer-2 placement: side view (schematic)", loc="left", color=INK, fontsize=12)

    tx = fig.add_axes([0.60, 0.08, 0.39, 0.80], facecolor=SURF)
    tx.axis("off")
    rows = [
        ("1", GOOD, "PASS strict_clean", "gap in [-0.5, 5] mm, centre inside board-2 footprint,\nno reverts, no penetration, arm above floor",
         "E1 ctrl: gap 0.44 mm"),
        ("2", WARN, "FAIL release_refused", "gap > 5 mm: KinDER refuses to open\n(official: fail)", "E1 z+5: 0/3; E3 iid 1 mm: 9/20"),
        ("3", CRIT, "FAIL collision_reverted", "planned path enters the board; KinDER silently\nreverts the step, then accepts release\n(official: SUCCESS)",
         "E1 z-3: 2 reverts, 3/3 official"),
        ("4", SERIOUS, "FAIL released_off_target", "within 5 mm of the board FRONT face, centre\noutside footprint (official: SUCCESS)",
         "E1 s-10 seed 0: margin -30 mm"),
        ("5", SERIOUS, "FAIL wrong layer", "open top board: cube z > 0.224 m suffices\nfor goal_reached (official: SUCCESS)",
         "S2 F3 (source: shelf3d.goal_reached)"),
    ]
    y = 0.98
    tx.text(0.0, 1.03, "MC-v1 checks (evaluator-only, frozen 2026-11-19)", color=INK, fontsize=11, weight="bold",
            transform=tx.transAxes)
    for num, col, head, body, ev in rows:
        tx.text(0.0, y, num, color=col, fontsize=13, weight="bold", transform=tx.transAxes, va="top")
        tx.text(0.06, y, head, color=INK, fontsize=10, weight="bold", transform=tx.transAxes, va="top")
        tx.text(0.06, y - 0.055, body, color=INK2, fontsize=8.6, transform=tx.transAxes, va="top")
        tx.text(0.06, y - 0.055 - 0.032 * (body.count("\n") + 1), "observed: " + ev, color=INK2, fontsize=8,
                style="italic", transform=tx.transAxes, va="top")
        y -= 0.205
    fig.text(0.03, 0.025, "Geometric support proxy in a kinematic simulator (no gravity, no contact forces): "
             "'valid' is not a physical-stability proof. Source: eval/manipulation_contract.py (MC-v1).",
             color=INK2, fontsize=8)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main()
