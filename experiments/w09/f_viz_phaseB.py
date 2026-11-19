"""V9-B1: guarded-descent release (GDR) vs BASE under MC-v1, from saved Phase B results (no re-run).

Panel a: held-out E3 configs (seeds 10-19, iid depth noise), strict_clean per arm. Panel b: dev privileged belief
cells (seeds 0-2) ordered by the vertical belief error dz, with each arm's pre-registered clean window.
Usage: f_viz_phaseB.py --dev <results_dev.json> --heldout <results_heldout.json> --out <png>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"BASE": "#2a78d6", "GDR0": "#eb6834", "GDR3": "#1baf7a"}
LABEL = {"BASE": "BASE (open-loop place, P3)", "GDR0": "GDR0 (plan unchanged + guarded descent)",
         "GDR3": "GDR3 (place +3 mm + guarded descent)"}
DEV = [("z-4", -4), ("z-2", -2), ("hx-2", -2), ("ctrl", 0), ("z+3", 3), ("hx+3", 3), ("z+6", 6), ("z+10", 10),
       ("z+20", 20)]


def bars(ax, groups, data, xt):
    w = 0.26
    for i, arm in enumerate(COL):
        for j, g in enumerate(groups):
            t = data[g][arm]
            v = t["strict"] / t["n"]
            x = j + (i - 1) * (w + 0.02)
            ax.bar(x, v, w, color=COL[arm], label=LABEL[arm] if j == 0 else None, zorder=2)
            ax.text(x, v + 0.015, f"{t['strict']}/{t['n']}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(groups)), xt, color=INK2, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"], color=INK2, fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(length=0)
    ax.set_facecolor(SURF)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev, held = json.loads(a.dev.read_text())["table"], json.loads(a.heldout.read_text())["table"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.6]})
    hg = ["iid0", "iid1", "iid2", "iid5"]
    bars(ax1, hg, held, ["0", "1 mm", "2 mm", "5 mm"])
    ax1.set_xlabel("depth noise sigma (iid)", color=INK2, fontsize=9)
    ax1.set_title("a  Held-out (seeds 10-19, perceived R2): strict_clean", loc="left", color=INK, fontsize=11)
    bars(ax2, [g for g, _ in DEV], dev, [f"{g}\n({dz:+d} mm)" if dz else "ctrl\n(0)" for g, dz in DEV])
    ax2.set_xlabel("planner belief error (dev seeds 0-2, privileged R1); dz = vertical place-height error", color=INK2,
                   fontsize=9)
    ax2.set_title("b  Dev: strict_clean by belief error (pre-registered windows, 81/81 predictions match)", loc="left",
                  color=INK, fontsize=11)
    h, lab = ax2.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=3, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.text(0.01, 0.015,
             "MC-v1 strict_clean = released on board 2 (gap -0.5..5 mm, centre in footprint), 0 reverts, no penetration, "
             "arm above floor. GDR = after a refused release, descend 4 mm and retry (max 40 mm), using only the robot's "
             "own grasp state.\nKinematic-sim proxy of contact-triggered release, not force control. Held-out GDR failures: "
             "8 = pick-phase collisions at 5 mm noise (same plan as BASE); 1 = descent blocked (GDR0 1 mm).",
             color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.27, wspace=0.12)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main()
