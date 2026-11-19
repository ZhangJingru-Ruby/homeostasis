"""V9-A planner comparison chart + V9-C placement failure anatomy, from saved Phase D results only (no re-run).

V9-A: per input mode (privileged R1 / perceived R2), the MC-v1 stage funnel per arm, explicit n.
V9-C: measured release gap at the first release attempt vs the outcome, per arm and mode, with KinDER's 0-5 mm band.
Usage: f_viz_d.py --report <d_eval.json> --out-a <png> --out-c <png> --title-suffix "<seeds, SHA>"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ARMS = {"K": ("#2a78d6", "K: KinDER bilevel"), "K+GDR0": ("#eb6834", "K + GDR0 (exec. layer)"),
        "H-sym": ("#1baf7a", "H-sym: cuTAMP, margin-compensated"), "H-nat": ("#eda100", "H-nat: cuTAMP, native margins"),
        "H-nat+GDR0": ("#e87ba4", "H-nat + GDR0 (exec. layer)")}  # reference palette slots 1-5 in bar order
STAGES = [("plan_found", "plan\nfound"), ("grasp_success", "grasp"), ("carry_success", "carry to\nlayer 2"),
          ("release_success", "release"), ("on_target_layer", "on target\nlayer"), ("strict_clean", "STRICT\nclean"),
          ("official", "official\nKinDER")]
MODES = {"R1": "D1 privileged state", "R2": "D2 perceived state (P2c scan, cached detections)"}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(length=0, colors=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)


def fig_a(rep: dict, out: Path, suffix: str) -> None:
    t = rep["table"]
    modes = [m for m in MODES if any(k.endswith("|" + m) for k in t)]
    fig, axes = plt.subplots(len(modes), 1, figsize=(13, 4.6 * len(modes) + 0.6), facecolor=SURF, squeeze=False)
    arms = [a for a in ARMS if any(k.startswith(a + "|") for k in t)]
    w = 0.8 / len(arms)
    for ax, mode in zip(axes[:, 0], modes):
        style(ax)
        for i, arm in enumerate(arms):
            d = t.get(f"{arm}|{mode}")
            if not d:
                continue
            for j, (key, _) in enumerate(STAGES):
                v = d[key] / d["n"]
                x = j + (i - (len(arms) - 1) / 2) * w
                ax.bar(x, v, w * 0.92, color=ARMS[arm][0], zorder=2, label=ARMS[arm][1] if j == 0 else None,
                       hatch="//" if key == "official" else None, edgecolor=SURF if key != "official" else INK2,
                       linewidth=0.0 if key != "official" else 0.4)
                ax.text(x, v + 0.015, f"{d[key]}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.axvspan(4.5, 5.5, color="#f1efe9", zorder=0)
        ax.set_xticks(range(len(STAGES)), [s for _, s in STAGES], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.5, 1.0], ["0", "50%", "100%"], fontsize=8.5)
        n = max(t[f"{a}|{mode}"]["n"] for a in arms if f"{a}|{mode}" in t)
        ax.set_title(f"{MODES[mode]}  (n = {n} scenes per arm; bar label = count)", loc="left", color=INK, fontsize=11)
        lat = "   ".join(f"{a}: planning {t[f'{a}|{mode}']['latency_s_median']} s median, "
                         f"{t[f'{a}|{mode}']['steps_median']} env steps" for a in ("K", "H-nat") if f"{a}|{mode}" in t)
        ax.text(0.0, -0.26, lat, transform=ax.transAxes, color=INK2, fontsize=8.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(arms), frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.01, "Same TidyBot+Kinova, same KinDER Shelf3D env, same layer-2 task, same MC-v1 evaluator. "
             "Navigation is SHARED (KinDER) and excluded from planner claims; hatched = KinDER official success "
             "(accepts near-surface releases).\n" + suffix, color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.15, hspace=0.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURF)


def fig_c(rep: dict, out: Path, suffix: str) -> None:
    rows = rep["rows"]
    fig, ax = plt.subplots(figsize=(12, 5.2), facecolor=SURF)
    style(ax)
    ax.axhspan(0, 5, color="#e3f1e3", zorder=0)
    ax.text(0.02, 2.5, "KinDER release band 0-5 mm", color=INK2, fontsize=8.5, va="center",
            transform=ax.get_yaxis_transform())
    xs = {("K", "R1"): 0, ("H-sym", "R1"): 1, ("H-nat", "R1"): 2, ("K", "R2"): 3.5, ("H-sym", "R2"): 4.5,
          ("H-nat", "R2"): 5.5}
    marks = {"strict_clean": ("o", "strict clean"), "release_refused": ("^", "release refused"),
             "collision_reverted": ("s", "collision reverted"), "released_off_target": ("D", "off target")}
    seen = set()
    for key, r in rows.items():
        arm, mode, seed = key.split("|")
        if (arm, mode) not in xs:
            continue
        g = r.get("gap_at_first_open_mm")
        if g is None:
            continue
        cat = r["category"]
        mk, lab = marks.get(cat, ("x", cat))
        jitter = (int(seed.replace("seed", "")) % 10 - 4.5) * 0.04
        ax.scatter(xs[(arm, mode)] + jitter, g, marker=mk, s=46, color=ARMS[arm][0], edgecolors=SURF, linewidths=1,
                   zorder=3)
        seen.add((mk, lab))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=mk, ls="", color=INK2, markersize=7, label=lab) for mk, lab in sorted(seen)]
    ax.set_xticks(list(xs.values()), ["K\nprivileged", "H-sym\nprivileged", "H-nat\nprivileged", "K\nperceived",
                                      "H-sym\nperceived", "H-nat\nperceived"], fontsize=9)
    ax.set_ylabel("cube bottom - board-2 top at first release attempt (mm)", color=INK2, fontsize=9)
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK, title="outcome (marker)",
              title_fontsize=8.5)
    n_coll = sum(1 for k, r in rows.items() if r["category"] == "never_attempted_release" and k.split("|")[0] in
                 ("K", "H-sym", "H-nat"))
    ax.set_title("V9-C  Placement failure anatomy: where each planner releases, relative to KinDER's 5 mm rule",
                 loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.05, f"Colour = arm (as in V9-A). Not plotted: {n_coll} episodes that collided (KinDER revert) "
             "before any release attempt.\nH-nat sits ~5 mm higher than H-sym = cuTAMP's 5 mm sphere padding; perceived "
             "runs add the +3.2 mm shelf-z / cube-extent bias.", color=INK2, fontsize=8)
    fig.text(0.01, 0.01, suffix, color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.23)
    fig.savefig(out, dpi=150, facecolor=SURF)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-a", type=Path, required=True)
    ap.add_argument("--out-c", type=Path)
    ap.add_argument("--title-suffix", default="")
    a = ap.parse_args()
    rep = json.loads(a.report.read_text())
    fig_a(rep, a.out_a, a.title_suffix)
    if a.out_c:
        fig_c(rep, a.out_c, a.title_suffix)


if __name__ == "__main__":
    main()
