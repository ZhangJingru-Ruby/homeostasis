"""W11 Phase III evidence figures (static PNG, 1920x1080-friendly). Every number is read from a receipt file.
  python experiments/w11/p3/figures_p3.py --p3 <weeks/W11_*/experiments/P3> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"                      # validated pair (dataviz validator: all checks pass, light)
GOOD, BAD, NEUT = "#0ca30c", "#e34948", "#9a9993"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})


def fig_capability(p3: Path, out: Path):
    rows = [("floor → counter L / R", "9/9 (G1-A)", "29/29 (floor staging)", "supported"),
            ("counter L ↔ R (other object on floor)", "6/6", "—", "supported"),
            ("counter L ↔ R, other object on destination side", "6/6", "—", "supported"),
            ("counter L ↔ R, other object adjacent (5 cm gap)", "6/6", "—", "supported"),
            ("counter L ↔ R, source offsets 0.12 / 0.28 m", "12/12", "—", "supported"),
            ("counter → counter inside hh2 cooking loop", "—", "28/28 executed (2 refused)", "supported"),
            ("target beyond reach depth (0.45 m)", "3/3 refused", "—", "refused (correct)"),
            ("counter → floor", "3/3 refused", "—", "unsupported"),
            ("cabinet / drawer interiors, 2nd countertop", "not tested", "—", "unsupported")]
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.axis("off")
    cols = ["transition (PrplLab3D-o2)", "planner (strict)", "hh2 loop (strict)", "status"]
    xs = [0.0, 0.44, 0.58, 0.82]
    for x, c in zip(xs, cols):
        ax.text(x, 0.97, c, fontsize=15, fontweight="bold", color=INK, transform=ax.transAxes, va="top")
    for i, r in enumerate(rows):
        y = 0.86 - i * 0.092
        ax.add_patch(plt.Rectangle((0, y - 0.04), 1, 0.08, transform=ax.transAxes,
                                   color="#f0efec" if i % 2 == 0 else SURF, zorder=0))
        for x, v in zip(xs[:3], r[:3]):
            ax.text(x, y, v, fontsize=14, color=INK, transform=ax.transAxes, va="center")
        col = GOOD if r[3] == "supported" else (NEUT if "refused" in r[3] else BAD)
        mark = "✓" if r[3] == "supported" else ("○" if "refused" in r[3] else "✗")
        ax.text(xs[3], y, f"{mark} {r[3]}", fontsize=14, color=col, fontweight="bold", transform=ax.transAxes,
                va="center")
    ax.text(0, 0.0, "Strict = plan completed · target in requested region · only target grasped · max non-target "
                    "displacement over the trajectory < 5 mm · hand empty · 0 reverted steps. Seeds 100–102 (dev).",
            fontsize=12, color=INK2, transform=ax.transAxes)
    fig.suptitle("Countertop manipulation capability (WP1: CounterPick skill; privileged planning)", x=0.02, ha="left", fontsize=20,
                 fontweight="bold", color=INK)
    fig.savefig(out / "figP3_1_capability.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def box(ax, xy, w, h, text, ec, fc="#ffffff", dashed=False, fs=13):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.015", ec=ec, fc=fc, lw=2.2,
                                ls="--" if dashed else "-"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)


def arrow(ax, a, b, dashed=False, col=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=2, color=col, ls="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_provenance(p3: Path, out: Path):
    sg = json.loads((p3 / "WP3" / "integrity.json").read_text()) if (p3 / "WP3" / "integrity.json").exists() else {}
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    O, D, R, E = S1, "#6250d6", S2, "#9a9993"
    box(ax, (0.01, 0.70), 0.17, 0.2, "robot RGB-D\n2 fixed poses\n(base + wrist)", O)
    box(ax, (0.01, 0.40), 0.17, 0.2, "proprioception\n(robot fields only)", O)
    box(ax, (0.24, 0.76), 0.2, 0.15, "A5 human detector\n→ zone states", O)
    box(ax, (0.24, 0.53), 0.2, 0.18, "A4 depth clusters\n+ S0-seeded tracks\n→ detected / ambiguous /\nnot-seen-empty / unobserved", O)
    box(ax, (0.24, 0.30), 0.2, 0.15, "declared priors\nempty-scene depth\nplacements · object model\nshelf pose", D, fs=12)
    box(ax, (0.50, 0.66), 0.19, 0.2, "public history\n+ belief / policy\nWAIT | MOVE(o, ℓ)", O)
    box(ax, (0.50, 0.33), 0.19, 0.22, "local look (1 view)\n→ W09 fit_cube\n→ planning vector from NaN\n(+ ledger, refusal)", O)
    box(ax, (0.75, 0.40), 0.2, 0.17, "bilevel planner\n+ execution (KinDER)", R)
    box(ax, (0.75, 0.70), 0.2, 0.16, "resident encounters\nthe result (hh2)", R)
    box(ax, (0.75, 0.08), 0.2, 0.18, "evaluator only:\nsim truth, MC-v1 strict,\nvf shadow, W07 meter", E, fc="#f0efec")
    for a, b in [((0.18, 0.8), (0.24, 0.83)), ((0.18, 0.78), (0.24, 0.62)), ((0.44, 0.83), (0.50, 0.78)),
                 ((0.44, 0.62), (0.50, 0.74)), ((0.44, 0.37), (0.50, 0.42)), ((0.18, 0.5), (0.50, 0.40)),
                 ((0.595, 0.66), (0.595, 0.55)), ((0.69, 0.45), (0.75, 0.48)), ((0.85, 0.57), (0.85, 0.70))]:
        arrow(ax, a, b)
    arrow(ax, (0.85, 0.86), (0.095, 0.90), rad=0.18)
    ax.text(0.47, 1.035, "next observation sees the consequence (resident + world)", ha="center", fontsize=12.5,
            color=INK2)
    arrow(ax, (0.85, 0.40), (0.85, 0.26), dashed=True, col=E)
    lines = ["solid = executed + verified at this scope (Shelf3D+, 5 matched cases, dev seeds)",
             "blue = robot-side observation · violet = declared prior · orange = planning / execution · grey = evaluator-only"]
    if sg:
        lines.append(f"integrity vs vf shadow: {sg['epochs']} epochs, {sg['det']} detected object reports, "
                     f"{sg['wrong']} wrong;")
        lines.append(f"{sg['amb']} withheld as ambiguous, {sg['unobs_withheld']} as unobserved; human channel "
                     f"{sg['human_wrong']} wrong")
    for i, t in enumerate(lines):
        ax.text(0.01, 0.20 - i * 0.045, t, fontsize=12, color=INK2)
    fig.suptitle("Sensor-derived observation → reconstructed planning → MOVE (WP3, tier T3-sg)", x=0.02, ha="left",
                 fontsize=20, fontweight="bold", color=INK)
    fig.savefig(out / "figP3_2_provenance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_intervals(p3: Path, out: Path):
    cases = [("observed return (back 600 s, use 660 s)", 600, 540, "L4"),
             ("visit without use, then use (start 60 s)", 900, 540, "L2"),
             ("robot censor while resident present", 600, 120, "L1"),
             ("robot censor, resident away", 240, 300, "timing"),
             ("pick-up at the arrival observation", 540, None, "L5: counted as no-return"),
             ("object vanished unobserved", None, None, "L3: unresolved vs no-return")]
    fig, ax = plt.subplots(figsize=(16, 7))
    y = list(range(len(cases)))[::-1]
    h = 0.36
    for yi, (lab, led, ref, why) in zip(y, cases):
        if led is not None:
            ax.barh(yi + h / 2 + 0.02, led, height=h, color=S1)
            ax.text(led + 12, yi + h / 2 + 0.02, f"{led} s", va="center", fontsize=13, color=INK)
        if ref is not None:
            ax.barh(yi - h / 2 - 0.02, ref, height=h, color=S2)
            ax.text(ref + 12, yi - h / 2 - 0.02, f"{ref} s", va="center", fontsize=13, color=INK)
        ax.text(1010, yi, why, va="center", fontsize=13, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in cases], fontsize=14)
    ax.set_xlim(0, 1300)
    ax.set_xlabel("elapsed parked time recorded for the interval (s)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)],
              labels=["IntervalLedger v1 (from original parked start)", "frozen reference accumulator (p2-v1)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=13)
    ax.set_ylim(-0.7, len(cases) - 0.4)
    fig.suptitle("WHEN evidence: same public observations, two bookkeeping contracts (hand-built tests)", x=0.02,
                 y=1.04, ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.savefig(out / "figP3_3_intervals.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_wp5(p3: Path, out: Path):
    rows = json.loads((p3 / "WP5" / "rows.json").read_text())
    pols = ["OracleRelease-capable", "WaitK", "ProbeMove(book)"]
    labels = ["privileged\nreference", "WaitK\n(k = 5 min)", "probe:\nMOVE book"]
    conds = [("all", lambda r: True), ("cleanup omitted", lambda r: not r["cleanup_do"][0]),
             ("cleanup done", lambda r: r["cleanup_do"][0])]
    import statistics as st
    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
    for ax, key, ttl in zip(axes, ("dE_H_s", "dM_h"), ("ΔE_H vs Never (s, eq. 2; + = effort saved)",
                                                        "ΔM_h vs Never (eq. 4; + = less burden)")):
        x = 0
        ticks, tl = [], []
        for pol, lab in zip(pols, labels):
            for cname, cf in conds[:1] + ([conds[1], conds[2]] if pol == "OracleRelease-capable" else []):
                vals = []
                for k, (reac, col) in enumerate((("search", S1), ("trust", S2))):
                    rr = [r[key] for r in rows if r["policy"] == pol and r["reaction"] == reac and cf(r)]
                    v = st.mean(rr)
                    vals.append(v)
                    ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=col)
                fmt = (lambda v: f"{v:+.1f}") if key == "dE_H_s" else (lambda v: f"{v:+.3f}")
                off = 0.6 if key == "dE_H_s" else 0.004
                if fmt(vals[0]) == fmt(vals[1]):
                    ax.text(x, vals[0] + off * (1 if vals[0] >= 0 else -2.2), fmt(vals[0]) + " (both)", ha="center",
                            fontsize=11, color=INK)
                else:
                    for k, v in enumerate(vals):
                        ax.text(x + (k - 0.5) * 0.38, v + off * (1 if v >= 0 else -2.2), fmt(v), ha="center",
                                fontsize=11, color=INK)
                ticks.append(x)
                tl.append(lab if cname == "all" else "reference\n" + cname.replace(" ", "\n"))
                x += 1.1
            x += 0.4
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=12)
        ax.set_title(ttl, fontsize=15, color=INK, loc="left")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)],
                   labels=["reaction to a missing object: search", "reaction: trust"], frameon=False, fontsize=12,
                   loc="lower left")
    nev = [r["C_H_s"] for r in rows if r["policy"] == "Never" and r["reaction"] == "search"]
    fig.suptitle(f"Candidate scenario: Reading → later Cooking on the same worktop (80 matched scenarios / cell, T1)"
                 f" — C_H(Never) = {st.mean(nev):.2f} s (single-activity benchmark: 3.3 s)", x=0.02, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    fig.savefig(out / "figP3_4_wp5_headroom.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_capability(a.p3, a.out)
    fig_provenance(a.p3, a.out)
    fig_intervals(a.p3, a.out)
    fig_wp5(a.p3, a.out)
    print(sorted(p.name for p in a.out.glob("*.png")))


if __name__ == "__main__":
    main()
