"""V9 E1 ablation figure from e1_results.json (dataviz rules: fixed categorical order A..E, no scalar, CI whiskers).
  python experiments/w11/e1/e1_viz.py --res <E1>/results_heldout/e1_results.json --out <E1>/viz --tag heldout --sha <app sha>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, SURF, GRID_C = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
COND = {"A": ("#2a78d6", "A  object now + clock"), "B": ("#7fb2ea", "B  A + human now"),
        "C": ("#eb6834", "C  object history"), "D": ("#1baf7a", "D  object + human history"),
        "E": ("#52514e", "E  PRIVILEGED commitment (reference)")}
COMPS = ("access_failures", "search_inspections", "mess_ticks", "transports", "self_cleanup_actions")


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID_C, lw=0.6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--population", required=True, help="caption: seeds / cases")
    a = ap.parse_args()
    r = json.loads(a.res.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    f = plt.figure(figsize=(15, 9.6), facecolor=SURF)
    gs = f.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.18)
    # (1) all policy points + constrained fronts
    ax = f.add_subplot(gs[0, 0])
    style(ax)
    nev = r["totals"].get("Never")
    for c, (col, lab) in COND.items():
        pts = r["fronts"]["points"].get(c, [])
        if not pts:
            continue
        ax.scatter([p["AF"] for p in pts], [p["Mess"] for p in pts], color=col, s=26, zorder=3,
                   marker="*" if c == "E" else "o", label=lab)
        cur = r["fronts"]["M_X_of_b"][c]
        ax.step([x["AF_budget"] for x in cur], [x["min_Mess"] for x in cur], where="post", color=col, lw=1.4, alpha=0.9)
    if nev:
        ax.scatter([nev["access_failures"]], [nev["mess_ticks"]], color=INK, marker="s", s=30, zorder=4, label="Never (WAIT)")
    ax.set_xlabel("total access failures (sum over cases)", fontsize=8, color=INK2)
    ax.set_ylabel("total Mess ticks (A4, G = 4)", fontsize=8, color=INK2)
    ax.set_title("Each dot = one policy (grid point); line = min Mess at AF budget", fontsize=8.5, color=INK, loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2)
    # (2) paired D_k - C_k, B_k - A_k with CI, per component
    for j, (pref, other, title) in enumerate((("D", "C", "human history: D_k − C_k (same k)"),
                                              ("B", "A", "current human obs: B_k − A_k (same k)"))):
        ax = f.add_subplot(gs[0, 1 + j])
        style(ax)
        keys = [k for k in r["contrasts"] if k.startswith(pref)]
        y0 = np.arange(len(keys))
        for i, comp in enumerate(COMPS):
            m = [r["contrasts"][k][comp]["mean"] for k in keys]
            lo = [r["contrasts"][k][comp]["ci95"][0] for k in keys]
            hi = [r["contrasts"][k][comp]["ci95"][1] for k in keys]
            yy = y0 + (i - 2) * 0.15
            ax.errorbar(m, yy, xerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)], fmt="o", ms=3.5,
                        color=plt.cm.tab10(i), lw=1, capsize=2, label=comp)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(y0)
        ax.set_yticklabels(keys, fontsize=8)
        ax.set_xlabel("mean per-case difference (paired, 95% bootstrap CI); < 0 = fewer", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        if j == 0:
            ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    # (3) per-family: D_k - C_k mean AF and Mess difference
    fams = sorted(r["contrasts_by_family"])
    ks = list(r["contrasts_by_family"][fams[0]])
    for j, comp in enumerate(("access_failures", "mess_ticks", "search_inspections")):
        ax = f.add_subplot(gs[1, j])
        style(ax)
        M = np.array([[r["contrasts_by_family"][fa][k][comp]["mean"] or 0 for k in ks] for fa in fams], dtype=float)
        lim = max(1e-9, np.abs(M).max())
        ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for y in range(len(fams)):
            for x in range(len(ks)):
                ax.text(x, y, f"{M[y, x]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks, fontsize=7.5)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams if j == 0 else [], fontsize=7.5)
        ax.grid(False)
        ax.set_title(f"{comp.replace('_', ' ')}: D_k − C_k per case\n(per family; blue = human history lower)",
                     fontsize=8.5, color=INK, loc="left")
    f.suptitle(f"V9  E1 information ablation ({a.tag}) — what each information source buys, as an outcome vector "
               "(no scalar)", fontsize=11.5, color=INK, x=0.01, ha="left")
    f.text(0.01, 0.012, f"Population: {a.population}. Tier T2-embodied, decision = visibility_filtered (privileged gating, "
           f"not perception), MOVE planning privileged, WHERE fixed = θ = L4 (H0, declared true-WHERE condition), Unaware "
           f"resident, scripted. E is a privileged diagnostic, never a contender. App {a.sha}. n runs = {r['n_runs']}.",
           fontsize=7, color=INK2, wrap=True)
    f.savefig(a.out / f"V9_E1_ablation_{a.tag}.png", dpi=130, bbox_inches="tight")
    plt.close(f)
    print(a.out / f"V9_E1_ablation_{a.tag}.png")


if __name__ == "__main__":
    main()
