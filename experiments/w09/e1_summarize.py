"""W09 E1 summary: per-cell outcomes, tolerances (official / clean / supported), H1 verdict, V6b + V6c figures.

Criteria:
  official  = KinDER terminated (pre-registered)
  clean     = official and 0 reverted motion steps (delta = 0 baseline has 0 on all dev seeds) (pre-registered, Q3)
  supported = clean and the released cube rests on top of layer 2 with its center inside the true board footprint
              (POST-HOC evaluator check, added after A1: KinDER also releases a cube that touches the board's FRONT FACE)
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from e1_tolerance import CUBE_MM, GRIDS, LAT_MM, PARAMS, VERT_MM, cell_name, parse_cell, predicted_dz_mm

SEEDS = (0, 1, 2)
BOARD_HALF_MM = (601.98 / 2, 254.0 / 2)  # true default shelf: w/2, d/2
CRITERIA = ("official", "clean", "supported")
COLS_MM = (-50, -20, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 20, 50)
SEQ = {0: "#86b6ef", 1: "#5598e7", 2: "#2a78d6", 3: "#184f95"}  # sequential blue 250/350/450/600 (dataviz ref)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
CAT = {"z": ("#2a78d6", "o"), "s": ("#eb6834", "s"), "h": ("#1baf7a", "^"), "A2": ("#eda100", "D"),
       "hx": ("#e87ba4", "P")}  # validated (dataviz validate_palette.js, light): all checks pass, contrast WARN -> markers + table
YLO = -10.0  # V6c right panel floor (mm)
LETTER = {"exec_release_refused": "R", "planning": "P", "exec_collision": "C", "exec_other": "O", "env_error": "E"}


def grid_for(p: str):
    return VERT_MM if p in ("z", "s", "h") else CUBE_MM if p in ("hx", "hy", "hz") else (5,) if p == "support" else LAT_MM


def criteria(r: dict) -> dict:
    off = bool(r.get("success"))
    clean = off and not r["reverts"]["plan_exec"]
    rel = (r.get("events") or {}).get("at_release") or {}
    fin = (r.get("events") or {}).get("final") or {}
    gap, xy = rel.get("bottom_minus_layer2_top_mm"), fin.get("center_minus_shelf_xy_mm")
    on_top = (gap is not None and -0.5 <= gap <= 5.0 and xy is not None
              and abs(xy[0]) <= BOARD_HALF_MM[0] and abs(xy[1]) <= BOARD_HALF_MM[1])
    return {"official": off, "clean": clean, "supported": clean and on_top, "on_top_postdoc": on_top}


def tolerance(cells: dict, param: str, grid_mm, crit: str) -> dict:
    """tol+/-: largest |d| of that sign with every |d'| <= |d| of that sign 3/3 (pre-registered definition)."""
    out = {}
    for sg, key in ((1, "plus"), (-1, "minus")):
        tol = 0
        for m in grid_mm:
            k = cells.get(cell_name({param: sg * m}), {}).get(crit)
            if k != 3:
                break
            tol = m
        out[key] = tol
    out["T"] = min(out["plus"], out["minus"])
    nonmono = []
    for sg in (1, -1):
        ks = [cells.get(cell_name({param: sg * m}), {}).get(crit) for m in grid_mm]
        if any(a is not None and b is not None and b > a for a, b in zip(ks, ks[1:])):
            nonmono.append(["+" if sg > 0 else "-", ks])
    out["non_monotone"] = nonmono
    return out


def h1_verdict(cells: dict, runs: dict) -> list[dict]:
    z_mm = sorted([0] + [sg * m for m in VERT_MM for sg in (-1, 1)])
    zk = {m: cells[cell_name({"z": m} if m else {})]["official"] for m in z_mm}
    rows = []
    for c in [c for c in GRIDS["A1"] + GRIDS["E1b"] if set(c) & {"s", "h", "hx"}] + GRIDS["A2"]:
        dz = predicted_dz_mm(c)
        if dz in zk:
            pred = zk[dz]
        else:
            lo = max([m for m in z_mm if m < dz], default=None)
            hi = min([m for m in z_mm if m > dz], default=None)
            if lo is None:
                pred = 0 if zk[z_mm[0]] == 0 else None
            elif hi is None:
                pred = 0 if zk[z_mm[-1]] == 0 else None
            else:
                pred = zk[lo] if zk[lo] == zk[hi] else None
        name = cell_name(c)
        same_gap = None
        if dz in zk:  # same predicted dz tested on z: compare the release gap seed by seed
            zc = cell_name({"z": dz} if dz else {})
            pairs = [(runs[(name, s)].get("_gap"), runs[(zc, s)].get("_gap")) for s in SEEDS]
            same_gap = [None if a is None or b is None else round(a - b, 3) for a, b in pairs]
        rows.append({"cell": name, "pred_dz_mm": dz, "pred_official_k": pred, "actual_official_k": cells[name]["official"],
                     "match": None if pred is None else pred == cells[name]["official"], "gap_minus_z_cell_gap_mm": same_gap})
    return rows


def summarize(out: Path) -> dict:
    runs = {}
    for f in sorted((out / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        r["_crit"] = criteria(r)
        r["_gap"] = ((r.get("events") or {}).get("at_release") or {}).get("bottom_minus_layer2_top_mm")
        runs[(r["cell"], r["seed"])] = r
    expected = {(cell_name(c), s) for g in GRIDS.values() for c in g for s in SEEDS}
    missing = sorted(expected - set(runs))
    cells: dict = {}
    for name in sorted({c for c, _ in runs}):
        rs = [runs[(name, s)] for s in SEEDS if (name, s) in runs]
        cells[name] = {**{k: sum(r["_crit"][k] for r in rs) for k in CRITERIA}, "n": len(rs),
                       "pred_dz_mm": predicted_dz_mm(parse_cell(name)),
                       "outcomes": [r["outcome"] for r in rs], "reverts": [len(r["reverts"]["plan_exec"]) for r in rs],
                       "release_gap_mm": [r["_gap"] for r in rs],
                       "final_xy_mm": [((r.get("events") or {}).get("final") or {}).get("center_minus_shelf_xy_mm") for r in rs]}
    g0 = {s: runs[("ctrl", s)]["_gap"] for s in SEEDS}
    tol = {p: {c: tolerance(cells, p, grid_for(p), c) for c in CRITERIA} for p in PARAMS}
    resid = [round(r["_gap"] - (g0[s] + predicted_dz_mm(parse_cell(c))), 3)
             for (c, s), r in runs.items() if r["_gap"] is not None and predicted_dz_mm(parse_cell(c)) is not None
             and predicted_dz_mm(parse_cell(c)) >= 0 and not r["reverts"]["plan_exec"]]
    ctrl_ref = {0: "8fe33a4f9547", 1: "7e168c7f18cb", 2: "05fa1589dbea"}
    res = {
        "code_sha": " / ".join(re.findall(r"[0-9a-f]{40}|[0-9a-f]{7}(?![0-9a-f])", (out / "CODE_SHA").read_text())), "n_runs": len(runs), "missing_runs": missing,
        "acceptance": {"ctrl_matches_P3_dev_R1": {s: runs[("ctrl", s)]["plan_actions_sha256"].startswith(ctrl_ref[s])
                                                    and runs[("ctrl", s)]["steps"] == (208, 210, 185)[s] for s in SEEDS},
                       "real_env_default_all": all(r.get("real_env_config_is_default") for r in runs.values()),
                       "replay_matches_all": all(r.get("replay_matches_true_obs") for r in runs.values()),
                       "env_errors": [k for k, r in runs.items() if r["outcome"] == "env_error"]},
        "g0_release_gap_mm": g0,
        "tolerance_mm": tol,
        "h1_no_collision_gap_residual_mm": {"n": len(resid), "max_abs": max(map(abs, resid)) if resid else None},
        "h1_verdict": h1_verdict(cells, runs),
        "cells": cells,
    }
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    plot_heatmap(out, cells, tol, res["code_sha"])
    plot_collapse(out, runs, g0, res["code_sha"])
    return res


def _short(sha: str) -> str:
    return " / ".join(x[:7] for x in sha.split(" / "))


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=9)


def plot_heatmap(out: Path, cells: dict, tol: dict, sha: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    labels = {"z": "shelf z", "s": "spacing s", "h": "thickness h", "x": "shelf x", "y": "shelf y",
              "w": "width w", "d": "depth d", "support": "support width",
              "hx": "cube half-x (vertical)", "hy": "cube half-y", "hz": "cube half-z"}
    fig, ax = plt.subplots(figsize=(13, 6.9), facecolor=SURF)
    ax.set_facecolor(SURF)
    gap = 0.04  # 2px-like surface gap between cells
    for i, p in enumerate(PARAMS):
        for j, mm in enumerate(COLS_MM):
            name = "ctrl" if mm == 0 else cell_name({p: mm})
            if name not in cells:
                continue
            c = cells[name]
            k = c["official"]
            ax.add_patch(Rectangle((j + gap, i + gap), 1 - 2 * gap, 1 - 2 * gap, facecolor=SEQ[k], edgecolor="none"))
            dirty = k > 0 and c["clean"] < k
            if dirty:  # texture = secondary channel: official success reached through collision reverts
                ax.add_patch(Rectangle((j + gap, i + gap), 1 - 2 * gap, 1 - 2 * gap, facecolor="none",
                                       edgecolor="#ffffff" if k >= 2 else INK, hatch="////", linewidth=0))
            fails = sorted({LETTER[o] for o in c["outcomes"] if o in LETTER})
            txt = f"{k}/3" + (f" {''.join(fails)}" if fails else "") + ("†" if c["supported"] < c["clean"] else "")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9,
                    color="#ffffff" if k >= 1 else INK, fontweight="bold" if k == 3 else "normal",
                    bbox={"facecolor": SEQ[k], "edgecolor": "none", "pad": 1.5} if dirty else None)
        t = tol[p]
        bound = lambda v, g: f"≥{v}" if v == max(g) else f"{v}"  # noqa: E731
        g = grid_for(p)
        ax.text(len(COLS_MM) + 0.25, i + 0.5,
                f"T = {bound(t['official']['T'], g)} mm   (−{bound(t['official']['minus'], g)} / +{bound(t['official']['plus'], g)})"
                f"   clean T = {bound(t['clean']['T'], g)}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, len(COLS_MM))
    ax.set_ylim(len(PARAMS), 0)
    ax.set_xticks(np.arange(len(COLS_MM)) + 0.5, [f"{m:+d}" if m else "0" for m in COLS_MM])
    ax.set_yticks(np.arange(len(PARAMS)) + 0.5, [labels[p] for p in PARAMS])
    ax.set_xlabel("planner belief error δ (mm); the real env keeps the true shelf and cube", color=INK2, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK2, labelsize=9)
    ax.set_title("V6b · KinDER planner tolerance to shelf / cube belief error (privileged R1 + D1, dev seeds 0–2)",
                 loc="left", color=INK, fontsize=12)
    handles = [Patch(facecolor=SEQ[k], label=f"{k}/3 seeds succeed") for k in (3, 2, 1, 0)]
    handles.append(Patch(facecolor=SEQ[3], edgecolor="#ffffff", hatch="////", label="success only via collision revert (not clean)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=5, frameon=False, fontsize=9,
              labelcolor=INK2)
    fig.text(0.01, 0.01, f"R = release refused (cube > 5 mm from any surface), P = no plan.  † post-hoc: in ≥ 1 seed the released cube's center "
             f"is off the board's front edge (would tip).  T = largest |δ| with 3/3 on both signs.  "
             f"homeostasis {_short(sha)}", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.11, right=0.74, top=0.92, bottom=0.16)
    (out / "viz").mkdir(exist_ok=True)
    fig.savefig(out / "viz" / "V6b_tolerance_heatmap.png", dpi=170, facecolor=SURF)
    plt.close(fig)


def plot_collapse(out: Path, runs: dict, g0: dict, sha: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURF, sharex=True)
    jit = {"z": -0.3, "s": -0.1, "h": 0.1, "A2": 0.3, "hx": 0.5}
    by_cell = defaultdict(list)
    for (c, s), r in runs.items():
        dz = predicted_dz_mm(parse_cell(c))
        if dz is None or c == "ctrl":
            continue
        fam = "A2" if len(parse_cell(c)) > 1 else next(iter(parse_cell(c)))
        by_cell[(fam, c, dz)].append(r)
    for ax in (a1, a2):
        ax.set_facecolor(SURF)
        _style(ax)
        ax.axvspan(-26, 0, color="#f0efec", zorder=0)
        ax.axvline(0, color="#c3c2b7", lw=1, zorder=1)
    for fam, (col, mk) in CAT.items():
        pts = [(dz, sum(r["_crit"]["official"] for r in rs), sum(r["_crit"]["clean"] for r in rs))
               for (f, c, dz), rs in by_cell.items() if f == fam]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts]) + jit[fam]
        a1.scatter(xs, [p[1] for p in pts], s=90 if mk == "P" else 64, marker=mk, color=col, edgecolor=SURF,
                   linewidth=0.8 if mk == "P" else 2, zorder=3,
                   label={"z": "shelf z (gain 1)", "s": "spacing s (gain 2)", "h": "thickness h (gain 2.5)",
                          "A2": "compensating pairs (A2, E1b)", "hx": "cube half-x (gain 1, E1b)"}[fam])
        g = [(dz + jit[fam], r["_gap"]) for (f, c, dz), rs in by_cell.items() if f == fam for r in rs if r["_gap"] is not None]
        on = [p for p in g if p[1] >= YLO]
        a2.scatter([p[0] for p in on], [p[1] for p in on], s=60 if mk == "P" else 40, marker=mk, color=col, edgecolor=SURF,
                   linewidth=0.6 if mk == "P" else 1.5, zorder=3)
        for x, y in (p for p in g if p[1] < YLO):  # off-scale: clamp to the floor and label the true value
            a2.scatter([x], [YLO + 0.4], s=40, marker="v", color=col, edgecolor=SURF, linewidth=1.5, zorder=3)
            a2.annotate(f"{y:.0f} mm (off-scale)", (x, YLO + 0.4), xytext=(6, 2), textcoords="offset points",
                        fontsize=8.5, color=INK2)
    g0m = float(np.mean(list(g0.values())))
    xx = np.array([0, 5.0 - g0m])
    a2.plot(xx, g0m + xx, color=INK, lw=1.2, ls="--", zorder=2)
    a2.annotate("H1: gap = g0 + Δz\n(g0 = 0.44 mm)", (3.0, g0m + 3.0), xytext=(7, 1.0), textcoords="data",
                fontsize=9, color=INK2, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    a2.axhline(5.0, color="#d03b3b", lw=1.2, zorder=2)
    a2.text(26, 5.3, "KinDER release limit: 5 mm", color=INK, fontsize=9, ha="right")
    a2.axhline(0, color="#c3c2b7", lw=1)
    a1.set_ylim(-0.3, 3.4)
    a1.set_yticks([0, 1, 2, 3])
    a1.set_ylabel("seeds with official success (of 3)", color=INK2, fontsize=10)
    a2.set_ylabel("cube bottom − true layer-2 top at release (mm)", color=INK2, fontsize=10)
    a2.set_ylim(YLO, 7)
    for ax in (a1, a2):
        ax.set_xlabel("predicted place-height error Δz = δz + 2δs + 2.5δh + δhx (mm)", color=INK2, fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.text(-25, ax.get_ylim()[1] - 0.05 * np.ptp(ax.get_ylim()) if ax is a1 else -1.2, "too low: path hits the board,\nstep reverted",
                color=INK2, fontsize=8.5, va="top")
    a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.58), frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("V6c · Vertical errors collapse onto one place-height error Δz (dev seeds 0–2, privileged R1 + D1)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, f"Right: released runs only (release-refused runs are not shown). Small x-jitter per family. "
             f"homeostasis {_short(sha)}.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.16, wspace=0.18)
    (out / "viz").mkdir(exist_ok=True)
    fig.savefig(out / "viz" / "V6c_dz_collapse.png", dpi=170, facecolor=SURF)
    plt.close(fig)
