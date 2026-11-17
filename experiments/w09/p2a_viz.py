"""W09 P2a figures (spec 2026-11-17 p2a-blindring): before/after coverage maps,
radial floor coverage, best-view cube-px heatmaps. Reads p2a_blindring outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from p2a_blindring import (  # noqa: E402
    PX_THRESH, YAWS, candidates, floor_breakdown, load_library, spawn_pairs,
)
from homeostasis.perception.coverage import FloorGrid, radial_profile  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # fixed order (validated, light)
CRIT = "#d03b3b"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
GROUP_ORDER = ["base (all sweeps)", "S1_base_sweep/wrist", "S1b_wrist_mid/wrist", "S2_wrist_lookup/wrist"]


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def _groups(fb: dict) -> dict:
    out = {}
    for k, g in fb["_groups"].items():
        key = "base (all sweeps)" if k.endswith("/base") else k
        out[key] = out.get(key, np.zeros_like(g)) | g
    return out


def _overlay(ax, robot=True):
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec=INK, lw=1.0, ls="--"))
    if robot:
        ax.add_patch(Rectangle((-0.274, -0.254), 0.548, 0.508, fill=True, fc="#c3c2b7", ec=INK2, lw=0.6))
    for r in (1.0, np.sqrt(2)):
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(r * np.cos(t), r * np.sin(t), color=INK2, lw=0.5, ls=":")


def make_viz(out: Path) -> None:
    sel = json.loads((out / "select.json").read_text())
    chosen = sel["chosen"]
    lib = load_library(out)
    protos = {p.name: p for _, p in candidates()}
    names = ["W09-P1-D6r"] + ([chosen] if chosen else [])
    fbs = {n: floor_breakdown(protos[n], lib) for n in names}
    bp = np.load(out / "data" / "best_px.npz")
    bnames = list(bp["names"])
    feas = bp["feasible"]
    grid_xy, _, _ = spawn_pairs()
    gn = int(round(np.sqrt(len(grid_xy))))
    g1 = np.unique(grid_xy[:, 0])
    (out / "viz").mkdir(exist_ok=True)
    label = {"W09-P1-D6r": "before: W09-P1-D6r", chosen: f"after: {chosen} (= W09-P2-D6r2)"}

    # ---------- 1. coverage maps before/after (floor source map + min-over-yaw best px) ----------
    fg = FloorGrid()
    ext = [-fg.half_extent_m, fg.half_extent_m, -fg.half_extent_m, fg.half_extent_m]
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 5.6 * len(names)), facecolor=SURF)
    axes = np.atleast_2d(axes)
    norm = LogNorm(vmin=20, vmax=20000)
    cmap_b = ListedColormap(BLUES)
    for row, n in enumerate(names):
        groups = _groups(fbs[n])
        img = np.zeros(groups[next(iter(groups))].shape, np.int8)
        for gi in range(len(GROUP_ORDER) - 1, -1, -1):  # earlier groups painted last (priority)
            g = groups.get(GROUP_ORDER[gi])
            if g is not None:
                img[g] = gi + 1
        cm = ListedColormap([SURF] + CAT[:len(GROUP_ORDER)])
        ax = axes[row, 0]
        ax.imshow(img.T, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=len(GROUP_ORDER),
                  interpolation="nearest")
        _overlay(ax)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        sq = fbs[n]["spawn_square"]["union"]
        ax.set_title(f"{label[n]}\nfloor cells (2 cm) observed, by first source; spawn square {sq:.1%}",
                     fontsize=9)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        handles = [Patch(fc=CAT[i], label=GROUP_ORDER[i]) for i in range(len(GROUP_ORDER))
                   if GROUP_ORDER[i] in groups]
        handles += [Patch(fc=SURF, ec=GRID, label="not observed"),
                    Line2D([], [], color=INK, ls="--", label="spawn square [-1,1]²"),
                    Line2D([], [], color=INK2, ls=":", label="r = 1.0, 1.414 m")]
        ax.legend(handles=handles, fontsize=7, loc="upper left", framealpha=0.9)
        _style(ax)

        ax = axes[row, 1]
        best = bp["best"][bnames.index(n)].reshape(gn, gn, len(YAWS)).astype(float)
        fz = feas.reshape(gn, gn, len(YAWS))
        bmin = np.where(fz, best, np.inf).min(-1)
        bmin[~fz.any(-1)] = np.nan
        im = ax.imshow(np.maximum(bmin, 20).T, origin="lower", extent=[g1[0] - 0.025, g1[-1] + 0.025] * 2,
                       cmap=cmap_b, norm=norm, interpolation="nearest")
        fail = np.argwhere(np.isfinite(bmin) & (bmin < PX_THRESH))
        ax.scatter(g1[fail[:, 0]], g1[fail[:, 1]], marker="x", s=14, c=CRIT, lw=1.0,
                   label=f"< {PX_THRESH} px (worst yaw): {len(fail)} cells")
        _overlay(ax, robot=True)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        s = next(c for c in sel["candidates"] if c["name"] == n)
        ax.set_title(f"best-over-views visible cube px, min over 4 yaws\n"
                     f"pairs >= {PX_THRESH} px: {s['frac_ge200']:.2%}; p5 {s['p5_px']:.0f} px; "
                     f"min {s['min_px']} px", fontsize=9)
        ax.set_xlabel("cube x [m]")
        ax.set_ylabel("cube y [m]")
        ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label("px (log)", color=INK2, fontsize=8)
        cb.ax.tick_params(labelsize=7, colors=INK2)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "viz" / "coverage_maps_before_after.png", dpi=110, facecolor=SURF)
    plt.close(fig)

    # ---------- 2. radial floor coverage ----------
    fig, axes = plt.subplots(1, len(names), figsize=(6.5 * len(names), 4.2), facecolor=SURF, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        prof = fbs[n]["radial"]
        groups = _groups(fbs[n])
        for gi, key in enumerate(GROUP_ORDER):
            if key not in groups:
                continue
            ps = radial_profile(groups[key], fg)
            ax.plot([(p["r_lo"] + p["r_hi"]) / 2 for p in ps], [p["observed_frac"] for p in ps],
                    color=CAT[gi], lw=1.6, marker="o", ms=3, label=key)
        u = prof["union"]
        ax.plot([(p["r_lo"] + p["r_hi"]) / 2 for p in u], [p["observed_frac"] for p in u], color=INK,
                lw=2.2, label="union")
        for rr in (1.0, np.sqrt(2)):
            ax.axvline(rr, color=INK2, lw=0.6, ls=":")
        ax.text(1.0, 1.02, "1.0", fontsize=7, color=INK2, ha="center")
        ax.text(np.sqrt(2), 1.02, "1.414", fontsize=7, color=INK2, ha="center")
        ax.set_title(f"{label[n]}: floor observed per 0.2 m annulus (2 cm cells)", fontsize=9)
        ax.set_xlabel("annulus centre radius from robot [m]")
        ax.set_ylim(0, 1.06)
        ax.grid(color=GRID, lw=0.5)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        _style(ax)
    axes[0].set_ylabel("observed fraction of cells")
    fig.tight_layout()
    fig.savefig(out / "viz" / "radial_floor_coverage.png", dpi=110, facecolor=SURF)
    plt.close(fig)

    # ---------- 3. best-view cube px heatmap per yaw ----------
    fig, axes = plt.subplots(len(names), len(YAWS), figsize=(16, 4.1 * len(names)), facecolor=SURF)
    axes = np.atleast_2d(axes)
    for row, n in enumerate(names):
        best = bp["best"][bnames.index(n)].reshape(gn, gn, len(YAWS)).astype(float)
        fz = feas.reshape(gn, gn, len(YAWS))
        for yi, yaw in enumerate(YAWS):
            ax = axes[row, yi]
            b = np.where(fz[..., yi], best[..., yi], np.nan)
            im = ax.imshow(np.maximum(b, 20).T, origin="lower", extent=[g1[0] - 0.025, g1[-1] + 0.025] * 2,
                           cmap=cmap_b, norm=norm, interpolation="nearest")
            fail = np.argwhere(np.isfinite(b) & (b < PX_THRESH))
            ax.scatter(g1[fail[:, 0]], g1[fail[:, 1]], marker="x", s=12, c=CRIT, lw=1.0)
            _overlay(ax)
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_aspect("equal")
            ax.set_title(f"{n} · cube yaw {np.degrees(yaw):.0f}° · <{PX_THRESH}px: {len(fail)}", fontsize=8)
            _style(ax)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02)
    cb.set_label("best-view visible cube px (log); x = below 200 px; grey box = robot base", color=INK2,
                 fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(out / "viz" / "best_view_cube_px_heatmap.png", dpi=100, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    print("viz written:", sorted(p.name for p in (out / "viz").iterdir()))
