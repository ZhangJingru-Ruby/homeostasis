"""W09 E3 analysis (spec 2026-11-18 e3): depth-noise level -> perception errors -> place-height dz -> outcome; V7.

Same release-gap model and prediction rule as e2_check (dims are exact D3a here, so dz = d_shelf_z + d_hx - d_cx).
g0 per held-out seed = S1 regression R1 release gap. Usage: python experiments/w09/e3_check.py --x <W09>/experiments
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_check import actual_category, match_rule, predict  # noqa: E402

LEVELS = ["iid0", "iid1", "iid2", "iid5", "iid10", "iid20", "z2k1.5", "z2k3.0"]
LABEL = {"iid0": "0", "iid1": "1", "iid2": "2", "iid5": "5", "iid10": "10", "iid20": "20", "z2k1.5": "k1.5", "z2k3.0": "k3"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=Path, required=True)
    a = ap.parse_args()
    e3 = a.x / "E3"
    g0 = {r["seed"]: r["R1_gap"] for r in json.loads((a.x / "S1" / "results.json").read_text())["H6"]}
    rows = []
    for d in sorted((e3 / "runs").iterdir()):
        r = json.loads((d / "result.json").read_text())
        level = re.sub(r"(_n\d)?_seed\d+$", "", d.name)
        o = (r.get("planner_belief_vs_truth") or {}).get("obs", {})
        dd = lambda k: (o[k][1] - o[k][0]) * 1000 if k in o else 0.0  # noqa: E731
        qz = o["shelf.pose_qz"][1] if "shelf.pose_qz" in o else 0.0
        qw = o["shelf.pose_qw"][1] if "shelf.pose_qw" in o else 1.0
        dz_shelf, dhx, dcx = dd("shelf.pose_z"), dd("cube0.half_extent_x"), dd("cube0.pose_x")
        dz = dz_shelf + dhx - dcx
        act = actual_category(r)
        has_belief = bool(r.get("planner_belief_vs_truth"))
        pred = predict(dz, g0[r["seed"]]) if has_belief else "undetermined"
        gap = (r.get("metrics") or {}).get("release_gap_mm")
        rows.append({"name": d.name, "level": level, "seed": r["seed"], "outcome": r["outcome"], "actual": act,
                     "official": bool(r.get("success")), "on_top": bool((r.get("metrics") or {}).get("on_top")),
                     "dz_mm": round(dz, 3), "shelf_z_mm": round(dz_shelf, 3), "hx_mm": round(dhx, 3), "cx_mm": round(dcx, 3),
                     "cy_mm": round(dd("cube0.pose_y"), 3), "cz_mm": round(dd("cube0.pose_z"), 3),
                     "shelf_xy_mm": round(math.hypot(dd("shelf.pose_x"), dd("shelf.pose_y")), 3),
                     "shelf_yaw_deg": round(math.degrees(2 * math.atan2(qz, qw)), 3), "g0": g0[r["seed"]],
                     "pred": pred, "gap": gap,
                     "match": match_rule(pred, act),
                     "gap_residual_mm": round(gap - (g0[r["seed"]] + dz), 3) if act == "clean_success" and gap is not None else None,
                     "exception": r.get("exception", "")[:120]})
    per = {}
    for lv in LEVELS:
        rs = [x for x in rows if x["level"] == lv]
        med = lambda k: round(st.median(abs(x[k]) for x in rs), 3)  # noqa: E731
        cats = defaultdict(int)
        for x in rs:
            cats[x["actual"]] += 1
        per[lv] = {"n": len(rs), "official": sum(x["official"] for x in rs), "clean": cats["clean_success"],
                   "on_top": sum(x["on_top"] for x in rs), "categories": dict(cats),
                   "median_abs_mm": {k: med(k) for k in ("shelf_z_mm", "hx_mm", "cx_mm", "cy_mm", "cz_mm", "shelf_xy_mm", "dz_mm")},
                   "median_abs_yaw_deg": round(st.median(abs(x["shelf_yaw_deg"]) for x in rs), 3),
                   "dz_range_mm": [min(x["dz_mm"] for x in rs), max(x["dz_mm"] for x in rs)]}
    det = [x for x in rows if x["match"] is not None]
    res = {"code_sha": (e3 / "CODE_SHA").read_text().strip(), "per_level": per,
           "model_test": {"determinate": len(det), "matches": sum(x["match"] for x in det),
                          "mismatches": [x for x in det if not x["match"]],
                          "undetermined": sum(x["pred"] == "undetermined" for x in rows),
                          "no_plan": sum(x["actual"] == "no_plan" for x in rows),
                          "max_abs_gap_residual_mm": max((abs(x["gap_residual_mm"]) for x in rows if x["gap_residual_mm"] is not None), default=None)},
           "rows": rows}
    (e3 / "results.json").write_text(json.dumps(res, indent=1))
    plot(e3, res)
    for lv in LEVELS:
        p = per[lv]
        print(lv, f"n{p['n']} off {p['official']} clean {p['clean']} on_top {p['on_top']}", p["categories"], p["median_abs_mm"], "yaw", p["median_abs_yaw_deg"], "dz", p["dz_range_mm"])
    mt = res["model_test"]
    print("model", mt["matches"], "/", mt["determinate"], "undetermined", mt["undetermined"], "no_plan", mt["no_plan"], "max resid", mt["max_abs_gap_residual_mm"])
    for m in mt["mismatches"][:20]:
        print("  MISMATCH", m["name"], "dz", m["dz_mm"], "pred", m["pred"], "act", m["actual"], "gap", m["gap"])


def plot(e3: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e1e0d9"
    C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    per, rows = res["per_level"], res["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1, 1.15]})
    xs = list(range(len(LEVELS)))
    for ax in axs:
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax = axs[0]
    for k, (key, lab, mk) in enumerate((("official", "official success", "o"), ("clean", "clean success", "s"),
                                        ("on_top", "on top", "^"))):
        ys = [100 * per[lv][key] / per[lv]["n"] for lv in LEVELS]
        ax.plot(xs[:6], ys[:6], marker=mk, color=C[k], lw=2, ms=7, label=lab)  # iid group
        ax.plot(xs[6:], ys[6:], marker=mk, color=C[k], lw=2, ms=7)             # z^2 group (not connected)
    ax.axvline(5.5, color=GRID, lw=1)
    ax.set_xticks(xs, [LABEL[lv] for lv in LEVELS])
    ax.set_xlabel("iid σ (mm)            |   σ = k·z² (mm/m²)", color=INK2, fontsize=9.5)
    ax.set_ylabel("% of episodes (10 seeds × 1–2 noise draws)", color=INK2, fontsize=9.5)
    ax.set_ylim(-3, 103)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax.set_title("(a) outcome vs depth noise (R2, held-out)", loc="left", fontsize=10.5, color=INK)
    ax = axs[1]
    for k, (key, lab) in enumerate((("shelf_z_mm", "shelf z"), ("cx_mm", "cube center x"), ("hx_mm", "cube half-x"),
                                    ("dz_mm", "Δz (place height)"))):
        ys = [per[lv]["median_abs_mm"][key] for lv in LEVELS]
        ax.plot(xs[:6], ys[:6], marker="o", color=C[k], lw=2, ms=6, label=lab)
        ax.plot(xs[6:], ys[6:], marker="o", color=C[k], lw=2, ms=6)
    ax.axhline(4.5, color="#d03b3b", lw=1, ls="--")
    ax.text(0, 4.7, "≈ window width (5 − g0)", fontsize=8, color=INK2)
    ax.axvline(5.5, color=GRID, lw=1)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 80)
    ax.set_xticks(xs, [LABEL[lv] for lv in LEVELS])
    ax.set_xlabel("iid σ (mm)            |   σ = k·z² (mm/m²)", color=INK2, fontsize=9.5)
    ax.set_ylabel("median |belief − truth| (mm, log)", color=INK2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax.set_title("(b) which perception term grows", loc="left", fontsize=10.5, color=INK)
    ax = axs[2]
    XL = 25
    ax.axvspan(-XL - 3, 0, color="#f0efec", zorder=0)
    ax.axhline(5.0, color="#d03b3b", lw=1.2)
    ax.plot([0, 5], [0.45, 5.45], color=INK, lw=1, ls="--")
    for x in rows:
        if x["actual"] == "no_plan":
            continue
        xv = max(-XL - 1.5, min(XL + 1.5, x["dz_mm"]))
        yv = x["gap"] if x["gap"] is not None else -5.0
        mk = "o" if x["match"] else ("X" if x["match"] is False else "s")
        ax.scatter([xv], [yv], s=36, marker=mk, color=C[0] if x["level"].startswith("iid") else C[1], edgecolor=SURF,
                   lw=1, zorder=3, alpha=0.9)
    ax.set_xlim(-XL - 3, XL + 3)
    ax.set_ylim(-7, 7)
    ax.text(-XL - 2.5, -6.6, "not released", fontsize=8, color=MUTED)
    mt = res["model_test"]
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C[0], label="iid noise"),
                       plt.Line2D([], [], marker="o", ls="", color=C[1], label="σ = k·z² noise"),
                       plt.Line2D([], [], marker="X", ls="", color=MUTED, label="mismatch")],
              loc="upper left", frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_xlabel("predicted Δz = δz_shelf + δhx − δcx (mm; clipped ±25)", color=INK2, fontsize=9.5)
    ax.set_ylabel("measured release gap (mm)", color=INK2, fontsize=9.5)
    ax.set_title(f"(c) model test: {mt['matches']}/{mt['determinate']} determinate match ({mt['no_plan']} no-plan omitted)",
                 loc="left", fontsize=10.5, color=INK)
    fig.suptitle("V7 · E3 depth noise (held-out seeds 10–19, cached RGB detections, R2 = P2c v1.1 + D1)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, f"Noise on depth only (valid pixels), applied before scene estimation; proprioception exact. "
             f"homeostasis {res['code_sha'][:7]}.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.17, wspace=0.22)
    (e3 / "viz").mkdir(exist_ok=True)
    fig.savefig(e3 / "viz" / "V7_depth_noise.png", dpi=160, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
