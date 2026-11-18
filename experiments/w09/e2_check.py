"""W09 E2 analysis (spec 2026-11-18 e2): success table, perception errors, pre-registered release-gap model test, V8.

Model (E1/E1b/E1c): release gap = g0 + dz, dz = d_shelf_z + 2 d_s + 2.5 d_h + d_hx - d_cx (d = planner belief - truth, mm).
Prediction per R2a episode: dz < -B -> not_clean; |dz| <= B -> undetermined; 0 < dz < 5 - g0 - B -> clean_success;
dz > 5 - g0 + B -> release_refused; else undetermined (B = 0.15 mm). g0 = the same seed's R1 gap (fallback: the
other seed of the same config, flagged; if none, only g0-independent predictions are made, using g0 in [0.38, 1.42]).
Usage: python experiments/w09/e2_check.py --e2 <W09>/experiments/E2
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

B = 0.15
G0_RANGE = (0.38, 1.42)  # observed across E1/E2 R1 geometries
DEFAULT = {"shelf_spacing": 0.254, "shelf_height": 0.0127}
DESC = {"V1": "pose (1.7, 2.4)", "V2": "pose (2.3, 2.4)", "V3": "spacing 0.22", "V4": "spacing 0.29",
        "V5": "thickness 0.019", "V6": "spacing 0.29 + (2.3, 2.4)", "V7": "shelf z +30 mm"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def yaw_deg(q) -> float:
    return math.degrees(2 * math.atan2(q[2], q[3]))


def actual_category(r: dict) -> str:
    if r is None:
        return "missing"
    if r["outcome"] == "planning":
        return "no_plan"
    if r["outcome"] == "env_error":
        return "env_error"
    m = r.get("metrics", {})
    if m.get("clean"):
        return "clean_success"
    if r.get("outcome_detail") == "exec_release_refused":
        return "release_refused"
    return "not_clean"


def predict(dz: float, g0: float | None) -> str:
    if dz < -B:
        return "not_clean"
    if dz <= B:
        return "undetermined"
    lo_g0, hi_g0 = (g0, g0) if g0 is not None else G0_RANGE
    if dz < 5 - hi_g0 - B:
        return "clean_success"
    if dz > 5 - lo_g0 + B:
        return "release_refused"
    return "undetermined"


def match_rule(pred: str, act: str):
    """Pre-registered rule: 'not_clean' (dz < 0) is any plan-found non-clean outcome (incl. release refused after
    collision reverts); 'clean_success' and 'release_refused' must match exactly. No-plan / undetermined: no verdict."""
    if pred == "undetermined" or act in ("no_plan", "env_error", "missing"):
        return None
    if pred == "not_clean":
        return act != "clean_success"
    return pred == act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", type=Path, required=True)
    a = ap.parse_args()
    V = json.loads((a.e2 / "e2_V.json").read_text())
    eps = []
    for v, spec in V.items():
        for s in spec["seeds"]:
            rr = {arm: load(a.e2 / "runs" / f"{v}_seed{s}_{arm}" / "result.json") for arm in ("R1", "R2", "R2f")}
            eps.append({"v": v, "seed": s, "ov": spec["env_overrides"], **rr})
    g0_cfg = defaultdict(list)
    for e in eps:
        g = ((e["R1"] or {}).get("metrics") or {}).get("release_gap_mm")
        if g is not None:
            g0_cfg[e["v"]].append(g)
    table, model, perc = defaultdict(lambda: defaultdict(list)), [], []
    for e in eps:
        for arm in ("R1", "R2", "R2f"):
            table[e["v"]][arm].append(actual_category(e[arm]))
        r = e["R2"]
        if r is None or "planner_belief_vs_truth" not in r:
            continue
        o = r["planner_belief_vs_truth"]["obs"]
        d = lambda k: (o[k][1] - o[k][0]) * 1000 if k in o else 0.0  # noqa: E731
        s_true = e["ov"].get("shelf_spacing", DEFAULT["shelf_spacing"])
        h_true = e["ov"].get("shelf_height", DEFAULT["shelf_height"])
        ds, dh = (DEFAULT["shelf_spacing"] - s_true) * 1000, (DEFAULT["shelf_height"] - h_true) * 1000
        dz_shelf, dhx, dcx = d("shelf.pose_z"), d("cube0.half_extent_x"), d("cube0.pose_x")
        dz = dz_shelf + 2 * ds + 2.5 * dh + dhx - dcx
        g0 = ((e["R1"] or {}).get("metrics") or {}).get("release_gap_mm")
        g0_src = "same_seed_R1"
        if g0 is None and g0_cfg[e["v"]]:
            g0, g0_src = g0_cfg[e["v"]][0], "other_seed_R1"
        if g0 is None:
            g0_src = "none"
        pred, act = predict(dz, g0), actual_category(r)
        gap = (r.get("metrics") or {}).get("release_gap_mm")
        row = {"v": e["v"], "seed": e["seed"], "dz_mm": round(dz, 3), "terms_mm": {"shelf_z": round(dz_shelf, 3),
               "2ds": round(2 * ds, 3), "2.5dh": round(2.5 * dh, 3), "hx": round(dhx, 3), "-cx": round(-dcx, 3)},
               "g0": g0, "g0_source": g0_src, "pred": pred, "actual": act, "gap": gap,
               "match": match_rule(pred, act),
               "gap_residual_mm": round(gap - (g0 + dz), 3) if (act == "clean_success" and gap is not None and g0 is not None) else None}
        model.append(row)
        # only differing fields are logged ([truth, belief]); the true shelf yaw is 0 in E2 (qz 0, qw 1)
        qz_b = o["shelf.pose_qz"][1] if "shelf.pose_qz" in o else 0.0
        qw_b = o["shelf.pose_qw"][1] if "shelf.pose_qw" in o else 1.0
        perc.append({"v": e["v"], "seed": e["seed"], "shelf_dx_mm": round(d("shelf.pose_x"), 2), "shelf_dy_mm": round(d("shelf.pose_y"), 2),
                     "shelf_dz_mm": round(dz_shelf, 2),
                     "shelf_yaw_deg": round(yaw_deg([0, 0, qz_b, qw_b]), 2),
                     "layer2_top_err_mm": round(dz_shelf + 2 * ds + 2.5 * dh, 2),
                     "cube_dx_mm": round(dcx, 2), "cube_dy_mm": round(d("cube0.pose_y"), 2), "cube_dhx_mm": round(dhx, 2)})
    det = [m for m in model if m["match"] is not None]
    ledger = a.e2 / "results" / "gemini_ledger.jsonl"
    spent = sum(json.loads(l).get("cost_usd", 0.0) for l in ledger.read_text().splitlines()) if ledger.exists() else None
    calls = len(ledger.read_text().splitlines()) if ledger.exists() else None
    res = {"code_sha": (a.e2 / "CODE_SHA").read_text().strip(), "gemini": {"calls": calls, "spent_usd": spent},
           "table": {v: dict(t) for v, t in table.items()},
           "summary": {arm: {"official": sum(c in ("clean_success", "not_clean") and (e[arm] or {}).get("success", False)
                                            for e in eps for c in [actual_category(e[arm])]),
                             "clean": sum(actual_category(e[arm]) == "clean_success" for e in eps), "n": len(eps)}
                       for arm in ("R1", "R2", "R2f")},
           "model_test": {"rows": model, "determinate": len(det), "matches": sum(m["match"] for m in det),
                          "mismatches": [m for m in det if not m["match"]],
                          "max_abs_gap_residual_mm": max((abs(m["gap_residual_mm"]) for m in model if m["gap_residual_mm"] is not None), default=None)},
           "perception": perc}
    (a.e2 / "results.json").write_text(json.dumps(res, indent=1))
    plot(a.e2, res, eps)
    print(json.dumps({k: res[k] for k in ("gemini", "summary")}))
    print("model:", res["model_test"]["matches"], "/", res["model_test"]["determinate"], "max gap residual", res["model_test"]["max_abs_gap_residual_mm"])
    for m in model:
        print(m["v"], m["seed"], "dz", m["dz_mm"], m["terms_mm"], "g0", m["g0"], m["g0_source"], "pred", m["pred"], "act", m["actual"], "gap", m["gap"], "match", m["match"])
    for v, t in res["table"].items():
        print(v, DESC[v], {arm: t[arm] for arm in t})


def plot(e2: Path, res: dict, eps: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e1e0d9"
    SEQ = {0: "#86b6ef", 1: "#2a78d6", 2: "#184f95"}
    LET = {"clean_success": "✓", "not_clean": "C", "release_refused": "R", "no_plan": "P", "env_error": "E", "missing": "–"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.25]})
    ax.set_facecolor(SURF)
    vs = list(res["table"])
    arms = [("R1", "R1 privileged"), ("R2", "R2a perceived (D3a)"), ("R2f", "R2f frozen v1.0")]
    for i, v in enumerate(vs):
        for j, (arm, _) in enumerate(arms):
            cats = res["table"][v][arm]
            k_off = sum(c in ("clean_success", "not_clean") and (e[arm] or {}).get("success", False)
                        for e, c in zip([e for e in eps if e["v"] == v], cats))
            ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, facecolor=SEQ[min(k_off, 2)], edgecolor="none"))
            if any(c == "not_clean" for c in cats) and k_off:
                ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, facecolor="none", edgecolor="#ffffff",
                                       hatch="////", lw=0))
            ax.text(j + 0.5, i + 0.5, f"{k_off}/2   " + " ".join(LET[c] for c in cats), ha="center", va="center",
                    fontsize=10, color="#ffffff" if k_off else INK, fontweight="bold",
                    bbox={"facecolor": SEQ[min(k_off, 2)], "edgecolor": "none", "pad": 1.2})
    ax.set_xlim(0, 3)
    ax.set_ylim(len(vs), 0)
    ax.set_xticks([0.5, 1.5, 2.5], [lab for _, lab in arms])
    ax.set_yticks([i + 0.5 for i in range(len(vs))], [f"{v}: {DESC[v]}" for v in vs])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK2, labelsize=9)
    ax.set_title("(a) official success per config (2 seeds); letters per seed", loc="left", fontsize=10.5, color=INK)
    ax.legend(handles=[Patch(facecolor=SEQ[k], label=f"{k}/2 official success") for k in (2, 1, 0)]
              + [Patch(facecolor=SEQ[2], edgecolor="#ffffff", hatch="////", label="success via collision revert")],
              loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK2)
    # (b) model test
    bx.set_facecolor(SURF)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    rows = res["model_test"]["rows"]
    XL = 25
    bx.axvspan(-XL - 3, 0, color="#f0efec", zorder=0)
    bx.axhline(5.0, color="#d03b3b", lw=1.2)
    bx.text(XL + 2.5, 5.25, "release limit 5 mm", ha="right", fontsize=8.5, color=INK)
    bx.plot([0, 5], [0.45, 5.45], color=INK, lw=1, ls="--")
    bx.axhline(-3, color=GRID, lw=0.8)
    bx.text(-XL - 2.5, -3.6, "no release / no plan", fontsize=8, color=MUTED, va="top")
    col = {"V1": "#2a78d6", "V2": "#2a78d6", "V7": "#2a78d6", "V3": "#eb6834", "V4": "#eb6834", "V5": "#eb6834", "V6": "#eb6834"}
    for m in rows:
        x = max(-XL - 1.5, min(XL + 1.5, m["dz_mm"]))
        y = m["gap"] if m["gap"] is not None else -5.0
        mk = "o" if m["match"] else ("X" if m["match"] is False else "s")
        bx.scatter([x], [y], s=70, marker=mk, color=col[m["v"]], edgecolor=SURF, lw=1.5, zorder=3)
        if abs(m["dz_mm"]) > XL:
            bx.annotate(f"{m['v']} Δz {m['dz_mm']:+.0f}", (x, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK2)
    bx.set_xlim(-XL - 3, XL + 3)
    bx.set_ylim(-7, 7)
    bx.set_xlabel("predicted place-height error Δz from logged belief errors (mm; clipped at ±25)", color=INK2, fontsize=9.5)
    bx.set_ylabel("measured release gap (mm)", color=INK2, fontsize=9.5)
    bx.tick_params(colors=INK2, labelsize=9)
    bx.grid(axis="y", color=GRID, lw=0.6)
    mt = res["model_test"]
    bx.set_title(f"(b) pre-registered model test, R2a: {mt['matches']}/{mt['determinate']} determinate predictions match",
                 loc="left", fontsize=10.5, color=INK)
    bx.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#2a78d6", label="pose-only configs (V1, V2, V7)"),
                       plt.Line2D([], [], marker="o", ls="", color="#eb6834", label="wrong-dims configs (V3–V6)"),
                       plt.Line2D([], [], marker="X", ls="", color=MUTED, label="mismatch"),
                       plt.Line2D([], [], marker="s", ls="", color=MUTED, label="undetermined / no plan")],
              loc="upper left", frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("V8 · E2 shelf variation (seeds 30–43, never used before): KinDER closed loop beyond the default shelf",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, f"✓ clean success · C success/fail with collision reverts · R release refused · P no plan. "
             f"homeostasis {res['code_sha'][:7]}. Gemini {res['gemini']['calls']} calls, ${(res['gemini']['spent_usd'] or 0):.2f}.",
             fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.87, bottom=0.2, wspace=0.12)
    (e2 / "viz").mkdir(exist_ok=True)
    fig.savefig(e2 / "viz" / "V8_shelf_variation.png", dpi=160, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
