"""E0 visual evidence V-E0a..e from real E0 traces (dataviz rules: categorical slots in fixed order, status colours
always paired with text, one hue for counts, no dual axes, no scalar).
  python experiments/w11/e0/e0_viz.py --e0dir <E0>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401
from analyze import commitment, hist_of, load_runs, rows_of  # noqa: E402
from e0core.evaluator import PARETO_KEYS, pareto_vector  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GOOD, WARN, SERIOUS, CRITICAL, NEUTRAL = "#0ca30c", "#fab219", "#ec835a", "#d03b3b", "#c3c2b7"
SCOPE = ("Scope: e0_dev_v1 dev grid (explicit durations, env seed 0), Shelf3D-o2, scripted resident, visibility-filtered "
         "observation (privileged gating), privileged MOVE planning. Diagnostic of benchmark validity, not a policy result.")
REP = {"S-Finish": "H0:S-Finish:c2", "S-Finish-linger": "H0:S-Finish-linger:c4:l3",
       "S-Pause-visible": "H0:S-Pause-visible:p4:c2", "S-Pause-away": "H0:S-Pause-away:p4:c2",
       "S-Away-Release": "H0:S-Away-Release:s1:c2"}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_(w, h):
    f = plt.figure(figsize=(w, h), facecolor=SURF)
    return f


def track(ax, y, vals, cmap, labels):
    for t, v in enumerate(vals):
        ax.add_patch(plt.Rectangle((t, y), 0.96, 0.9, color=cmap.get(v, NEUTRAL), lw=0))
        ax.text(t + 0.48, y + 0.45, labels.get(v, "?"), ha="center", va="center", fontsize=6.5,
                color="#0b0b0b" if cmap.get(v) in (CAT[3], NEUTRAL, WARN) else "white")


def v_e0a(runs, out):
    zc = {"DESK": CAT[0], "SHELF_SIDE": CAT[1], "AWAY": NEUTRAL}
    zl = {"DESK": "D", "SHELF_SIDE": "S", "AWAY": "a"}
    cc = {"HELD": CAT[2], "PARKED": CAT[3], "RELEASED": CAT[4]}
    cl = {"HELD": "H", "PARKED": "P", "RELEASED": "R"}
    pc = {"DESK_FLOOR": CAT[1], "L4": CAT[0], "L3": CAT[0], "HELD": CAT[2]}
    pl = {"DESK_FLOOR": "DF", "L4": "L4", "L3": "L3", "HELD": "h"}
    f = fig_(13, 11)
    axs = f.subplots(5, 1)
    for ax, (fam, cid) in zip(axs, REP.items()):
        style(ax)
        y = 0
        names = []
        for pol in ("Immediate", "Never"):
            s = runs[f"{cid}|{pol}|unaware"]
            rows = rows_of(s)
            mv = {m["tick"] for m in s["moves"]}
            track(ax, y, ["MOVE" if t in mv else "WAIT" for t in range(len(rows))], {"MOVE": GOOD, "WAIT": GRID},
                  {"MOVE": "M", "WAIT": ""})
            track(ax, y + 1, ["HELD" if r["holding"] == "cube1" else r["placements_post"]["cube1"] for r in rows], pc, pl)
            track(ax, y + 2, [commitment(r) for r in rows], cc, cl)
            track(ax, y + 3, [r["resident_zone"] for r in rows], zc, zl)
            names += [f"{pol}: robot", f"{pol}: cube1 place", f"{pol}: commitment", f"{pol}: resident zone"]
            y += 4.4
        ax.set_yticks([0.45, 1.45, 2.45, 3.45, 4.85, 5.85, 6.85, 7.85])
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlim(0, max(len(rows_of(runs[f"{cid}|Never|unaware"])), 1))
        ax.set_ylim(-0.2, 8.9)
        ax.set_title(f"{fam}  ({cid.split(':', 1)[1]}, H0, Unaware)", fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(0, 26, 2))
    axs[-1].set_xlabel("household tick (15 min)", fontsize=8, color=INK2)
    f.suptitle("V-E0a  Factorial timelines: commitment (H/P/R) vs visible behaviour (zone D/S/a), cube1 placement, "
               "robot action (M = MOVE)", fontsize=11, color=INK, x=0.01, ha="left")
    f.text(0.01, 0.005, SCOPE, fontsize=7, color=INK2)
    f.tight_layout(rect=(0, 0.015, 1, 0.97))
    f.savefig(out / "V-E0a_factorial_timelines.png", dpi=130)
    plt.close(f)


def v_e0b(causal, opp, out, tag="", title_extra="H0, Unaware"):
    cols = {"helpful": GOOD, "harmful": CRITICAL, "trade-off": WARN, "neutral": NEUTRAL}
    lab = {"helpful": "+", "harmful": "−", "trade-off": "±", "neutral": "0"}
    cids = sorted(causal)
    Tm = max(x["k"] for c in causal.values() for x in c["probes"]) + 1
    f = fig_(13, 0.3 * len(cids) + 2.2)
    ax = f.add_subplot(111)
    style(ax)
    for i, cid in enumerate(cids):
        y = len(cids) - 1 - i
        for p in causal[cid]["probes"]:
            ax.add_patch(plt.Rectangle((p["k"], y), 0.94, 0.86, color=cols[p["class"]], lw=0))
            ax.text(p["k"] + 0.47, y + 0.43, lab[p["class"]] + ("P" if p["commitment_at_k"] == "PARKED" else ""),
                    ha="center", va="center", fontsize=6.5, color="#0b0b0b" if p["class"] in ("trade-off", "neutral")
                    else "white")
        o = opp.get(cid, {}).get("move_ticks", {})
        for pol, mk in (("Immediate", "I"), ("History-v0", "H")):
            for t, _ in o.get(pol, [])[:3]:
                ax.text(t + (0.15 if mk == "I" else 0.8), y + 0.95, mk, fontsize=5.5, color=INK, ha="center")
    ax.set_yticks([len(cids) - 1 - i + 0.43 for i in range(len(cids))])
    ax.set_yticklabels([c.split(":", 1)[1] for c in cids], fontsize=7)
    ax.set_xlim(0, Tm)
    ax.set_ylim(-0.2, len(cids) + 0.4)
    ax.set_xticks(range(0, Tm + 1, 2))
    ax.set_xlabel("probe MOVE tick k (MoveAt(k); privileged schedule, diagnostic only)", fontsize=8, color=INK2)
    hs = [plt.Rectangle((0, 0), 1, 1, color=cols[k]) for k in cols]
    ax.legend(hs, [f"{lab[k]} {k}" for k in cols], fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=4, frameon=False, title="class vs matched Never (Pareto over 7 effort/A4 components; no scalar)",
              title_fontsize=7.5, alignment="left")
    f.suptitle(f"V-E0b{tag}  Opportunity map: outcome of a single MOVE at tick k, per dev cell ({title_extra}).\n"
               "Suffix P = object PARKED at k.  Letters above cells: first MOVE ticks of Immediate (I) / History-v0 (H)",
               fontsize=9.5, color=INK, x=0.01, ha="left")
    f.text(0.01, 0.005, SCOPE, fontsize=7, color=INK2)
    f.tight_layout(rect=(0, 0.02, 1, 0.95))
    f.savefig(out / f"V-E0b{tag}_opportunity_map.png", dpi=130)
    plt.close(f)


def v_e0c(dist, out):
    f = fig_(13, 5.2)
    a1, a2 = f.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    style(a1)
    style(a2)
    pt = dist["per_tick"]
    t = [x["tick"] for x in pt]
    a1.plot(t, [x["bayes_acc"] for x in pt], color=CAT[0], lw=2, marker="o", ms=4)
    a1.plot(t, [x["base_rate"] for x in pt], color=CAT[1], lw=2, ls="--")
    a1.text(5.6, 0.70, "Bayes accuracy\nfrom public history", fontsize=7.5, color=CAT[0], va="center")
    a1.text(7.4, 0.33, "base rate\n(majority class)", fontsize=7.5, color=CAT[1], va="center")
    a1.set_ylim(0, 1.05)
    a1.set_xlim(0, t[-1] + 4)
    a1.grid(color=GRID, lw=0.6)
    a1.set_xlabel("household tick", fontsize=8, color=INK2)
    a1.set_ylabel("accuracy of hidden commitment (HELD/PARKED/RELEASED)", fontsize=8, color=INK2)
    a1.set_title("Never, H0, 31 dev cases, equal weights (dev-grid quantity, not a population estimate)", fontsize=8,
                 color=INK, loc="left")
    pairs = dist["pairs"]
    for i, p in enumerate(pairs):
        y = len(pairs) - 1 - i
        a2.plot([0, p["never_history_divergence_tick"]], [y, y], color=CAT[0], lw=3, solid_capstyle="butt")
        if p["predicted_divergence_tick"] is not None:
            a2.plot(p["predicted_divergence_tick"], y, marker="|", ms=11, color=INK, mew=2)
        a2.text(max(p["never_history_divergence_tick"], p["predicted_divergence_tick"] or 0) + 0.4, y, f"{p['ticks_with_identical_history_but_different_commitment']}"
                " ticks hidden-diff", fontsize=6, va="center", color=INK2)
    a2.set_yticks(range(len(pairs)))
    a2.set_yticklabels([p["pair"] for p in reversed(pairs)], fontsize=6.5)
    a2.set_xlabel("ticks of identical public history (bar, measured) | DESIGN §2 v1 formula (tick mark; erratum: see addendum v1.1)", fontsize=8,
                  color=INK2)
    a2.set_xlim(0, 16)
    a2.grid(axis="x", color=GRID, lw=0.6)
    a2.set_title("Declared indistinguishable pairs under Never", fontsize=8, color=INK, loc="left")
    f.suptitle("V-E0c  How much of the hidden commitment is recoverable from public history", fontsize=11, color=INK,
               x=0.01, ha="left")
    f.text(0.01, 0.005, SCOPE, fontsize=7, color=INK2)
    f.tight_layout(rect=(0, 0.03, 1, 0.95))
    f.savefig(out / "V-E0c_history_information.png", dpi=130)
    plt.close(f)


def v_e0d(runs, out):
    keys = list(PARETO_KEYS) + ["corrective_relocations"]
    aw = ("unaware", "witnessed", "informed")
    pols = ("Never", "Immediate", "History-v0")
    agg = {p: {a: defaultdict(list) for a in aw} for p in pols}
    for s in runs.values():
        if s["case_kind"] != "grid" or s["policy"] not in pols or s["awareness"] not in aw:
            continue
        v = pareto_vector(s["e0"])
        v["corrective_relocations"] = s["e0"]["effort"]["episode"]["corrective_relocations"]
        for k in keys:
            agg[s["policy"]][s["awareness"]][k].append(v[k])
    f = fig_(14, 6.5)
    axs = f.subplots(2, 4).ravel()
    for ax, k in zip(axs, keys):
        style(ax)
        for j, a in enumerate(aw):
            for i, p in enumerate(pols):
                vals = agg[p][a][k]
                if not vals or (p == "Never" and a != "unaware"):   # Never x aware = 3 invariance cases only: not comparable
                    continue
                x = i + (j - 1) * 0.27
                ax.bar(x, np.sum(vals), width=0.25, color=CAT[j], edgecolor=SURF, lw=1)
                ax.text(x, np.sum(vals), f"{int(np.sum(vals))}", ha="center", va="bottom", fontsize=6, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(pols, fontsize=7)
        ax.set_title(f"{k} (sum over cases)", fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
    hs = [plt.Rectangle((0, 0), 1, 1, color=CAT[j]) for j in range(3)]
    f.legend(hs, list(aw), loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3, fontsize=8, frameon=False,
             title="resident awareness of robot MOVEs (every bar: sum over the same 47 dev cases, E0 grid H0+H2+H3)",
             title_fontsize=7.5, alignment="left")
    f.suptitle("V-E0d  Human-effort components and A4 Mess per awareness condition (components kept separate; no "
               "scalar, no weights)", fontsize=11, color=INK, x=0.01, ha="left")
    f.text(0.01, 0.005, SCOPE, fontsize=6.5, color=INK2)
    f.text(0.01, 0.022, "Never is shown for Unaware only (awareness cannot act without a MOVE; its witnessed/informed "
           "invariance check ran on 3 cases and is reported in tests/, not here).", fontsize=6.5, color=INK2)
    f.tight_layout(rect=(0, 0.04, 1, 0.88))
    f.savefig(out / "V-E0d_effort_components.png", dpi=130)
    plt.close(f)


def v_e0e(runs, t1, out):
    e0 = json.loads(json.dumps(__import__("e0core.config", fromlist=["load_e0"]).load_e0()))
    hh = e0["households"]
    f = fig_(13, 5.4)
    a1, a2 = f.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    for a in (a1, a2):
        style(a)
    a1.axis("off")
    hdr = ["household", "init cube1", "theta cube1", "WHERE", "remember-init", "last observed\nlayer (pre-start)",
           "fixed WHERE"]
    acc = t1["accuracy"]
    cells = []
    for h in ("H0", "H2", "H3"):
        ok = lambda key: "n/a (no obs. phase)" if acc[key][h] is None else "correct" if acc[key][h] == 1 else "wrong"  # noqa: E731
        cells.append([h, hh[h]["initial"]["cube1"], hh[h]["theta"]["cube1"], e0["robot"]["where"],
                      ok("remember_initial"), ok("last_observed_layer_before_start"), ok("fixed_where_L4")])
    tb = a1.table(cellText=cells, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 2.2)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        txt = cell.get_text().get_text()
        if r > 0 and c >= 4:
            cell.set_facecolor({"correct": "#d8f0d8", "wrong": "#f6d5d5"}.get(txt, SURF))
    a1.set_title("T1 (offline, abstract WHERE; never executed): theta estimators from public history", fontsize=8.5,
                 color=INK, loc="left")
    pols = ("Immediate", "History-v0")
    comps = ("mess_ticks", "corrective_relocations", "transports")
    data = defaultdict(lambda: defaultdict(list))
    for s in runs.values():
        if s["case_kind"] == "grid" and s["policy"] in pols and s["awareness"] == "witnessed":
            v = pareto_vector(s["e0"])
            v["corrective_relocations"] = s["e0"]["effort"]["episode"]["corrective_relocations"]
            for c in comps:
                data[(s["household"], s["policy"])][c].append(v[c])
    x = 0
    ticks, labels = [], []
    for h in ("H0", "H2", "H3"):
        for p in pols:
            d = data[(h, p)]
            for j, c in enumerate(comps):
                if not d[c]:
                    continue
                val = float(np.mean(d[c]))
                a2.bar(x + j * 0.27, val, width=0.25, color=CAT[j], edgecolor=SURF)
                a2.text(x + j * 0.27, val, f"{val:.2f}", fontsize=6, ha="center", va="bottom", color=INK)
            ticks.append(x + 0.27)
            labels.append(f"{h}\n{p}")
            x += 1
    a2.set_xticks(ticks)
    a2.set_xticklabels(labels, fontsize=7)
    a2.grid(axis="y", color=GRID, lw=0.6)
    hs = [plt.Rectangle((0, 0), 1, 1, color=CAT[j]) for j in range(3)]
    a2.legend(hs, [f"{c} (mean per case)" for c in comps], fontsize=7, frameon=False, loc="upper left")
    a2.set_title("Embodied MOVE to WHERE = L4 under Witnessed: H2 (theta = L3) triggers corrective relocations",
                 fontsize=8.5, color=INK, loc="left")
    f.suptitle("V-E0e  Households: preference evidence and the initialization-leakage control", fontsize=11, color=INK,
               x=0.01, ha="left")
    f.text(0.01, 0.005, SCOPE, fontsize=7, color=INK2)
    f.tight_layout(rect=(0, 0.03, 1, 0.94))
    f.savefig(out / "V-E0e_households_preference_evidence.png", dpi=130)
    plt.close(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0dir", type=Path, required=True)
    a = ap.parse_args()
    runs = load_runs(a.e0dir / "runs")
    tests = a.e0dir / "tests"
    out = a.e0dir / "viz"
    out.mkdir(exist_ok=True)
    rd = lambda n: json.loads((tests / f"{n}.json").read_text())  # noqa: E731
    v_e0a(runs, out)
    v_e0b(rd("T-causal"), rd("T-opportunity"), out)
    cw = rd("T-causal-witnessed")
    if cw:
        v_e0b(cw, {}, out, tag="w", title_extra="H0, Witnessed subset")
    v_e0c(rd("T-distinguish"), out)
    v_e0d(runs, out)
    v_e0e(runs, rd("T1-where"), out)
    print(sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
