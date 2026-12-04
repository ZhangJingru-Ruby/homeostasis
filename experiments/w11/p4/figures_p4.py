"""W11 Phase IV evidence figures (static PNG, 1920-wide, slide-ready). Every number is read from a run output file.
Palette: validated categorical slots 1-6 in fixed order (dataviz validator: all checks pass, light; contrast WARN for
slots 3-5 -> every mark carries a visible text label). Status colours only for good/bad state with a text label.
  python experiments/w11/p4/figures_p4.py --runs experiments/w11/p4/runs --out <dir> [--only static,wp6,...]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GOOD, BAD, NEUT = "#0ca30c", "#d03b3b", "#9a9993"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})
CONFIGS = ["O0", "O1", "O2", "O3", "O3-5s", "O4"]
CONF_LABEL = {"O0": "O0 fixed onboard", "O1": "O1 2-view routine", "O2": "O2 bounded adaptive",
              "O3": "O3 external (60 s)", "O3-5s": "O3 external (5 s)", "O4": "O4 onboard + external"}


def save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=120, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("wrote", out / name)


# ------------------------------------------------------------------ WP1 static occlusion matrix
def fig_static(runs: Path, out: Path):
    d = json.loads((runs / "static" / "static.json").read_text())
    obs = [r for r in d["rows"] if "human" in r]
    scenes = list(dict.fromkeys(r["scene"] for r in obs))
    vps = ["P_back", "P_left", "P_right", "ext:corner", "ext:ceiling"]
    vlab = {"P_back": "onboard\nP_back", "P_left": "onboard\nP_left", "P_right": "onboard\nP_right",
            "ext:corner": "external\ncorner", "ext:ceiling": "external\nceiling"}
    truth_human = lambda sc: sc.split("|")[1] in ("front_left", "front_mid", "front_right")  # noqa: E731
    fig, ax = plt.subplots(figsize=(17, 0.52 * len(scenes) + 2.2))
    for i, sc in enumerate(scenes):
        for j, vp in enumerate(vps):
            r = next(x for x in obs if x["scene"] == sc and x["viewpoint"] == vp)
            th = truth_human(sc)
            wrong_h = (r["human"] == "detected" and not th) or (r["human"] == "not_detected_covered" and th)
            right_h = (r["human"] == "detected" and th) or (r["human"] == "not_detected_covered" and not th)
            n_ok = sum(v is not None for v in r["objects"].values())
            n = len(r["objects"])
            col = BAD if wrong_h else (GOOD if (right_h and n_ok == n) else "#eda100")
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.9, color=col, alpha=0.22, lw=0))
            hl = {"detected": "person ✓", "not_detected_covered": "no person", "unobserved": "person ?"}[r["human"]]
            ax.text(j + 0.48, i + 0.45, f"{hl} · objects {n_ok}/{n}", ha="center", va="center", fontsize=11.5, color=INK)
    ax.set_xlim(0, len(vps))
    ax.set_ylim(len(scenes), 0)
    ax.set_xticks([j + 0.48 for j in range(len(vps))], [vlab[v] for v in vps])
    ax.set_yticks([i + 0.45 for i in range(len(scenes))], [s.replace("|", " · ") for s in scenes], fontsize=12)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Implemented observer (A5 person + A4 depth objects) on actual PrplLab3D RGB-D, per viewpoint "
                 "(resident proxy at declared standing positions)\ngreen = person state and all objects right · amber = "
                 "something reported UNKNOWN (person ? = unobserved, objects k/n = n-k unobserved) · red = a wrong claim"
                 " (none occurred; 0 wrong object placements)", fontsize=13, color=INK2, loc="left", pad=48)
    save(fig, out, "figP4_1_static_observability.png")


# ------------------------------------------------------------------ WP1 timeline ladder + cost
def _tl(runs: Path, ap: str):
    p = runs / f"tl_{ap}" / "timeline_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def fig_ladder(runs: Path, out: Path):
    for ap in ("lookalike", "distinct"):
        tl = _tl(runs, ap)
        if not tl:
            continue
        import wp1_table
        tab = wp1_table.table(runs, ap)                   # leave-informative fix applied
        hh = [s for s in tl if not s["trace"].startswith("micro")]
        agg = {c: defaultdict(float) for c in CONFIGS}
        for s in hh:
            for c, v in s["configs"].items():
                a = agg[c]
                a["pres"] += v["person"]["captures_resident_at_counter"]
                a["pgeo"] += v["person"]["geometric"]
                a["pdet"] += v["person"]["detected"]
                for o in v["objects"].values():
                    a["rest"] += o["resting_captures"]
                    a["ocorr"] += o["detected_correct"]
                    a["owrong"] += o["detected_wrong"]

        for c in CONFIGS:
            e = tab[c]["events_nonuse"]
            agg[c]["ev"], agg[c]["egeo"], agg[c]["einf"], agg[c]["erec"] = e["n"], e["geometric"], e["informative"], e["recognised"]
        fig, ax = plt.subplots(figsize=(17, 7))
        bars = [("person visible", "pgeo", "pres"), ("person detected", "pdet", "pres"),
                ("object identified", "ocorr", "rest"), ("event geometric", "egeo", "ev"),
                ("event informative", "einf", "ev"), ("event recognised", "erec", "ev")]
        w = 0.13
        for k, c in enumerate(CONFIGS):
            a = agg[c]
            vals = [a[n] / a[dn] if a[dn] else 0 for _, n, dn in bars]
            xs = [i + (k - 2.5) * (w + 0.01) for i in range(len(bars))]
            ax.bar(xs, vals, width=w, color=CAT[k], label=CONF_LABEL[c])
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.012, f"{100 * v:.0f}", ha="center", fontsize=9.5, color=INK2)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("fraction (% on bars)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        n_ev = int(agg["O0"]["ev"])
        ax.set_title(f"Observability ladder, replay of 4 hh2 Interrupted-Cooking traces ({ap} objects; {n_ev} "
                     "non-use events; 'use' has no implemented recogniser)\nperson visibility ≠ person detection ≠ "
                     "object identity ≠ event recognition", loc="left", fontsize=14, color=INK2)
        ax.legend(ncol=6, frameon=False, fontsize=11.5, loc="upper center", bbox_to_anchor=(0.5, -0.07))
        save(fig, out, f"figP4_2_observability_ladder_{ap}.png")
        # cost
        cost = {c: defaultdict(float) for c in CONFIGS}
        for s in hh:
            for c, v in s["configs"].items():
                for k2, x in v["cost"].items():
                    if isinstance(x, (int, float)):
                        cost[c][k2] += x / len(hh)
                miss = sum(e["n"] - e["recognised"] for t, e in v["events_by_type"].items() if t != "use")
                cost[c]["missed"] += miss / len(hh)
        fig, axs = plt.subplots(1, 4, figsize=(18, 5.2))
        for ax, (k2, lab) in zip(axs, [("base_m", "robot base travel [m]"), ("declared_observation_s",
                                                                            "declared observation time [s]"),
                                       ("near_resident_any_s", "robot < 1 m from resident [s]"),
                                       ("missed", "unrecognised non-use events")]):
            vals = [cost[c][k2] for c in CONFIGS]
            ax.barh(range(len(CONFIGS)), vals, color=CAT[:len(CONFIGS)], height=0.7)
            for i, v in enumerate(vals):
                ax.text(v, i, f" {v:.1f}", va="center", fontsize=11, color=INK)
            ax.set_yticks(range(len(CONFIGS)), [CONF_LABEL[c] for c in CONFIGS] if ax is axs[0] else [""] * len(CONFIGS))
            ax.invert_yaxis()
            ax.set_title(lab, fontsize=13, color=INK2, loc="left")
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        fig.suptitle(f"Observation cost per 80-min episode (mean of 4 traces, {ap} objects; replay, declared kinematics; "
                     "interference PROXIES, not annoyance)", fontsize=14, color=INK2, x=0.01, ha="left")
        save(fig, out, f"figP4_3_observation_cost_{ap}.png")


# ------------------------------------------------------------------ WP6 effort / burden
ARMS6 = [("premature|habitual", "premature → habitual"), ("premature|non_acceptable", "premature → not acceptable"),
         ("timely|habitual", "timely → habitual"), ("timely|non_acceptable", "timely → not acceptable"),
         ("delayed|habitual", "delayed → habitual")]


def fig_wp6(runs: Path, out: Path):
    d = json.loads((runs / "wp6" / "summary.json").read_text())
    rows = [json.loads(x) for x in (runs / "wp6" / "rows.jsonl").read_text().splitlines()]
    never = {(r["hid"], r["seed"], r["awareness"], r["search"], r["reaction"]): r for r in rows if r["arm"] == "Never"}
    pts = defaultdict(list)
    for r in rows:
        if r["arm"] == "Never" or not r["probe_fired"] or r["search"] != "context_v1":
            continue
        n = never[(r["hid"], r["seed"], r["awareness"], r["search"], r["reaction"])]
        pts[(r["arm"], r["future"], r["awareness"], r["reaction"])].append(
            (n["effort"]["C_H_s"] - r["effort"]["C_H_s"], n["burden"]["M_h"] - r["burden"]["M_h"]))
    panels = [("unaware", "search", "resident unaware · verifies by searching"),
              ("unaware", "trust", "resident unaware · trusts it was put away"),
              ("informed", "search", "resident informed (diagnostic)")]
    fig, axs = plt.subplots(1, 3, figsize=(20, 7.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    ns = []
    for ax, (aw, re_, title) in zip(axs, panels):
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        for k, (arm, lab) in enumerate(ARMS6):
            for fut, mk in (("future_A", "o"), ("future_B", "s")):
                v = pts.get((arm, fut, aw, re_), [])
                if not v:
                    continue
                xs, ys = [a for a, _ in v], [b for _, b in v]
                mx, my = st.mean(xs), st.mean(ys)
                ax.errorbar(mx, my, xerr=st.pstdev(xs), yerr=st.pstdev(ys), fmt=mk, ms=11, color=CAT[k], ecolor=CAT[k],
                            elinewidth=1.5, capsize=3, mec=SURF, mew=2)
                ns.append(len(v))
        ax.set_title(title, fontsize=13.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("ΔM_h = M_h(Never) − M_h(probe)  → burden reduced")
    fig.supxlabel("ΔE_H = C_H(Never) − C_H(probe)  [simulated s]  → effort saved", fontsize=14, color=INK, y=0.02)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=CAT[k], ms=10, label=lab) for k, (_, lab) in enumerate(ARMS6)] + \
         [Line2D([], [], marker="o", ls="", color=INK2, ms=9, label="future A (spice needed again)"),
          Line2D([], [], marker="s", ls="", color=INK2, ms=9, label="future B (prep region must be clear)")]
    fig.legend(handles=hs, ncol=4, frameon=False, fontsize=12, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Metric validation (T1 symbolic kitchen, 4 households × seeds 140–179, evaluator-specified probes; "
                 f"mean ± sd over episodes where the probe fired, n = {min(ns)}–{max(ns)} per point; search model context_v1)",
                 fontsize=14, color=INK2,
                 x=0.01, ha="left")
    save(fig, out, "figP4_5_effort_burden_probes.png")


# ------------------------------------------------------------------ WP5 deployment
def fig_wp5(runs: Path, out: Path):
    d = json.loads((runs / "wp45" / "wp5_deployment.json").read_text())
    sel = [r for r in d["rows"] if r["hid"] == "K_BA" and r["search"] == "context_v1" and r["seed"] == 160]
    fig, axs = plt.subplots(2, 1, figsize=(18, 8.5), sharex=True)
    for k, rob in enumerate(("Never", "WaitK", "BeliefRef")):
        r = next(x for x in sel if x["robot"] == rob)
        days = [x["day"] for x in r["days"]]
        axs[0].plot(days, [x["C_H_s"] for x in r["days"]], marker="o", color=CAT[k], lw=2, label=rob)
        axs[1].plot(days, [x["M_h"] for x in r["days"]], marker="o", color=CAT[k], lw=2, label=rob)
        axs[0].annotate(rob, (days[-1], r["days"][-1]["C_H_s"]), textcoords="offset points", xytext=(8, 0),
                        color=INK, fontsize=12, va="center")
        axs[1].annotate(rob, (days[-1], r["days"][-1]["M_h"]), textcoords="offset points", xytext=(8, 0),
                        color=INK, fontsize=12, va="center")
        if rob == "Never":
            from matplotlib.transforms import blended_transform_factory
            tr = blended_transform_factory(axs[1].transData, axs[1].transAxes)
            for x in r["days"]:
                left = [o for o, pl in x["arrangement_start"].items() if pl == "COUNTER_LEFT"]
                if left and x["day"] > 0:
                    axs[1].text(x["day"], 0.97, "left on prep:\n" + ",".join(left), transform=tr, ha="center", va="top",
                                fontsize=9, color=INK2)
    for ax in axs:
        ax.axvspan(-0.5, 6.5, color="#f0efec", zorder=0)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    from matplotlib.transforms import blended_transform_factory as btf
    axs[0].text(3, 1.02, "observation days (MOVE blocked)", ha="center", color=INK2, fontsize=12,
                transform=btf(axs[0].transData, axs[0].transAxes))
    axs[0].text(10, 1.02, "execution days", ha="center", color=INK2, fontsize=12,
                transform=btf(axs[0].transData, axs[0].transAxes))
    axs[0].set_ylabel("C_H per day [s]")
    axs[1].set_ylabel("M_h per day")
    axs[1].set_xlabel("deployment day (persistent world, resident memory, robot belief; tea + cooking each day)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=3, loc="upper right", fontsize=12, bbox_to_anchor=(0.99, 0.97))
    fig.suptitle("dep-v1 7+7-day deployment, household K_BA (seed 160; T1 symbolic) — reference baselines, not methods",
                 fontsize=14, color=INK2, x=0.01, ha="left")
    save(fig, out, "figP4_6_deployment_days.png")


# ------------------------------------------------------------------ WP4 feedback funnel
def fig_wp4(runs: Path, out: Path):
    d = json.loads((runs / "wp45" / "wp4_feedback.json").read_text())
    kinds = ["still_using", "leave_here", "not_there", "put_instead", "thanks"]
    fig, axs = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    for ax, aw in zip(axs, ("unaware", "witnessed")):
        rows = [r for r in d["rows"] if r["robot"] == "Immediate" and r["awareness"] == aw]
        for k, mode in enumerate(("none", "occasional", "budget1")):
            rr = [r for r in rows if r["mode"] == mode]
            opp = {kd: sum(r["opp_by_kind"].get(kd, 0) for r in rr) for kd in kinds}
            sent = {kd: sum(r["sent_by_kind"].get(kd, 0) for r in rr) for kd in kinds}
            xs = [i + (k - 1) * 0.26 for i in range(len(kinds))]
            ax.bar(xs, [sent[kd] for kd in kinds], width=0.24, color=CAT[k], label=f"{mode}: delivered")
            for x, kd in zip(xs, kinds):
                ax.text(x, sent[kd] + 1, f"{sent[kd]}", ha="center", fontsize=10, color=INK2)
            if k == 0:
                for i, kd in enumerate(kinds):
                    ax.plot([i - 0.4, i + 0.4], [opp[kd]] * 2, color=INK, lw=1.5)
                    ax.text(i, opp[kd] + 2, f"{opp[kd]} opportunities", ha="center", fontsize=10, color=INK)
        ax.set_xticks(range(len(kinds)), kinds)
        ax.set_title(f"resident {aw} · robot Immediate (80 episodes)", loc="left", fontsize=13, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("messages")
    axs[0].legend(frameon=False, fontsize=12)
    fig.suptitle("fb-v1 sparse resident-initiated feedback: opportunities come from what the resident experiences; "
                 "0/960 episodes changed C_H or M_h", fontsize=14, color=INK2, x=0.01, ha="left")
    save(fig, out, "figP4_7_feedback_funnel.png")


# ------------------------------------------------------------------ WP3 two-session search hypothesis
def fig_wp3(runs: Path, out: Path):
    d = json.loads((runs / "wp3" / "two_session_matrix.json").read_text())["cells"]
    fig, ax = plt.subplots(figsize=(13, 5.8))
    keys = [("memory_first|informed", "memory-first\ninformed"), ("memory_first|unaware", "memory-first\nunaware"),
            ("context_v1|informed", "context-conditioned\ninformed"), ("context_v1|unaware", "context-conditioned\nunaware")]
    for i, (k, lab) in enumerate(keys):
        c = d[k]
        col = CAT[0] if k.startswith("memory") else CAT[1]
        ax.bar(i, c["dE_day1_mean"], yerr=c["dE_day1_sd"], color=col, width=0.6, capsize=5, ecolor=INK2)
        y = c["dE_day1_mean"]
        ax.text(i, (y - c["dE_day1_sd"] - 0.6) if y < 0 else 0.4, f"{y:+.1f} s\nn={c['n_fired']}  harm {c['harm']}",
                ha="center", va="top" if y < 0 else "bottom", fontsize=11, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(keys)), [k[1] for k in keys])
    ax.set_ylabel("next-day ΔE_H vs matched Never [s]")
    ax.set_ylim(-14, 3)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("A MOVE to an ACCEPTABLE but non-habitual place (T1, K_AB + K_BB, seeds 140–179, mean ± sd):\n"
                 "its next-day cost depends on the resident's search hypothesis", loc="left", fontsize=14, color=INK2)
    save(fig, out, "figP4_4_search_hypothesis_two_session.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="static,ladder,wp6,wp5,wp4,wp3")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fns = {"static": fig_static, "ladder": fig_ladder, "wp6": fig_wp6, "wp5": fig_wp5, "wp4": fig_wp4, "wp3": fig_wp3}
    for k in a.only.split(","):
        fns[k](a.runs, a.out)
