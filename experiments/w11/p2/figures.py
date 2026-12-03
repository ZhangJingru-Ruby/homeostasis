"""W11 Phase II G6.4 figures. Conceptual diagrams are titled CONCEPTUAL; result plots read ACTUAL run outputs only.
  python experiments/w11/p2/figures.py --p2 <weeks/W11_*/experiments/P2> --out <dir> --sha <app sha>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CAT = {"find": "#2a78d6", "retrieve": "#eb6834", "clear": "#1baf7a", "recover": "#eda100", "tidy": "#9a9890",
       "activity": "#dcdbd6", "idle": "#f0efec"}
PROV = {"private": "#f6d7c7", "public": "#cde2fb", "truth": "#e4e3df", "robot_self": "#c9eedf", "prior": "#fbe7b3",
        "eval": "#e6dff8"}
POL = {"Never": "#52514e", "Immediate": "#2a78d6", "WaitK": "#eb6834", "OracleRelease": "#1baf7a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def box(ax, x, y, w, h, text, fc, fs=8.5, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=fc, ec=INK2, lw=1,
                                ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, ls="-", col=INK2, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=col, lw=1.2, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.012, text, fontsize=7.5, color=INK2, ha="center")


def caption(fig, txt):
    fig.text(0.01, 0.005, txt, fontsize=7.5, color=INK2, ha="left", va="bottom")


# ------------------------------------------------------------------ 1 architecture + provenance (conceptual)
def fig1(out, sha):
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Fig. 1 — Learner-ready Homeostasis system: components and information provenance (CONCEPTUAL map of "
                 "implemented code)", fontsize=11, loc="left")
    cols = [("HOUSEHOLD (private)", 0.01, PROV["private"]), ("SHARED WORLD (truth)", 0.265, PROV["truth"]),
            ("ROBOT (public / robot_self)", 0.52, PROV["public"]), ("MEASUREMENT (evaluator)", 0.775, PROV["eval"])]
    for t, x, c in cols:
        ax.add_patch(FancyBboxPatch((x, 0.06), 0.235, 0.86, boxstyle="round,pad=0.005", fc=c, ec="none", alpha=0.35))
        ax.text(x + 0.118, 0.94, t, ha="center", fontsize=10, fontweight="bold", color=INK)
    H = [("HouseholdProfile\nΘ_h(o,c) sets · timing habit", 0.80), ("ActivityProgram\nReading · Interrupted Cooking", 0.66),
         ("ResidentController\ncommitments · memory", 0.52), ("HumanExecutor\nprimitives · TimeModel", 0.38),
         ("HumanEmbodiment\nproxy on declared route", 0.24)]
    for t, y in H:
        box(ax, 0.025, y, 0.205, 0.1, t, PROV["private"])
    W = [("WorldPort\nT1 symbolic · Shelf3D+ · PrplLab3D", 0.66), ("SceneBinding (prior)\nzones · slots · routes · PREP", 0.52),
         ("Robot capability (prior)\nsources · destinations", 0.38)]
    for t, y in W:
        box(ax, 0.28, y, 0.205, 0.1, t, PROV["truth"] if "World" in t else PROV["prior"])
    Rb = [("Observer\nvis.-filtered | privileged", 0.80), ("PublicHistory + events\nobserved · inferred · robot_self", 0.66),
          ("HouseholdBelief (learner slot)\nreference counts · per household", 0.52), ("HouseholdPolicy\nWAIT / MOVE(o, ℓ)", 0.38),
          ("Planning + Manipulation\nprivileged plan · strict scoring", 0.24)]
    for t, y in Rb:
        box(ax, 0.535, y, 0.205, 0.1, t, PROV["public"] if "Planning" not in t else PROV["robot_self"])
    M = [("A4 evaluator (frozen)\nlegacy schema, untouched", 0.80), ("EffortBurdenMeter (W07)\nC_H (1) · ΔE_H (2) · M_h (3-5)", 0.66),
         ("EpisodeSeries\nhousehold id · episode id · S0", 0.52), ("Renderer (W03 layout)\ntrace-driven · EVAL muted", 0.38),
         ("INFORM / ASK (D6)\ninterface only", 0.24)]
    for t, y in M:
        box(ax, 0.79, y, 0.205, 0.1, t, PROV["eval"], ls=":" if "INFORM" in t else "-")
    arrow(ax, (0.128, 0.80), (0.128, 0.76))
    arrow(ax, (0.128, 0.66), (0.128, 0.62))
    arrow(ax, (0.128, 0.52), (0.128, 0.48))
    arrow(ax, (0.23, 0.43), (0.28, 0.70), text="guarded writes")
    arrow(ax, (0.128, 0.38), (0.128, 0.34))
    arrow(ax, (0.485, 0.73), (0.535, 0.84), text="observe")
    arrow(ax, (0.637, 0.80), (0.637, 0.76))
    arrow(ax, (0.637, 0.66), (0.637, 0.62))
    arrow(ax, (0.637, 0.52), (0.637, 0.48))
    arrow(ax, (0.637, 0.38), (0.637, 0.34))
    arrow(ax, (0.535, 0.29), (0.45, 0.66))
    ax.text(0.47, 0.30, "MOVE\n(env.step)", fontsize=7.5, color=INK2)
    arrow(ax, (0.485, 0.70), (0.23, 0.56), ls="--", text="encountered state", rad=0.15)
    ax.text(0.8925, 0.905, "reads truth + private state; never read by the robot", ha="center", fontsize=7.5, color=INK2)
    ax.text(0.535, 0.13, "Dotted: future method (learner algorithm), INFORM/ASK actions, sensor-grounded object channel in the new loop.\n"
            "The policy and belief never read the household column (import + token tests).", fontsize=8, color=INK2)
    caption(fig, f"Source: experiments/w11/p2/hh2 @ {sha} · edges = data flow implemented in code · tiers labelled per run · "
                 "conceptual layout, not a measurement")
    fig.savefig(out / "fig1_architecture_provenance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 2 human mechanism (conceptual)
def fig2(out, sha):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Fig. 2 — How the Human works: activity hierarchy and primitive execution (CONCEPTUAL, from code)",
                 loc="left", fontsize=11)
    box(ax, 0.01, 0.62, 0.17, 0.22, "HouseholdProfile\n(private)\ntiming habit ×\nplacement preference", PROV["private"])
    box(ax, 0.21, 0.62, 0.17, 0.22, "Intentions ω\n(drawn once per\nhousehold × episode;\nidentical across policies)", PROV["private"])
    box(ax, 0.41, 0.62, 0.17, 0.22, "ActivityProgram\nsteps · required objects ·\nrequired clear region ·\nsuspend / resume", PROV["private"])
    box(ax, 0.61, 0.62, 0.17, 0.22, "ResidentController\nnext primitive from\nmemory + own looks +\nown outcomes", PROV["private"])
    box(ax, 0.81, 0.62, 0.18, 0.22, "Primitives\nnavigate · inspect · take\ncarry · use · put_down\nwait · clear · put_back", PROV["private"])
    for a, b in ((0.18, 0.21), (0.38, 0.41), (0.58, 0.61), (0.78, 0.81)):
        arrow(ax, (a, 0.73), (b, 0.73))
    box(ax, 0.61, 0.20, 0.17, 0.24, "HumanExecutor\nfeasibility checked at\nt_end on the ACTUAL world\n(robot may have acted)", PROV["truth"])
    box(ax, 0.81, 0.20, 0.18, 0.24, "TimeModel record\nt_start, t_end, formula\n(route m / v_walk, t_inspect,\nt_take, t_put) · category", PROV["eval"])
    box(ax, 0.41, 0.20, 0.17, 0.24, "WorldPort write\n(guarded; robot\nuntouched) → outcome\n(found / not found / obstructed)", PROV["truth"])
    box(ax, 0.21, 0.20, 0.17, 0.24, "Reactions\nsearch (find) · retrieve\nclear PREP (footprint)\nrecover · abandon", PROV["private"])
    arrow(ax, (0.90, 0.62), (0.70, 0.44))
    arrow(ax, (0.61, 0.32), (0.58, 0.32))
    arrow(ax, (0.78, 0.32), (0.81, 0.32))
    arrow(ax, (0.41, 0.32), (0.38, 0.32))
    arrow(ax, (0.30, 0.44), (0.66, 0.62), ls="--", text="outcome → memory → next decision", rad=-0.25)
    ax.text(0.01, 0.06, "Reactions are never triggered by robot-correctness labels: the resident only learns what it looks at "
            "(t_inspect per placement) or witnesses (awareness condition).", fontsize=8.5, color=INK2)
    caption(fig, f"Source: hh2/resident.py, hh2/activity.py, hh2/profile.py @ {sha}")
    fig.savefig(out / "fig2_human_mechanism.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3 programs (conceptual, from code)
def fig3(out, sha):
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.6))
    for ax in axs:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    ax = axs[0]
    ax.set_title("Fig. 3a — Reading program (objects: book; mug in the `mug` variant) — CONCEPTUAL, from hh2/activity.py",
                 loc="left", fontsize=10.5)
    steps = [("fetch book\n(L3/L4 by memory)", 0.01), ("read 1\n(holding)", 0.15), ("park book\nWORKTOP·park", 0.29)]
    for t, x in steps:
        box(ax, x, 0.55, 0.12, 0.3, t, PROV["private"], fs=8.5)
    for a in (0.13, 0.27):
        arrow(ax, (a, 0.7), (a + 0.02, 0.7))
    br = [("finish: release · leave", 0.82, "#c9eedf"), ("pause_resume: AWAY p → back → take book\n(search if moved) → read 2", 0.58, "#cde2fb"),
          ("mug: fetch mug (2nd object) → WORKTOP·side →\ntake book → read → DRINK (needs mug) → read", 0.34, "#fbe7b3"),
          ("pause_abandon: AWAY, never returns (release)", 0.10, "#f6d7c7")]
    for t, y, c in br:
        box(ax, 0.47, y, 0.33, 0.17, t, c, fs=8)
        arrow(ax, (0.41, 0.7), (0.47, y + 0.085))
    box(ax, 0.84, 0.35, 0.15, 0.3, "self-cleanup\n(habit, delay)\nput back to θ (tidy)\nor search (find)", PROV["eval"], fs=8)
    ax = axs[1]
    ax.set_title("Fig. 3b — Interrupted Cooking (objects: spice + bowl; clear region PREP by footprint) — CONCEPTUAL",
                 loc="left", fontsize=10.5)
    steps = [("fetch spice + bowl\n(one trip)", 0.01), ("put bowl→park\nspice→PREP slot", 0.15), ("cook step 1\n(both in use)", 0.29)]
    for t, x in steps:
        box(ax, x, 0.55, 0.12, 0.3, t, PROV["private"], fs=8.5)
    for a in (0.13, 0.27):
        arrow(ax, (a, 0.7), (a + 0.02, 0.7))
    box(ax, 0.43, 0.55, 0.12, 0.3, "suspend: AWAY\n(private: which\nobjects still needed)", "#fbe7b3", fs=8)
    arrow(ax, (0.41, 0.7), (0.43, 0.7))
    box(ax, 0.60, 0.62, 0.38, 0.3, "future A: needs SPICE + bowl again → take each where remembered;\nif moved → search (find) + bring back (retrieve) → cook 2",
        "#cde2fb", fs=8.5)
    box(ax, 0.60, 0.12, 0.38, 0.4, "future B: spice released at suspension (step-1 ingredient);\nneeds BOWL + PREP region clear: footprint overlap test;\n"
        "obstruction → clear (aside or to θ, household rule) → knead\nmoving the bowl is NOT helpful (still needed)", "#c9eedf", fs=8.5)
    arrow(ax, (0.55, 0.72), (0.60, 0.77))
    arrow(ax, (0.55, 0.66), (0.60, 0.32))
    caption(fig, f"Source: hh2/activity.py @ {sha}; variants drawn from the household timing habit (profile); consequences from the world")
    fig.savefig(out / "fig3_programs.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 4 effort from intervals (actual)
def load_actions(d: Path):
    return [json.loads(x) for x in (d / "resident_actions.jsonl").read_text().splitlines() if x.strip()]


def fig4(out, ep_dir: Path, sha, pairs):
    fig, axs = plt.subplots(len(pairs), 2, figsize=(14, 1.9 * len(pairs) + 1.0), gridspec_kw={"width_ratios": [1.5, 1.2]})
    org = ("find", "retrieve", "clear", "recover", "tidy")
    for row, (label, tag) in zip(axs, pairs):
        acts = load_actions(ep_dir / tag)
        s = json.loads((ep_dir / tag / "summary.json").read_text())
        ax, az = row
        for r in acts:
            ax.barh(0, r["t_end"] - r["t_start"], left=r["t_start"], height=0.5, color=CAT.get(r["category"], "#ccc"),
                    edgecolor="none")
        ev = [r for r in acts if r["category"] in ("find", "retrieve", "clear", "recover")] or \
            [r for r in acts if r["category"] == "tidy"]
        e = s["effort"]
        ax.set_yticks([])
        ax.set_title(label, fontsize=9.5, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        for m in s["moves"]:
            ax.axvline(m["t"], color=INK, lw=1, ls="--")
            ax.text(m["t"] + 8, -0.42, f"robot MOVE {m['target']}→{m['dest']}", fontsize=7.5, color=INK)
        ax.set_ylim(-0.5, 0.35)
        if ev:
            t0, t1 = min(r["t_start"] for r in ev) - 15, max(r["t_end"] for r in ev) + 15
            ax.axvspan(t0, t1, color="#eb6834", alpha=0.12)
            k = 0
            for r in acts:
                if r["t_end"] < t0 or r["t_start"] > t1:
                    continue
                az.barh(0, r["t_end"] - r["t_start"], left=r["t_start"], height=0.5, color=CAT.get(r["category"], "#ccc"),
                        edgecolor=SURF, lw=1)
                if r["prim"] not in ("use", "wait") and r["duration_s"] >= 2.5:
                    az.text((max(r["t_start"], t0) + min(r["t_end"], t1)) / 2, 0.3 + 0.11 * (k % 3),
                            f"{r['prim'].replace('_down', '').replace('navigate', 'walk')}{' ' + r['obj'] if r['obj'] else ''}",
                            fontsize=6.5, ha="center", color=INK)
                    k += 1
            az.set_xlim(t0, t1)
        else:
            az.text(0.5, 0.5, "no organizational actions", transform=az.transAxes, ha="center", color=INK2, fontsize=9)
        az.set_yticks([])
        az.set_ylim(-0.4, 0.7)
        az.set_title(f"C_H = {e['C_H_s']:.1f} s   (find {e['by_category_s'].get('find', 0):.1f} · retrieve "
                     f"{e['by_category_s'].get('retrieve', 0):.1f} · clear {e['by_category_s'].get('clear', 0):.1f} · recover "
                     f"{e['by_category_s'].get('recover', 0):.1f});  tidy {e['tidy_s_not_in_eq1']:.1f} s not in eq. 1",
                     fontsize=8.3, loc="left")
        az.grid(axis="x", color=GRID, lw=0.6)
    axs[-1, 0].set_xlabel("household time [s] (whole episode; shaded = zoom window)")
    axs[-1, 1].set_xlabel("zoom: eq. (1) actions ± 15 s (tidy if none) [s]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT[k]) for k in ("find", "retrieve", "clear", "recover", "tidy", "activity", "idle")]
    fig.legend(handles, ["find", "retrieve", "clear", "recover", "tidy (not eq.1)", "activity", "idle/away"], ncol=7,
               loc="upper center", frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Fig. 4 — Human Effort C_H (W07 eq. 1) = sum of executed, non-overlapping find/retrieve/clear/recover "
                 "intervals (ACTUAL embodied Shelf3D+ traces)", fontsize=11, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    caption(fig, f"Episodes: {', '.join(t for _, t in pairs)} · app {sha} · durations = declared TimeModel (v_walk 1.0 m/s, "
                 "t_inspect 4 s, take/put 3 s), uncalibrated")
    fig.savefig(out / "fig4_effort_intervals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 5 burden (actual)
def fig5(out, ep_dir: Path, sha, pairs):
    fig, axs = plt.subplots(len(pairs), 1, figsize=(12.5, 2.0 * len(pairs) + 0.8), sharex=True)
    for ax, (label, tag) in zip(axs, pairs):
        segs = json.loads((ep_dir / tag / "burden_segments.json").read_text())
        s = json.loads((ep_dir / tag / "summary.json").read_text())
        xs, ys = [], []
        for g in segs:
            xs += [g["t0"], g["t1"]]
            ys += [g["D"], g["D"]]
        ax.fill_between(xs, ys, step=None, color="#2a78d6", alpha=0.25, lw=0)
        ax.plot(xs, ys, color="#2a78d6", lw=2)
        objs = sorted({o for g in segs for o in g["off"]})
        for i, o in enumerate(objs):
            for g in segs:
                if o in g["off"]:
                    ax.plot([g["t0"], g["t1"]], [-0.07 - 0.05 * i] * 2, color=INK2, lw=3, solid_capstyle="butt")
            ax.text(-60, -0.07 - 0.05 * i, o, fontsize=7, ha="right", va="center", color=INK2)
        for m in s["moves"]:
            ax.axvline(m["t"], color=INK, lw=1, ls="--")
        b = s["burden"]
        ax.set_title(f"{label}   —   M_h = (1/T)∫D dt = {b['M_h']:.4f}   (∫D dt = {b['integral_D_s']:.0f} s, T = {b['T_s']:.0f} s)",
                     fontsize=9, loc="left")
        ax.set_ylim(-0.07 - 0.05 * len(objs), 0.6)
        ax.set_ylabel("D_h(X_t, c_t)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[-1].set_xlabel("household time [s]   (grey bars: object released (g_t = 1) and off Θ_h(o, c_t); dashed: robot MOVE)")
    fig.suptitle("Fig. 5 — Preference Burden (W07 eq. 3–5): time-averaged exposure over the EXECUTED arrangement (ACTUAL traces)",
                 fontsize=11, x=0.01, ha="left")
    caption(fig, f"Episodes: {', '.join(t for _, t in pairs)} · app {sha} · |O| = 4 household objects; g_t from private activity "
                 "state, never from robot actions")
    fig.savefig(out / "fig5_burden.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 6 series + belief (actual)
def fig6(out, series: dict, sha, src="G3"):
    HH = list(series["households"])
    fig, axs = plt.subplots(2, len(HH), figsize=(14, 6.4), sharey="row")
    pol = "BeliefRef-observe2"
    for j, h in enumerate(HH):
        rows = series["households"][h][pol]
        n = len(rows)
        ax = axs[0, j]
        objs = ("book", "spice", "mug")
        for k, o in enumerate(objs):
            l3 = [r["belief_after"]["where"].get(o, {}).get("L3", 0) for r in rows]
            l4 = [r["belief_after"]["where"].get(o, {}).get("L4", 0) for r in rows]
            x = [i + (k - 1) * 0.25 for i in range(n)]
            ax.bar(x, l3, width=0.22, color="#1baf7a", edgecolor=SURF)
            ax.bar(x, l4, width=0.22, bottom=l3, color="#2a78d6", edgecolor=SURF)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(f"{h}  (timing {series['households'][h]['timing']}, placement {series['households'][h]['placement']})",
                     fontsize=9.5)
        ax.set_xticks(range(n))
        ax.set_xticklabels([f"e{i}\n{r['program'][:4]}" for i, r in enumerate(rows)], fontsize=7.5)
        if j == 0:
            ax.set_ylabel("WHERE evidence (count)\nbars: book | spice | mug")
        for i, r in enumerate(rows):
            for m in r["moves"]:
                if m[3] and "WHERE" in m[3] and "from" in m[3]:
                    ax.text(i, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] else 1, "★", ha="center", color="#eb6834")
        ax = axs[1, j]
        for key, col in (("returns", "#2a78d6"), ("put_back", "#eb6834"), ("no_return_by_end", "#9a9890")):
            v = [sum(len(o["returns"]) if key == "returns" else o[key] for o in r["belief_after"]["when"].values()) for r in rows]
            ax.plot(range(n), v, marker="o", ms=6, lw=2, color=col, label=key)
        cens = [len(r["belief_after"]["censored"]) for r in rows]
        ax.plot(range(n), cens, marker="s", ms=6, lw=2, color="#6250d6", ls="--", label="censored by robot MOVE")
        ax.set_xticks(range(n))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if j == 0:
            ax.set_ylabel("WHEN evidence (cumulative)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[1, 0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.supxlabel("episode index (same household, persistent robot memory; S0 reset each episode)", fontsize=9.5, y=0.04)
    import matplotlib.patches as mp
    axs[0, -1].legend([mp.Patch(color="#1baf7a"), mp.Patch(color="#2a78d6")], ["L3", "L4"], fontsize=8, frameon=False,
                      title="observed non-robot\nresting place", title_fontsize=7.5, loc="upper left")
    fig.suptitle("Fig. 6 — Repeated household experience: legitimate public evidence accumulates in persistent per-household "
                 f"memory (ACTUAL, symbolic tier T1, {series.get('coverage', 'declared')} coverage; policy BeliefRef-observe2: "
                 "WAIT in e0–e1, then act)", fontsize=10.5, x=0.01,
                 ha="left")
    caption(fig, f"Source: experiments/P2/{src}/series.json (seeds {series['seeds']}) · app {sha} · ★ = later MOVE whose WHERE came "
                 "from stored evidence · identical first observation in all 4 households: "
                 f"{series['checks']['identical_first_observation_across_households']} · reference counts, not a learning method")
    fig.savefig(out / "fig6_series_belief.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ meter summary (actual)
def fig_meter(out, rows, sha):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    for p in ("Immediate", "WaitK", "OracleRelease"):
        R = [r for r in rows if r["policy"] == p]
        ax.scatter([r["dE_H_s"] for r in R], [r["dM_h"] for r in R], s=34, color=POL[p], edgecolor=SURF, lw=1.5,
                   label=f"{p}{' (privileged)' if p == 'OracleRelease' else ''}", alpha=0.9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("ΔE_H = C_H(Never) − C_H(π)  [s]   (> 0: human seconds saved)")
    ax.set_ylabel("ΔM_h = M_h(Never) − M_h(π)   (> 0: less burden)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Paired per-episode outcomes (80 matched scenarios per policy)", fontsize=9.5, loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax = axs[1]
    pols = ("Never", "Immediate", "WaitK", "OracleRelease")
    bottom = [0.0] * 4
    import statistics as st
    for c in ("find", "retrieve", "clear", "recover", "tidy"):
        v = [st.mean((r["by_cat"].get(c, 0.0) if c != "tidy" else r["tidy_s"]) for r in rows if r["policy"] == p) for p in pols]
        ax.bar(range(4), v, bottom=bottom, color=CAT[c], edgecolor=SURF, lw=1.5, width=0.6,
               label=c + (" (not eq.1)" if c == "tidy" else ""))
        bottom = [b + x for b, x in zip(bottom, v)]
    ax.set_xticks(range(4))
    ax.set_xticklabels(pols, fontsize=8.5)
    ax.set_ylabel("mean simulated human seconds per episode")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Mean effort by category (C_H = find+retrieve+clear+recover)", fontsize=9.5, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle("Fig. M — Effort and Burden reported as a pair, no scalar (ACTUAL, symbolic tier T1, 4 households × seeds "
                 "100–119)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    caption(fig, f"Source: experiments/P2/G4/meter_rows.jsonl · app {sha} · Never = passive-robot reference with identical "
                 "intentions and horizon T = 4800 s · engineering validation of the meter, not a policy comparison claim")
    fig.savefig(out / "figM_meter_pairs.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ R resident reaction sensitivity (Ruby 2026-12-03)
def fig_reaction(out, meters: dict, sha, src):
    """meters = {"search": summary, "trust": summary} from run_meter meter_summary.json (same seeds, same policies)."""
    pols = ("Immediate", "WaitK", "OracleRelease", "OracleRelease-capable")
    labels = ("Immediate", "WaitK", "Oracle\n(privileged)", "Oracle, capability-aware\n(privileged)")
    rxs = (("search", "#2a78d6", "search: resident looks for a missing object (default)"),
           ("trust", "#eb6834", "trust: resident assumes it was put away (declared variant)"))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9))
    panels = ((axs[0], "mean_dE_H_s", "ΔE_H = C_H(Never) − C_H(π)  [s]\n(> 0: human seconds saved)", "{:+.1f}", 0.5,
               "Effort, W07 eq. 1 (tidy not counted)"),
              (axs[1], "mean_dM_h", "ΔM_h = M_h(Never) − M_h(π)\n(> 0: less preference burden)", "{:+.3f}", 0.002,
               "Preference burden, W07 eq. 3–5"))
    for ax, key, ylab, fmt, off, title in panels:
        for k, (rx, col, lab) in enumerate(rxs):
            v = [meters[rx][p][key] for p in pols]
            x = [i + (k - 0.5) * 0.36 for i in range(len(pols))]
            ax.bar(x, v, width=0.34, color=col, edgecolor=SURF, lw=1.5, label=lab)
            for xi, vi in zip(x, v):
                ax.text(xi, vi + (off if vi >= 0 else -off), fmt.format(vi), ha="center",
                        va="bottom" if vi >= 0 else "top", fontsize=8, color=INK2)
        ax.axhline(0, color=INK, lw=1.0)
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06)
    bound = meters["search"]["Never"]["mean_C_H_s"]
    axs[0].axhline(bound, color=INK2, lw=1, ls="--")
    axs[0].text(-0.45, bound + 0.5, f"upper bound for any policy: C_H(Never) = {bound:.1f} s", fontsize=8, color=INK2,
                ha="left", va="bottom")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Fig. R — How the resident reacts to a missing object decides whether robot errors cost effort or burden "
                 "(ACTUAL, symbolic tier T1, calibrated coverage)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    caption(fig, f"Source: experiments/P2/{src}/{{search,trust}}/meter_summary.json · app {sha} · 80 matched scenarios per "
                 "policy (4 households × seeds 100–119), Never with identical intentions, T = 4800 s · reactions are declared "
                 "resident variants (no human data) · seconds simulated")
    fig.savefig(out / "figR_reaction_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 7, 8 tables (verified evidence)
def table_fig(out, name, title, cols, rows, widths, foot):
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(rows) + 1.3))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, colWidths=widths, loc="upper left", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(8.0)
    t.scale(1, 1.45)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID)
        if i == 0:
            c.set_facecolor("#eceae4")
            c.set_text_props(weight="bold")
        else:
            txt = c.get_text().get_text()
            if txt.startswith(("VERIFIED", "supported", "implemented")):
                c.set_facecolor("#e3f4ea")
            elif txt.startswith(("UNSUPPORTED", "unsupported", "missing")):
                c.set_facecolor("#fbe4e2")
            elif txt.startswith(("PARTIAL", "partial", "detected", "interface", "flagged")):
                c.set_facecolor("#fdf1d6")
    ax.set_title(title, loc="left", fontsize=11)
    fig.text(0.01, 0.01, foot, fontsize=7.5, color=INK2)
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig7(out, sha):
    rows = [["floor/workspace → shelf L4", "VERIFIED strict 4/4 + in-loop MOVEs", "—"],
            ["floor/workspace → shelf L3", "partial: placed 4/4, strict 0/4 (retreat)", "—"],
            ["floor → shelf L2 / L1, floor → floor", "unsupported / unreliable (G0)", "—"],
            ["shelf-sourced robot pick", "UNSUPPORTED (G0.5: Pick needs OnGround)", "—"],
            ["floor → counter (upstream goal)", "—", "VERIFIED strict 3/3 (G1-A T1)"],
            ["floor → counter LEFT / RIGHT", "—", "VERIFIED strict 6/6 + 6/6 slice"],
            ["counter → counter (L↔R)", "—", "UNSUPPORTED: strict 0/18 after R1 + R2"],
            ["counter → floor", "—", "UNSUPPORTED (no floor-place operator)"],
            ["cabinet / drawer interiors", "—", "unsupported (no open/close skills)"],
            ["resident proxy in scene", "implemented (visual-only, non-colliding)", "implemented (visual-only, non-colliding)"],
            ["robot observation tier", "implemented: visibility_filtered", "partial: PRIVILEGED only"],
            ["shared hh2 engine", "implemented (same code)", "implemented (same code; roles binding)"]]
    table_fig(out, "fig7_env_capabilities.png", "Fig. 7 — Environment adapters and migration capability (VERIFIED evidence only)",
              ["Capability / transition", "Shelf3D+ (diagnostic)", "PrplLab3D (deployment-oriented)"], rows, [0.30, 0.34, 0.36],
              f"Sources: experiments/G0/REPORT.md, P2/G1A/REPORT.md, P2 embodied feasibility + slice runs · app {sha} · strict = only "
              "target grasped, others < 5 mm, hand empty, 0 reverted steps, final region checked on executed truth")


def fig8(out, sha):
    rows = [["object moved during a pause → resident search + retrieve", "implemented", "measured in C_H (find/retrieve); embodied + T1"],
            ["parked object obstructs required region → manual clearing", "implemented", "footprint overlap test; C_H (clear)"],
            ["robot places at a non-acceptable location → recovery", "implemented", "same-zone correction + put-back search (recover)"],
            ["still-needed object moved (bowl) → harm", "implemented", "per-object commitments; attribution test"],
            ["robot MOVE of an object held by the resident", "implemented (refused)", "capability check; reported"],
            ["robot planning / execution failure", "detected", "completion + strict scoring; robot refusal memory"],
            ["L3 post-release retreat reverts", "detected-only", "flagged destination; not repaired"],
            ["countertop-sourced robot pick (PrplLab3D)", "unsupported", "G1-A: 2 repairs failed; new skill needed"],
            ["sensor-grounded object channel in the new loop", "missing", "w11-sg-loop remains the reference (GIF 06)"],
            ["identical objects / identity across views in the new loop", "missing", "A4 tracker dashed; vf uses sim identity"],
            ["human collision / safety", "unsupported", "proxy non-colliding; no safety claim"],
            ["real-human timing calibration", "missing", "TimeModel declared; sensitivity only"],
            ["WHEN evidence censored by the robot's own MOVEs", "detected", "observe-first schedule in the reference; method open"],
            ["INFORM / ASK interactions", "interface only", "not in the action space (D6)"],
            ["learning method for WHEN/WHERE", "missing", "learner slot + reference counts only"]]
    table_fig(out, "fig8_failure_modes.png", "Fig. 8 — Failure-mode coverage and remaining engineering gaps",
              ["Failure mode / capability", "Status", "Mechanism / evidence"], rows, [0.42, 0.16, 0.42],
              f"Status vocabulary per Mentor Lens 4 (implemented / detected-only / unsupported) · app {sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="subset, e.g. fig6 figR (default: all)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    want = (lambda n: a.only is None or n in a.only)
    if want("figR"):
        fig_reaction(a.out, {rx: json.loads((a.p2 / "G4_oracle_capable" / rx / "meter_summary.json").read_text())["summary"]
                             for rx in ("search", "trust")}, a.sha, "G4_oracle_capable")
    if want("fig6"):              # calibrated coverage = default T1 tier (Ruby 2026-12-03); v1 declared in P2/G3
        fig6(a.out, json.loads((a.p2 / "G3_v2" / "series.json").read_text()), a.sha, "G3_v2")
    if a.only is not None:
        return
    fig1(a.out, a.sha)
    fig2(a.out, a.sha)
    fig3(a.out, a.sha)
    ep = a.p2 / "G6" / "gifs" / "episodes"
    fig4(a.out, ep, a.sha, [("future A · robot WAITs", "H_AA_cooking-future_A_Never_s100"),
                            ("future A · same MOVE (spice→L4)", "H_AA_cooking-future_A_ProbeMove_s100"),
                            ("future B · robot WAITs", "H_AA_cooking-future_B_Never_s100"),
                            ("future B · same MOVE (spice→L4)", "H_AA_cooking-future_B_ProbeMove_s100")])
    fig5(a.out, ep, a.sha, [("future B · robot WAITs", "H_AA_cooking-future_B_Never_s100"),
                            ("future B · same MOVE (spice→L4)", "H_AA_cooking-future_B_ProbeMove_s100"),
                            ("Reading mug · robot WAITs", "H_AA_reading-mug_Never_s100")])
    fig_meter(a.out, [json.loads(x) for x in (a.p2 / "G4" / "meter_rows.jsonl").read_text().splitlines() if x.strip()], a.sha)
    fig7(a.out, a.sha)
    fig8(a.out, a.sha)


if __name__ == "__main__":
    main()
