"""V-A5f: does the sensor-derived human channel change decisions? (A5 Stage 3, from stage3_rows.json + run traces)
  python experiments/w11/a5/stage3_viz.py --a5 <A5> --sha <app sha>
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
VAL = {"detected": ("#1baf7a", "detected"), "not_detected_covered": ("#c3c2b7", "not detected (zone seen)"),
       "unobserved": ("#eda100", "unobserved (cannot see)")}
CLS = {"helpful": "#0ca30c", "harmful": "#d03b3b", "trade-off": "#fab219", "neutral": "#c3c2b7"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a5", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    I = a.a5 / "integration"
    rows = {r["run_id"]: r for r in json.loads((I / "stage3_rows.json").read_text())}
    f = plt.figure(figsize=(17, 9.2), facecolor=SURF)
    gs = f.add_gridspec(2, 2, width_ratios=[1.2, 1], hspace=0.35, wspace=0.42)
    # left: DESK human channel per tick, one case, 3 rows: truth zone (eval only), vf+occluder, sg+occluder
    case = "H0_S-Pause-visible_p2_c4__History-v0__unaware"
    ax = f.add_subplot(gs[0, 0])
    ax.set_facecolor(SURF)
    lanes = [("sg_human (nominal)", "sg_human"), ("vf + occluder", "visibility_filtered+occluder_desk"),
             ("sg_human + occluder", "sg_human+occluder_desk")]
    truth = None
    for i, (lab, mode) in enumerate(lanes):
        d = I / "runs" / f"{case}__{mode}"
        obs = [json.loads(x) for x in (d / "observations.jsonl").read_text().splitlines()]
        obs = [o for o in obs if o["tag"] == "obs"]
        if truth is None:
            tr = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
            truth = [r.get("zone") or r.get("resident_zone") for r in tr]
        y = len(lanes) - i
        for o in obs:
            v = o["human"]["DESK"]
            ax.add_patch(plt.Rectangle((o["tick"], y), 0.92, 0.8, color=VAL[v][0], lw=0))
        mv = json.loads((d / "summary.json").read_text())["moves"]
        for m in mv:
            ax.text(m["tick"] + 0.46, y + 0.4, "M", ha="center", va="center", fontsize=8, color=INK, weight="bold")
    for t, z in enumerate(truth):
        ax.text(t + 0.46, 0.4, (z or "?")[0], ha="center", va="center", fontsize=7, color=INK2)
    ax.set_yticks([0.4] + [len(lanes) - i + 0.4 for i in range(len(lanes))])
    ax.set_yticklabels(["true zone (eval only)"] + [l for l, _ in lanes], fontsize=8)
    ax.set_xlim(0, len(truth))
    ax.set_ylim(0, len(lanes) + 1)
    ax.set_xlabel("household tick", fontsize=8, color=INK2)
    ax.set_title("Human channel at DESK, S-Pause-visible p2 c4, History-v0 (M = robot MOVE).\n"
                 "Occluded resident: vf says 'not detected', sg says 'cannot see'", fontsize=8.5, loc="left", color=INK)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in VAL.values()]
    ax.legend(hs, [l for _, l in VAL.values()], fontsize=7, frameon=False, loc="upper left", ncol=3,
              bbox_to_anchor=(0, -0.12))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # right: decision effect table, 9 cases x 5 conditions: History-v0 first MOVE tick + class vs Never
    ax = f.add_subplot(gs[:, 1])
    ax.set_facecolor(SURF)
    conds = [("vf nominal", None), ("sg nominal", "sg_human"), ("vf+decoy", "visibility_filtered+decoy_shelfside"),
             ("sg+decoy", "sg_human+decoy_shelfside"), ("vf+occluder", "visibility_filtered+occluder_desk"),
             ("sg+occluder", "sg_human+occluder_desk")]
    cases = sorted({r["case_id"] for r in rows.values() if not r["case_id"].startswith("H0:compat")})
    for i, c in enumerate(cases):
        y = len(cases) - 1 - i
        for j, (lab, mode) in enumerate(conds):
            if mode is None:
                r = rows.get(f"{c}|History-v0|unaware|sg_human")
                mvs, cl = (r["moves_vf"], r["class_vf_vs_never"]) if r else (None, None)
            else:
                r = rows.get(f"{c}|History-v0|unaware|{mode}")
                mvs, cl = (r["moves_sg"], r["class_vs_never"]) if r else (None, None)
            if cl is None:
                continue
            ax.add_patch(plt.Rectangle((j, y), 0.94, 0.86, color=CLS[cl], lw=0))
            ax.text(j + 0.47, y + 0.43, ",".join(map(str, mvs)) or "–", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks([j + 0.47 for j in range(len(conds))])
    ax.set_xticklabels([l for l, _ in conds], fontsize=7.5, rotation=20)
    ax.set_yticks([len(cases) - 1 - i + 0.43 for i in range(len(cases))])
    ax.set_yticklabels([c.split(":", 1)[1] for c in cases], fontsize=7.5)
    ax.set_xlim(0, len(conds))
    ax.set_ylim(0, len(cases))
    ax.set_title("History-v0 MOVE ticks per condition; colour = class vs matched Never\n(red harmful, amber "
                 "trade-off, grey neutral; Pareto over 7 components, no scalar)", fontsize=8.5, loc="left", color=INK)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    # bottom-left: counts
    ax = f.add_subplot(gs[1, 0])
    ax.axis("off")
    summ = json.loads((I / "stage3_summary.json").read_text())
    txt = [f"Nominal sg_human runs: {summ['n_sg_nominal']} (27 G1-compat + 27 E0 H0 subset). Object channel identical to vf "
           f"{summ['nominal_objects_identical']}/{summ['n_sg_nominal']}; actions identical "
           f"{summ['nominal_action_sequences_identical']}/{summ['n_sg_nominal']}; outcomes identical "
           f"{summ['nominal_outcomes_identical']}/{summ['n_sg_nominal']}; human-value disagreements with vf on the same state: 0.",
           "Decoy (white capsule at SHELF_SIDE, no resident): sg reports a resident there (148 zone-ticks); History-v0 reads "
           "DESK only -> 0/9 decision changes.",
           "Occluder at DESK: sg -> 'unobserved (occluded)' 174 zone-ticks; vf -> 'not detected'. Both tiers MOVE at the put "
           "tick in 9/9 cases (premature on PARKED objects in Pause-*): the policy treats 'cannot see' as 'absent'.",
           f"Leakage: history problems {summ['history_problems']}, robot-side writes {summ['robot_side_writes']}; "
           f"intention sha matched {summ['intention_sha_matches']}/{summ['n_runs']}."]
    for k, t in enumerate(txt):
        ax.text(0, 0.9 - 0.24 * k, "\n".join(textwrap.wrap(t, 105)), fontsize=8, color=INK, va="top")
    f.suptitle("V-A5f  Sensor-derived human channel in the closed loop: where it changes decisions (A5 Stage 3)",
               fontsize=11.5, color=INK, x=0.01, ha="left")
    f.text(0.01, 0.01, f"Tier: human = sensor_grounded (proxy-specific A5 detector on robot RGB-D, K/T from FK), objects = "
           f"visibility_filtered, MOVE planning privileged. Stress bodies are visual-only. Dev cases, env seed 0 (compat: "
           f"seeds 0-2). App {a.sha}. Not general human detection; not sensor-grounded planning.", fontsize=7, color=INK2)
    out = a.a5 / "viz"
    out.mkdir(exist_ok=True)
    f.savefig(out / "V-A5f_closed_loop_decision_effects.png", dpi=130, bbox_inches="tight")
    print(out / "V-A5f_closed_loop_decision_effects.png")


if __name__ == "__main__":
    main()
