"""V5: stale belief caught by a pre-execution glance (A6), from a real run's history + a6_log + trace.
  python experiments/w11/a6/a6_viz.py --a6 <A6> --sha <sha>
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
OBS = {"detected": "#1baf7a", "not_detected_covered": "#c3c2b7", "unobserved": "#eda100"}
BEL = {"fresh": "#2a78d6", "stale": "#7fb2ea", "unknown": "#e87ba4"}
ap = argparse.ArgumentParser()
ap.add_argument("--a6", type=Path, required=True)
ap.add_argument("--sha", required=True)
a = ap.parse_args()
res = json.loads((a.a6 / "a6_results.json").read_text())
f = plt.figure(figsize=(15, 7.2), facecolor=SURF)
gs = f.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.5)
for row, pol in enumerate(("BeliefDwell2", "BeliefDwell2-noglance")):
    d = a.a6 / "runs" / f"H0_S-Pause-visible_p1_c2__{pol}__unaware__vf_sched"
    if row == 1:
        break
    hist = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines()]
    tr = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
    s = json.loads((d / "summary.json").read_text())
    ax = f.add_subplot(gs[0])
    ax.set_facecolor(SURF)
    T = len(hist)
    lanes = ["true cube1 place (eval only)", "robot obs: DESK_FLOOR", "robot obs: pose this tick", "belief cube1",
             "robot decision"]
    for t in range(T):
        y = 4
        tp = (tr[t].get("placements_pre_robot") or {}).get("cube1")
        ax.text(t + 0.45, y + 0.4, ("held" if tr[t].get("holding") == "cube1" else str(tp))[:4], ha="center", va="center",
                fontsize=6.5)
        v = hist[t]["objects"]["cube1"]["placements"].get("DESK_FLOOR")
        ax.add_patch(plt.Rectangle((t, 3), 0.92, 0.8, color=OBS.get(v, "#eee"), lw=0))
        ax.text(t + 0.45, 2.4, "S2-" + str(hist[t]["poses"][0][1]) + ("+g" if len(hist[t]["poses"]) > 1 else ""),
                ha="center", va="center", fontsize=6.5, color=INK2)
    bel = {}
    for e in s["tracker_log"]:
        if e["obj"] == "cube1":
            bel[e["tick"]] = e
    cur = None
    for t in range(T):
        cur = bel.get(t, cur)
        if cur:
            ax.add_patch(plt.Rectangle((t, 1), 0.92, 0.8, color=BEL.get(cur["status"], "#eee"), lw=0))
            ax.text(t + 0.45, 1.4, (cur["placement"] or "?")[:4], ha="center", va="center", fontsize=6.5, color=INK)
    for r in s["a6_log"]:
        lab = {"cancel": "glance→CANCEL", "execute_verified": "glance→MOVE"}.get(r["decision"], r["decision"])
        ax.text(r["tick"] + 0.45, 0.4, lab, ha="center", va="center", fontsize=7, color="#d03b3b" if "CANCEL" in lab else INK,
                weight="bold")
    ax.set_yticks([4.4, 3.4, 2.4, 1.4, 0.4])
    ax.set_yticklabels(lanes, fontsize=8)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 5)
    ax.set_xlabel("household tick (one robot pose per tick: S2-6 sees DESK/DESK_FLOOR, S2-1 sees SHELF_SIDE/L3/L4; +g = glance)",
                  fontsize=8, color=INK2)
    ax.set_title("H0 S-Pause-visible p1 c2, BeliefDwell2 with glance: at tick 5 the belief 'cube1 on DESK_FLOOR' is 1 tick "
                 "stale; one look from S2-6 shows the resident has taken it back -> MOVE cancelled", fontsize=8.5,
                 loc="left", color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in list(OBS.values()) + list(BEL.values())]
    ax.legend(hs, ["obs: detected", "obs: not detected (seen)", "obs: unobserved (other pose)", "belief fresh",
                   "belief stale", "belief unknown (contradicted)"], fontsize=7, frameon=False, ncol=6, loc="upper left",
              bbox_to_anchor=(0, -0.16))
# counts
ax = f.add_subplot(gs[1])
ax.axis("off")
P = res["per_policy"]
g, ng = P["BeliefDwell2"], P["BeliefDwell2-noglance"]
lines = [f"31 H0 dev cases, one pose per tick. BeliefDwell2: {g['move_decisions']} MOVE decisions, all on stale beliefs; "
         f"{g['glances']} glances; {g.get('decision_cancel', 0)} cancelled (object actually gone: resident had taken it); "
         f"{g.get('decision_execute_verified', 0)} verified and executed ({g['full_move_ok']} full-MOVE).",
         f"Without the glance: {ng.get('harness_blocked_stale_execution', 0)} MOVEs would have targeted an empty spot "
         f"(blocked by a labelled harness guard; physically a failed grasp next to the resident).",
         f"BeliefDwell3: its dwell completes on S2-6 ticks -> {P['BeliefDwell3'].get('belief_fresh', 0)}/"
         f"{P['BeliefDwell3']['move_decisions']} decisions on fresh beliefs, no glance needed.",
         "Limit: the tracker ignores the robot's own MOVE report (transient 'unknown' after its own MOVE). "
         "The glance verifies WHERE the object is, not WHETHER the resident is done with it: verified MOVEs still caused "
         f"{res['effort_totals']['BeliefDwell2']['access_failures']} access failures (PARKED objects)."]
for i, t in enumerate(lines):
    ax.text(0, 0.9 - 0.22 * i, t, fontsize=8.5, color=INK, va="top")
f.suptitle("V5  A6: a stale belief caught by one local look before acting", fontsize=11.5, x=0.01, ha="left", color=INK)
f.text(0.01, 0.01, f"Tier: vf objects (privileged gating + privileged identity), one pose per tick; tracker reads public history "
       f"only; MOVE planning privileged. Dev grid, env seed 0. App {a.sha}.", fontsize=7, color=INK2)
(a.a6 / "viz").mkdir(exist_ok=True)
f.savefig(a.a6 / "viz" / "V5_A6_stale_belief_glance.png", dpi=130, bbox_inches="tight")
print("ok")
