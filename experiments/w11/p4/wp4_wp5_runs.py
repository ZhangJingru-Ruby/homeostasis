"""W11 Phase IV WP4 (sparse feedback fb-v1) + WP5 (deployment dep-v1) runs, SYMBOLIC tier T1, kitchen binding.

WP4: households K_AA..K_BB x dev seeds 140-159 x feedback {none, occasional, budget1} x robot {Immediate, WaitK} x
     awareness {unaware, witnessed}; search context_v1. Feedback never changes the resident's actions (separate RNG
     stream; no policy reads it) -> C_H / M_h must be identical across feedback modes (checked). Reports opportunities,
     messages sent / delivered, delivery delay, evidence-record counts, and one generation->delivery->ingestion trace.
WP5: complete 7+7-day deployments: households K_AA..K_BB x robot {Never, WaitK, BeliefRef} x search {memory_first,
     context_v1} x deployment seeds 160-163; feedback occasional with a persistent FeedbackEvidence. Reports per-day rows,
     phase totals, blocked observation-phase MOVEs, continuity checks and cross-session consequence instances.
  python experiments/w11/p4/wp4_wp5_runs.py --out <dir> [--part wp4|wp5|both]
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE)]
from hh2 import check_seed  # noqa: E402
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.deployment import Deployment  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.feedback import FeedbackEvidence, FeedbackModel  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, rng_streams  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402
from wp6_metrics import B, CFG, HH  # noqa: E402


def pol(name, k=5):
    return POLICIES[name](B.robot["destinations"], B.robot["default_where"], k=k, workspace=B.roles["workspace"],
                          workspace_zone=B.roles["workspace_zone"])


def wp4(out: Path) -> dict:
    rows, trace = [], None
    for hid, seed, robot, aware in itertools.product(HH, range(140, 160), ("Immediate", "WaitK"), ("unaware", "witnessed")):
        p = HouseholdProfile.from_config(CFG, hid)
        it = draw_intentions(p, rng_streams(hid, check_seed(seed))["intentions"], program="cooking")
        base = None
        for mode in ("none", "occasional", "budget1"):
            fb, ev = FeedbackModel(mode), FeedbackEvidence(hid)
            r = run_episode(p, B, SymbolicWorld(B, p.objects), pol(robot, 3), None, seed=seed, intentions=it,
                            awareness=aware, feedback=fb, fb_evidence=ev, resident_kw={"search_model": "context_v1"})
            hist = r["_objects"]["history"]
            fe = [e for e in hist.events if e["type"] == "resident_feedback"]
            row = {"hid": hid, "seed": seed, "robot": robot, "awareness": aware, "mode": mode,
                   "C_H_s": r["effort"]["C_H_s"], "M_h": r["burden"]["M_h"], "moves": len(r["moves"]),
                   "opportunities": len(fb.opportunities), "opp_by_kind": dict(Counter(o["kind"] for o in fb.opportunities)),
                   "sent": fb.n_sent, "delivered": len(fe), "sent_by_kind": dict(Counter(m["says"] for m in fe)),
                   "delay_s": [round(e["t"] - e["t_said"], 3) for e in fe], "evidence_n": len(ev.records),
                   "history_problems": hist.validate()}
            if base is None:
                base = row
            row["same_outcome_as_none"] = (row["C_H_s"], row["M_h"]) == (base["C_H_s"], base["M_h"])
            rows.append(row)
            if trace is None and fe:
                trace = {"hid": hid, "seed": seed, "robot": robot, "awareness": aware, "mode": mode,
                         "opportunity_log": fb.opportunities, "delivered": fb.delivered,
                         "public_events_around": [e for e in hist.events if abs(e["t"] - fe[0]["t"]) <= 120],
                         "evidence_records": ev.records, "evidence_summary": ev.summary()}
    agg = defaultdict(lambda: Counter())
    for r in rows:
        a = agg[(r["mode"], r["robot"], r["awareness"])]
        a["episodes"] += 1
        a["opportunities"] += r["opportunities"]
        a["sent"] += r["sent"]
        a["delivered"] += r["delivered"]
        a["episodes_with_feedback"] += int(r["delivered"] > 0)
        a["outcome_changed"] += int(not r["same_outcome_as_none"])
        a["history_problems"] += len(r["history_problems"])
        for k, v in r["sent_by_kind"].items():
            a[f"sent:{k}"] += v
        for k, v in r["opp_by_kind"].items():
            a[f"opp:{k}"] += v
    res = {"rows": rows, "aggregate": {"|".join(k): dict(v) for k, v in sorted(agg.items())}, "example_trace": trace}
    (out / "wp4_feedback.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def wp5(out: Path) -> dict:
    rows = []
    for hid, robot, search, seed in itertools.product(HH, ("Never", "WaitK", "BeliefRef"), ("memory_first", "context_v1"),
                                                      range(160, 164)):
        p = HouseholdProfile.from_config(CFG, hid)
        w = SymbolicWorld(B, p.objects)
        ev = FeedbackEvidence(hid)
        d = Deployment(p, B, w, lambda: pol(robot), lambda: SymbolicObserver(B), observation_days=7, execution_days=7,
                       belief=HouseholdBelief(hid, B.roles["workspace"], B.roles["workspace_zone"]),
                       fb_model=FeedbackModel("occasional"), fb_evidence=ev, resident_kw={"search_model": search})
        t0 = time.time()
        days = d.run(check_seed(seed))
        cont = all(b["arrangement_start"] == a["arrangement_end"] for a, b in zip(days, days[1:]))
        held = any("HELD" in x["arrangement_end"].values() for x in days)
        carry = []
        for a, b in zip(days, days[1:]):
            left = {o: pl for o, pl in a["arrangement_end"].items() if not p.acceptable(o, pl)}
            if left:
                carry.append({"day": b["day"], "left_from_previous_day": left, "C_H_s": b["C_H_s"],
                              "by_category_s": b["by_category_s"]})
        rows.append({"hid": hid, "robot": robot, "search": search, "seed": seed, "protocol": d.protocol,
                     "days": [{k: v for k, v in x.items() if k != "episode"} for x in days],
                     "obs_moves_executed": sum(x["moves_attempted"] for x in days if x["phase"] == "observation"),
                     "obs_moves_blocked": sum(x["blocked_moves"] for x in days if x["phase"] == "observation"),
                     "exe_moves_placed": sum(x["moves_placed"] for x in days if x["phase"] == "execution"),
                     "C_H_obs_s": round(sum(x["C_H_s"] for x in days if x["phase"] == "observation"), 3),
                     "C_H_exe_s": round(sum(x["C_H_s"] for x in days if x["phase"] == "execution"), 3),
                     "M_h_exe_mean": round(st.mean(x["M_h"] for x in days if x["phase"] == "execution"), 6),
                     "activities": sum(len(x["activities"]) for x in days),
                     "completed": sum(1 for x in days for c in x["completion"].values() if c["status"] == "completed"),
                     "observations": sum(x["observations"] for x in days),
                     "feedback_delivered": sum(x["feedback_delivered"] for x in days), "feedback_evidence": ev.summary(),
                     "continuity_ok": cont, "held_across_sessions": held, "tail_actions": sum(x["tail_after_T"]["n_actions"]
                                                                                          for x in days),
                     "cross_session_carry": carry[:4], "n_days_with_carry": len(carry),
                     "belief_final": days[-1]["belief_after"], "wall_s": round(time.time() - t0, 2)})
    res = {"rows": rows}
    (out / "wp5_deployment.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", default="both")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.part in ("wp4", "both"):
        r = wp4(a.out)
        for k, v in r["aggregate"].items():
            print("WP4", k, v)
    if a.part in ("wp5", "both"):
        r = wp5(a.out)
        for x in r["rows"]:
            print("WP5", x["hid"], x["robot"], x["search"], x["seed"], "obs_exec", x["obs_moves_executed"], "blocked",
                  x["obs_moves_blocked"], "exe_placed", x["exe_moves_placed"], "C_H obs/exe", x["C_H_obs_s"], x["C_H_exe_s"],
                  "M_exe", x["M_h_exe_mean"], "fb", x["feedback_delivered"], "cont", x["continuity_ok"], "held",
                  x["held_across_sessions"], "carry_days", x["n_days_with_carry"], f"{x['completed']}/{x['activities']}")
