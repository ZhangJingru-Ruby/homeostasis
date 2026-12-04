"""W11 Phase IV WP2: sensor-derived PrplLab3D CounterPick loop vs the matched privileged reference.

Same engine, binding (prpl_lab3d_p3_counter), households, intentions and policy (ProbeMove spice, k=2, public trigger) as
Phase III stage F; only the robot's information differs:
  privileged  PrplCounterWorld + PrplPrivilegedObserver (truth observation, truth planning vector) -- P3 reference
  sensor      PrplSensorCounterWorld + PrplSensorObserver (external corner RGB-D + robot base/wrist at P_back; local
              look before MOVE; planning vector built from NaN; occupancy mode exclude | conservative)
Every attempted run is reported (attempted vs executed MOVEs, strict contract on truth). Dev seeds 100-101 (reused P3
seeds, not fresh). Render traces saved for the HD pipeline (p3/hdvideo).
  python experiments/w11/p4/run_prpl_sensor_loop.py --out <dir> [--cases H_AA:future_B:100,...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p3" / "hdvideo"), str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "p3"), str(HERE)]

from run_trace import run  # noqa: E402

BIND, HOUSE = "prpl_lab3d_p3_counter", "households_prpl_p3_counter"


APPEAR = {"spice": (1.0, 0.55, 0.15), "bowl": (0.25, 0.55, 1.0)}   # declared distinct appearance (= WP1 variant)
KEEP = {}


def sensor_factories(occupancy="exclude", mode="combined", appearance="lookalike"):
    from hh2.prpl_sensor import PrplSensorCounterWorld, PrplSensorObserver

    def wf(b, p, seed):
        import pybullet as pb
        w = PrplSensorCounterWorld(b, p.objects, seed)
        w.occupancy = occupancy
        w._s0 = dict(p.reset)
        if appearance == "distinct":      # household objects that look different (declared; applied before calibration)
            for o, c in APPEAR.items():
                pb.changeVisualShape(w.inner._cubes[w.cube_of[o]], -1, rgbaColor=[*c, 1.0], physicsClientId=w.cid)
        return w

    def of(w, b):
        o = PrplSensorObserver(w, w._s0, mode=mode)
        w.sensor = o
        KEEP["obs"] = o
        return o
    return wf, of


def one(h, var, s, tier, policy, out, occupancy="exclude", appearance="lookalike"):
    kw = {}
    KEEP.clear()
    if tier == "sensor":
        wf, of = sensor_factories(occupancy, appearance=appearance)
        kw = dict(world_factory=wf, observer_factory=of)
    t0 = time.time()
    _, row = run(h, "cooking", var, policy, s, out / tier, env="prpl_counter", binding=BIND, households=HOUSE,
                 footer=f"P4 WP2 {tier} tier · {h} cooking-{var} {policy} s{s}", **kw)
    summ = json.loads((out / tier / row["tag"] / "summary_trace.json").read_text())
    if "obs" in KEEP:                                # EVALUATOR comparison: robot observation vs truth per epoch
        ev = KEEP["obs"].eval
        (out / tier / row["tag"] / "sensor_eval.json").write_text(json.dumps(ev, default=str))
        wrong = [(e["t"], o, e["obs_objects"][o], e["truth_placement"][o]) for e in ev for o in e["obs_objects"]
                 if e["obs_objects"][o] is not None and e["obs_objects"][o] != e["truth_placement"][o]]
        row["sensor_eval"] = {"epochs": len(ev), "wrong_reports": len(wrong), "wrong_examples": wrong[:6],
                              "reports": sum(1 for e in ev for o in e["obs_objects"] if e["obs_objects"][o] is not None),
                              "ambiguous_obj_epochs": sum(1 for e in ev for o in e["state"] if e["state"][o] == "ambiguous"),
                              "human_detected_when_at_counter": sum(1 for e in ev if e["truth_zone"] == "COUNTER_FRONT"
                                                                    and e["human"].get("COUNTER_FRONT") == "detected"),
                              "epochs_at_counter": sum(1 for e in ev if e["truth_zone"] == "COUNTER_FRONT"),
                              "human_false_pos": sum(1 for e in ev if e["truth_zone"] != "COUNTER_FRONT"
                                                     and e["human"].get("COUNTER_FRONT") == "detected"),
                              "motion": KEEP["obs"].motion[-3:], "n_park_motions": len(KEEP["obs"].motion)}
    moves = summ.get("moves", [])
    row.update(tier=tier, policy=policy, household=h, future=var, seed=s, occupancy=occupancy, appearance=appearance,
               by_cat=summ["effort"]["by_category_s"], observer_tier=summ["observer_tier"],
               attempted=len(moves), executed=sum(1 for m in moves if m.get("placed")),
               strict=sum(1 for m in summ.get("move_eval", []) if m.get("full_move_strict")),
               move_detail=[{k: m.get(k) for k in ("t", "target", "dest", "source", "completion", "outcome_class",
                                                   "placed", "planning_input", "_eval_planning_pose_error",
                                                   "robot_time_s", "planning_time_s")} for m in moves],
               move_eval=summ.get("move_eval"), ledgers=[m.get("planning_ledger") for m in moves],
               wall_total_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", default="H_AA:future_B:100,H_AA:future_A:100,H_AA:future_B:101,H_AA:future_A:101,"
                                       "H_AB:future_B:100")
    ap.add_argument("--tiers", default="privileged,sensor")
    ap.add_argument("--policies", default="Never,ProbeMove")
    ap.add_argument("--occupancy", default="exclude")
    ap.add_argument("--appearance", default="lookalike")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in a.cases.split(","):
        h, var, s = case.split(":")
        for tier in a.tiers.split(","):
            for pol in a.policies.split(","):
                if tier == "sensor" and pol == "Never" and case != a.cases.split(",")[0]:
                    continue          # Never's resident outcome does not depend on the robot's information tier
                try:
                    row = one(h, var, int(s), tier, pol, a.out, a.occupancy, a.appearance)
                except Exception as e:  # noqa: BLE001
                    import traceback
                    row = {"case": case, "tier": tier, "policy": pol, "error": f"{type(e).__name__}: {e}"[:300],
                           "trace": traceback.format_exc()[-1500:]}
                rows.append(row)
                print(json.dumps({k: row.get(k) for k in ("tag", "tier", "C_H_s", "M_h", "attempted", "executed",
                                                          "strict", "error", "wall_total_s", "sensor_eval")}, default=str)[:900],
                      flush=True)
                (a.out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
