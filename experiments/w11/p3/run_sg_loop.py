"""W11 Phase III WP3: hh2 closed loop with SENSOR-DERIVED observation + RECONSTRUCTED planning (ShelfSensorWorld +
SensorObserver) vs the matched vf / privileged-planning loop (ShelfWorld + EmbodiedObserver), same household, program,
variant, policy, seed and intentions. Saves render traces for both (hdvideo/record.py). Reports per-epoch observation
agreement against the evaluator-only vf shadow computed from the same renders, decisions, MOVE outcome classes and the
W07 outcomes. Dev seeds 100-109 (reused P2 dev seeds).
  python experiments/w11/p3/run_sg_loop.py --out <dir> [--cases H_AA:cooking:future_B:WaitK:100 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "hdvideo"), str(HERE.parents[0] / "p2")]
from run_trace import run  # noqa: E402

DEFAULT = ["H_AA:cooking:future_B:WaitK:100", "H_AA:cooking:future_B:ProbeMove:100", "H_AA:cooking:future_A:WaitK:100",
           "H_AA:cooking:future_B:WaitK:101", "H_BB:cooking:future_B:WaitK:100"]


def sg_factories():
    from hh2.sensor import SensorObserver, ShelfSensorWorld
    holder = {}

    def wf(b, p, seed):
        w = ShelfSensorWorld(b, p.objects, seed)
        holder["s0"] = {o: v for o, v in p.reset.items() if o in w.objects}
        return w

    def of(w, b):
        s = SensorObserver(w, holder["s0"])
        w.sensor = s
        holder["obs"] = s
        return s
    return wf, of, holder


def agreement(diag):
    n, ho, ob, amb = 0, 0, 0, 0
    per = []
    for d in diag:
        sh = d.get("_eval_vf_shadow")
        if not sh:
            continue
        n += 1
        hh = d["human"] == sh["human"]
        oo = {o: (d["objects"].get(o), sh["objects"].get(o)) for o in sh["objects"]}
        okk = all(a == b for a, b in oo.values())
        ho += hh
        ob += okk
        amb += bool(d["ambiguous"])
        if not (hh and okk):
            per.append({"t": d["t"], "human": [d["human"], sh["human"]] if not hh else None,
                        "objects_diff": {o: v for o, v in oo.items() if v[0] != v[1]}})
    return {"epochs": n, "human_agree": ho, "objects_agree": ob, "epochs_with_ambiguity": amb, "disagreements": per[:30]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", default=DEFAULT)
    a = ap.parse_args()
    rows = []
    for c in a.cases:
        h, prog, var, pol, seed = c.split(":")
        _, rv = run(h, prog, var, pol, int(seed), a.out / "vf", env="shelf3d")
        wf, of, holder = sg_factories()
        _, rs = run(h, prog, var, pol, int(seed), a.out / "sg", env="shelf3d_sg", world_factory=wf,
                    observer_factory=of, prov=["observation: SENSOR-DERIVED (A5 human, A4 objects; S0 identity seed)",
                                               "planning: RECONSTRUCTED (perceived poses + declared priors)"],
                    footer=f"{h} {prog}-{var} {pol} s{seed} · hh2 T3-sg: sensor-derived observation, reconstructed "
                           "planning · resident proxy visual-only")
        summ = json.loads((a.out / "sg" / rs["tag"] / "summary_trace.json").read_text())
        ag = agreement(holder["obs"].diag)
        row = {"case": c, "vf": {k: rv[k] for k in ("C_H_s", "M_h", "moves", "completion", "intentions_sha")},
               "sg": {k: rs[k] for k in ("C_H_s", "M_h", "moves", "completion", "intentions_sha")},
               "sg_move_classes": [(m.get("target"), m.get("completion"), m.get("outcome_class"),
                                    (m.get("planning_ledger") or {}).get("excluded"),
                                    (m.get("planning_ledger") or {}).get("refusal"), m.get("outcome"), m.get("t"),
                                    (m.get("_eval_planning_pose_error") or {}).get(m.get("cube"))) for m in summ["moves"]],
               "observation_agreement_vs_vf_shadow": ag}
        assert row["vf"]["intentions_sha"] == row["sg"]["intentions_sha"]
        (a.out / "sg" / rs["tag"] / "sensor_diag.json").write_text(json.dumps(holder["obs"].diag, default=str))
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("case", "vf", "sg", "sg_move_classes")}, default=str)[:900], flush=True)
        print("  agreement", {k: v for k, v in ag.items() if k != "disagreements"}, flush=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
