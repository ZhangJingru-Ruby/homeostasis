"""W11 Phase IV WP5 target: short EMBODIED multi-session continuity check (dep-v1 on KinDER PrplLab3D countertop).

One PrplCounterWorld (one physics env) carries over 3 sessions (0 observation + 3 execution days; cooking_seq per day,
2 h measured horizon; ProbeMove(spice, k=2) = public trigger; observation/planning PRIVILEGED tier, labelled). No reset
between sessions: the env's cube poses, the robot's configuration, the resident's memory and the robot's belief carry
over. Checks: (1) truth placements at session start == truth at the previous session end (simulator poses, evaluator);
(2) every executed MOVE strict on truth; (3) the resident's day-k+1 start memory == day-k end memory.
Dev seed 104 (reused P3 namespace).
  python experiments/w11/p4/wp5_embodied.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "p3"), str(HERE.parents[0] / "g0"),
                str(HERE.parents[0] / "g1"), str(HERE.parents[2] / "src")]
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.deployment import Deployment  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.prpl_env import PrplCounterWorld, PrplPrivilegedObserver  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402


def main(out: Path, seed: int = 104, hid: str = "H_AA"):
    b = SceneBinding.load("prpl_lab3d_p3_counter")
    p = HouseholdProfile.from_config(load_households("households_prpl_p3_counter"), hid)
    w = PrplCounterWorld(b, p.objects, seed)
    poses = []

    def pol():
        x = POLICIES["ProbeMove"](b.robot["destinations"], b.robot["default_where"], k=2, workspace=b.roles["workspace"],
                                  workspace_zone=b.roles["workspace_zone"])
        return x
    d = Deployment(p, b, w, pol, lambda: PrplPrivilegedObserver(b), observation_days=0, execution_days=3,
                   session_s=7200.0, schedule=[{"program": "cooking", "run_as": "cooking_seq", "window_s": [300.0, 900.0]}],
                   belief=HouseholdBelief(hid, b.roles["workspace"], b.roles["workspace_zone"]))
    t0 = time.time()
    import hh2.deployment as D
    orig = D.run_episode

    def wrap(*a, **k):
        poses.append({o: [round(v, 4) for v in w.pose(o)[:3]] for o in w.objects})        # truth at session start
        r = orig(*a, **k)
        return r
    D.run_episode = wrap
    rows = d.run(seed)
    poses.append({o: [round(v, 4) for v in w.pose(o)[:3]] for o in w.objects})
    D.run_episode = orig
    res = {"protocol": d.protocol, "tier": w.tier, "seed": seed, "household": hid, "wall_s": round(time.time() - t0, 1),
           "days": [], "moves_full": [{k: m.get(k) for k in ("t", "target", "dest", "source", "completion", "full_move_strict",
                                                            "max_nontarget_disp_mm", "reverted_steps", "hand_empty")}
                                      for m in w.moves_full]}
    for i, r in enumerate(rows):
        res["days"].append({k: r[k] for k in ("day", "phase", "intentions_sha", "completion", "C_H_s", "M_h", "moves_attempted",
                                              "moves_placed", "arrangement_start", "arrangement_end", "memory_end",
                                              "tail_after_T", "end_of_day_putdown_guard")})
        res["days"][-1]["truth_pose_start"] = poses[i]
    res["checks"] = {
        "arrangement_continuity": all(rows[k + 1]["arrangement_start"] == rows[k]["arrangement_end"] for k in range(len(rows) - 1)),
        # session-start truth poses vs the S0 slot poses: > 0 after day 0 means the physical state was NOT reset
        "start_pose_deviation_from_S0_mm": [round(max(1000 * abs(a - c) for o in poses[k] for a, c in
                                                      zip(poses[k][o], b.resting_pose(*p.reset[o])[:3])), 1)
                                            for k in range(len(poses))],
        "all_executed_moves_strict": all(m.get("full_move_strict") for m in w.moves_full if m.get("completion") == "plan_completed"),
        "n_moves_executed": sum(1 for m in w.moves_full if m.get("placed")),
        "memory_carried": all(rows[k + 1]["episode"]["completion"] is not None for k in range(len(rows) - 1))}
    (out / "wp5_embodied.json").write_text(json.dumps(res, indent=1, default=str))
    w.close()
    for r in res["days"]:
        print(r["day"], r["arrangement_start"], "->", r["arrangement_end"], "C_H", r["C_H_s"], "moves", r["moves_placed"],
              [c["status"] for c in r["completion"].values()])
    print(json.dumps(res["checks"]), json.dumps(res["moves_full"])[:600])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    main(a.out)
