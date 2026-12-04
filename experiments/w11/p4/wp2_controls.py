"""W11 Phase IV WP2: controls for the sensor-derived PrplLab3D CounterPick MOVE (direct MOVE calls, no episode).

Each control builds a declared scene in PrplSensorCounterWorld (T3-prpl-sg), runs the robot's observer, optionally
changes the world WITHOUT an observation (stale belief / unwatched move), then calls robot_move(target, COUNTER_RIGHT).
Strict contract and evaluator truth as in the loop. Distinct appearance unless the control says otherwise.
  positive  P1 source prep slot · P2 source park slot · P3 source side slot (other object adjacent on the counter)
  negative  N1 lookalike objects swapped while unobserved -> ambiguous -> refusal expected
            N2 resident standing in front of the target during the local look -> occlusion -> refusal expected
            N3 stale belief: target taken away after the last observation -> local look finds nothing -> refusal
            N4 unknown occupancy at the destination (the other object hidden behind a declared render-only occluder):
               occupancy exclude (unknown-as-absent) vs conservative (refuse) -- both reported
            T1 truth perturbation: true poses of non-robot objects perturbed after observation -> planning vector unchanged
  python experiments/w11/p4/wp2_controls.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "p3"), str(HERE.parents[0] / "g0"),
                str(HERE.parents[0] / "g1"), str(HERE.parents[2] / "src"), str(HERE)]
from hh2.binding import SceneBinding  # noqa: E402
from hh2.prpl_sensor import PrplSensorCounterWorld, PrplSensorObserver, build_prpl_planning_obs  # noqa: E402
from run_prpl_sensor_loop import APPEAR  # noqa: E402

B = SceneBinding.load("prpl_lab3d_p3_counter")
SEED = 103


def make(arr, appearance="distinct", occupancy="exclude"):
    import pybullet as pb
    w = PrplSensorCounterWorld(B, ["spice", "bowl"], SEED)
    w.occupancy = occupancy
    if appearance == "distinct":
        for o, c in APPEAR.items():
            pb.changeVisualShape(w.inner._cubes[w.cube_of[o]], -1, rgbaColor=[*c, 1.0], physicsClientId=w.cid)
    w.setup(arr)
    w.set_resident_zone("AWAY")
    o = PrplSensorObserver(w, arr)
    w.sensor = o
    return w, o


def strict_row(name, rep, expect):
    keep = ("completion", "outcome_class", "placed", "full_move_strict", "max_nontarget_disp_mm", "reverted_steps",
            "grasped_sequence", "_eval_planning_pose_error", "local_look")
    r = {"control": name, "expect": expect, **{k: rep.get(k) for k in keep}}
    led = rep.get("planning_ledger") or {}
    r["ledger"] = {k: led.get(k) for k in ("excluded", "last_known_obstacles", "refusal", "occupancy")}
    r["ledger_fields"] = led.get("fields")
    r["as_expected"] = "n/a (informational)" if expect == "report" else \
        ((expect == "strict" and bool(rep.get("full_move_strict"))) or
         (expect == "refusal" and not rep.get("placed") and rep.get("outcome_class", "").endswith("refusal")))
    return r


def main(out: Path):
    rows = []
    for name, slot in (("P1_source_prep", "prep"), ("P2_source_park", "park"), ("P3_source_side", "side")):
        other = "park" if slot != "park" else "side"
        w, o = make({"spice": ("COUNTER_LEFT", slot), "bowl": ("COUNTER_LEFT", other)})
        o.observe(0.0, w, "AWAY")
        rows.append(strict_row(name, w.robot_move("spice", "COUNTER_RIGHT", 60.0), "strict"))
        w.close()
    # N1 lookalike swap while unobserved
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_LEFT", "park")}, appearance="lookalike")
    o.observe(0.0, w, "AWAY")
    w.guard.set_cube_poses("scenario_setup", {w.cube_of["spice"]: B.resting_pose("COUNTER_LEFT", "park"),
                                              w.cube_of["bowl"]: B.resting_pose("COUNTER_LEFT", "prep")}, tick=1)
    o.observe(300.0, w, "AWAY")       # > continuity window: re-identification by appearance -> lookalikes ambiguous
    rows.append(strict_row("N1_lookalike_swap_unwatched", w.robot_move("spice", "COUNTER_RIGHT", 360.0), "refusal"))
    rows[-1]["state_at_move"] = dict(o.last["state"])
    w.close()
    # N2 resident occludes the target during the local look
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "a")})
    o.observe(0.0, w, "AWAY")
    w.place_proxy_xy(0.10, 1.00, math.pi / 2)        # declared standing position in front of the prep slot
    rep = w.robot_move("spice", "COUNTER_RIGHT", 60.0)
    rows.append(strict_row("N2_resident_occludes_local_look", rep, "refusal"))
    w.close()
    # N3 stale belief: target removed after the last observation
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "a")})
    o.observe(0.0, w, "AWAY")
    w.guard.set_cube_poses("scenario_setup", {w.cube_of["spice"]: [6.0, 6.0, -3.0, 0, 0, 0, 1]}, tick=1)
    rows.append(strict_row("N3_stale_belief_target_gone", w.robot_move("spice", "COUNTER_RIGHT", 60.0), "refusal"))
    w.close()
    # N4 unknown occupancy at the destination
    for occ in ("exclude", "conservative"):
        w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "b")}, occupancy=occ)
        o.observe(0.0, w, "AWAY")
        import pybullet as pb
        vis = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[0.10, 0.02, 0.16], rgbaColor=[0.55, 0.5, 0.45, 1],
                                   physicsClientId=w.cid)
        pb.createMultiBody(0, -1, vis, [0.42, 1.50, 0.99], physicsClientId=w.cid)     # render-only occluder (declared)
        obs = o.observe(120.0, w, "AWAY")
        rep = w.robot_move("spice", "COUNTER_RIGHT", 180.0)
        r = strict_row(f"N4_unknown_occupancy_{occ}", rep, "refusal" if occ == "conservative" else "report")
        r["bowl_state_at_move"] = obs["object_state"]["bowl"]
        rows.append(r)
        w.close()
    # T1 truth perturbation
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "a")})
    o.observe(0.0, w, "AWAY")
    look = o.local_look("spice")
    import prpl_audit as pa
    w.obs = pa.obs_now(w.env)
    p1, _ = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look)
    from homeostasis.perception.perceived_state import field_index
    idx = field_index(w.env.observation_space)
    pert = np.array(w.obs, dtype=np.float64)
    rng = np.random.default_rng(0)
    for (ob, f), i in idx.items():
        if ob != "robot":
            pert[i] += rng.normal(0, 0.5)
    w.obs = pert.astype(w.env.observation_space.dtype)
    p2, _ = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look)
    rows.append({"control": "T1_truth_perturbation", "expect": "identical planning vector",
                 "as_expected": bool(np.array_equal(p1, p2)), "n_fields": int(p1.size)})
    w.close()
    (out / "wp2_controls.json").write_text(json.dumps(rows, indent=1, default=str))
    for r in rows:
        print(r["control"], "expected", r["expect"], "->", r.get("completion"), r.get("outcome_class"),
              "strict" if r.get("full_move_strict") else "", r.get("max_nontarget_disp_mm"), ("AS_EXPECTED" if r["as_expected"] is True else
              r["as_expected"] if isinstance(r["as_expected"], str) else "NOT_AS_EXPECTED"), r.get("ledger", {}).get("refusal") if r.get("ledger") else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    main(a.out)
