"""A4 structural suite: multi-view instance correspondence (detector + tracker in cube_tracker.py; robot-side only).
Ground truth from simulator segmentation is used ONLY here, for scoring (duplicates, misses, false positives,
identity switches, ambiguity correctness). Seeds 0-2 (env layout / planner seed; scenes are explicit).
  python experiments/w11/a4/a4_suite.py --out <A4> [--seeds 0,1,2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a4_harness import Harness  # noqa: E402
from cube_tracker import P, Tracker  # noqa: E402

OFF = [6.0, 6.0, -3.0, 0.0, 0.0, 0.0, 1.0]   # off-stage pose (below the floor, out of every view)
GREY = (0.55, 0.55, 0.58, 1.0)

# each case: list of ticks; tick = (placements or None (unchanged), gap (robot did not watch since last tick), extras)
CASES = {
    "C1_one_object_multiview": [({"cube0": "OFF", "cube1": "DESK_FLOOR"}, False, {})] * 3,
    "C2_two_same_category": [({"cube0": "L3", "cube1": "L4"}, False, {})] * 3,
    "C3_occlusion_reappearance": [({"cube0": "OFF", "cube1": "DESK_FLOOR"}, False, {}),
                                  (None, False, {"occluder": "DESK_FLOOR"}),
                                  (None, False, {})],
    "C4_identical_watched": [({"cube0": "L3", "cube1": "L4"}, False, {"identical": True})] * 3,
    "C5a_identical_unobserved_exchange": [({"cube0": "L3", "cube1": "L4"}, False, {"identical": True}),
                                          ({"cube0": "L4", "cube1": "L3"}, True, {"identical": True})],
    "C5b_identical_gap_no_exchange": [({"cube0": "L3", "cube1": "L4"}, False, {"identical": True}),
                                      ({"cube0": "L3", "cube1": "L4"}, True, {"identical": True})],
    "C5c_distinct_unobserved_exchange": [({"cube0": "L3", "cube1": "L4"}, False, {}),
                                         ({"cube0": "L4", "cube1": "L3"}, True, {})],
    "C7_adjacent_pair_unsupported": [({"cube0": "DESK_FLOOR+0.06", "cube1": "DESK_FLOOR"}, False, {})] * 2,
    "C6_moved_while_unobserved": [({"cube0": "L3", "cube1": "DESK_FLOOR"}, False, {}),
                                  ({"cube0": "L3", "cube1": "L4"}, True, {})],
}


def set_scene(h: Harness, pl: dict, extras: dict) -> None:
    def pose(v):
        if v == "OFF":
            return OFF
        if "+" in v:                       # placement shifted along +x by the given metres (adjacent-pair stress)
            base, dx = v.split("+")
            q = list(h.b.resting_pose(base))
            q[0] += float(dx)
            return q
        return h.b.resting_pose(v)
    h.guard.set_cube_poses("scenario_setup", {o: pose(v) for o, v in pl.items()}, tick=-1)


def gt_of(det: dict, views_by_name: dict) -> str | None:
    m = det["_mask"]
    ev = views_by_name[det["view"]]["_eval_masks"]
    best = max(ev, key=lambda o: int((ev[o] & m).sum()))
    return best if int((ev[best] & m).sum()) > 0.5 * m.sum() else None


def run_case(h: Harness, name: str, ticks: list, bgs: dict) -> dict:
    tr = Tracker()
    label_gt, rows = {}, []
    # no 'restore' call: the original look is a mesh material (texture id -1); identical cases run last
    for ti, (pl, gap, ex) in enumerate(ticks):
        if pl is not None:
            set_scene(h, pl, ex)
        if ex.get("identical"):
            h.recolour("cube0", GREY)
            h.recolour("cube1", GREY)
        if ex.get("occluder"):
            xy = h.b.resting_pose(ex["occluder"])[:2]
            for cx, cy, yaw in ((xy[0] + 0.25, xy[1], 0.0), (xy[0] - 0.25, xy[1], 0.0), (xy[0], xy[1] + 0.25, 1.5708),
                                (xy[0], xy[1] - 0.25, 1.5708)):
                h.occluder([cx, cy, 0.3], [0.02, 0.35, 0.3], yaw)     # a box of panels around the cube
        views = h.views()
        vb = {v["view"]: v for v in views}
        out = tr.step(views, bgs, gap)
        visible_gt = sorted(o for o in ("cube0", "cube1") if any(v["_eval_masks"][o].sum() >= 50 for v in views))
        inst = []
        for it in out:
            gts = [gt_of(d, vb) for d in it["_dets"]]
            g = max(set(gts), key=gts.count)
            inst.append({"label": it["label"], "how": it["how"], "gt": g, "n_views": len(set(it["views"])),
                         "xyz": it["xyz"]})
        dup = len([i for i in inst if i["gt"]]) - len({i["gt"] for i in inst if i["gt"]})
        miss = [o for o in visible_gt if o not in {i["gt"] for i in inst}]
        fp = [i for i in inst if i["gt"] is None]
        switches, amb_ok, amb_bad = [], 0, 0
        for i in inst:
            if i["how"] in ("new",) and i["gt"]:
                label_gt[i["label"]] = i["gt"]
            elif i["how"] in ("position", "appearance"):
                if label_gt.get(i["label"]) not in (None, i["gt"]):
                    switches.append({"label": i["label"], "was": label_gt[i["label"]], "now": i["gt"]})
            elif i["how"] == "ambiguous":
                cand = {label_gt.get(l) for l in i["label"].split("|")}
                amb_ok += i["gt"] in cand
                amb_bad += i["gt"] not in cand
        rows.append({"tick": ti, "gap": gap, "placements": pl, "visible_gt": visible_gt, "instances": inst,
                     "duplicates": dup, "misses": miss, "false_positives": len(fp), "identity_switches": switches,
                     "ambiguous_correct_set": amb_ok, "ambiguous_wrong_set": amb_bad,
                     "track_status": {k: v["status"] for k, v in tr.tracks.items()}})
        h.clear_extra()
    return {"case": name, "ticks": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--ignore-gap", action="store_true", help="BASELINE: position-only identity (unwatched gaps ignored)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allres = {"params": P, "cases": {}}
    t0 = time.time()
    for seed in [int(s) for s in a.seeds.split(",")]:
        h = Harness(seed)
        h.guard.set_cube_poses("scenario_setup", {"cube0": OFF, "cube1": OFF}, tick=-1)
        bgs = {v["view"]: v["depth"] for v in h.views()}       # declared empty-scene depth per fixed pose (calibration)
        # identical-look cases LAST: removing the mesh-material texture cannot be undone in pybullet (no texture id)
        order = sorted(CASES, key=lambda n: any(ex.get("identical") for _, _, ex in CASES[n]))
        for name in order:
            ticks = CASES[name]
            r = run_case(h, name, [(pl, False if a.ignore_gap else g, ex) for pl, g, ex in ticks], bgs)
            allres["cases"][f"{name}|s{seed}"] = r
            last = r["ticks"][-1]
            print(seed, name, "dup", sum(t["duplicates"] for t in r["ticks"]), "miss", sum(len(t["misses"]) for t in r["ticks"]),
                  "fp", sum(t["false_positives"] for t in r["ticks"]), "switch", sum(len(t["identity_switches"]) for t in r["ticks"]),
                  "amb ok/bad", sum(t["ambiguous_correct_set"] for t in r["ticks"]), sum(t["ambiguous_wrong_set"] for t in r["ticks"]),
                  "last", [(i["label"], i["how"], i["gt"], i["n_views"]) for i in last["instances"]], last["track_status"], flush=True)
        h.env.close()
    allres["wall_s"] = round(time.time() - t0, 1)
    (a.out / ("a4_suite_baseline_position_only.json" if a.ignore_gap else "a4_suite.json")).write_text(json.dumps(allres, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


if __name__ == "__main__":
    main()
