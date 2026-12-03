"""W11 Phase II: slot-level observation coverage calibration for Shelf3D+ (evaluator-side, privileged segmentation).
For every declared slot, one cube is placed there (others parked off-view), the robot drives to each fixed observation
pose ([S2,6], [S2,1]) and renders base + wrist views; max segmentation pixel count over views is recorded per seed.
A slot is `covered` iff min over seeds >= tau (50, the G1 threshold). Output feeds SymbolicObserver(slot_coverage=...)
so the symbolic tier inherits the embodied viewpoint limits instead of a declared placement-level coverage.
  python experiments/w11/p2/calibrate_coverage.py --out experiments/w11/p2/configs/shelf3d_plus_p2_coverage.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hh2.binding import SceneBinding  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402
from hh2.shelf_env import ShelfWorld  # noqa: E402

PARK = [5.0, -5.0, 0.025, 0, 0, 0, 1]   # off-view floor spot for the other cubes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101])
    ap.add_argument("--tau", type=int, default=50)
    a = ap.parse_args()
    import g07_proxy as gp
    from household.robot import goto, pose_target
    b = SceneBinding.load()
    p = HouseholdProfile.from_config(load_households(), "H_AA")
    px = {}
    for s in a.seeds:
        w = ShelfWorld(b, p.objects, s)
        w.setup(dict(p.reset))
        w.set_resident_zone("AWAY")
        probe = p.objects[0]
        others = {o: [5.0 + i, -5.0, 0.025, 0, 0, 0, 1] for i, o in enumerate(p.objects[1:])}
        w._write("resident_executor", others, 0)
        for pl, P in b.placements.items():
            for slot in P.slots:
                w._write("resident_executor", {probe: b.resting_pose(pl, slot)}, 0)
                best = 0
                for ph, k in (("S2", 6), ("S2", 1)):
                    tg = pose_target(ph, k)
                    w.obs, _ = goto(w.env, w.counter, tg["base"], tg["arm"], w.mon)
                    v = gp.render_views(w.inner, {probe: w.inner._cubes[w.cube_of[probe]]})
                    best = max(best, max(c["pixels"][probe] for c in v.values()))
                px.setdefault(f"{pl}:{slot}", []).append(int(best))
        w.close()
    cov = {k: {"px_per_seed": v, "covered": min(v) >= a.tau} for k, v in sorted(px.items())}
    res = {"tau_px": a.tau, "seeds": a.seeds, "poses": [["S2", 6], ["S2", 1]], "provenance":
           "evaluator segmentation pixel counts (privileged calibration); resident proxy at AWAY (no human occlusion)",
           "slots": cov}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["px_per_seed"], v["covered"]) for k, v in cov.items()}, indent=0))


if __name__ == "__main__":
    main()
