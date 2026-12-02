"""E0 Phase 2 feasibility pre-checks for H2/H3 (DESIGN §4), checks (b) and (c). Check (a) = G1 F1 script, unchanged:
  python experiments/w11/g1/f1_feasibility.py --out <E0>/feasibility/move_L4_c0L2 --cands a --cube0 L2 --dest L4
(b) cube1 at L3 (and L4 / DESK_FLOOR) with cube0@L2 is `detected` (>= tau px) by the G1 visibility_filtered observer,
    resident AWAY and at SHELF_SIDE.  (c) resident take/put round trips of the H2/H3 activity-1 + cleanup sequence,
    placement classification at L2/L3/L4, and inspections of L2.  Privileged diagnostics; dev seeds 0-2.
  python experiments/w11/e0/feasibility.py --out <E0>/feasibility
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401


def job(item: dict) -> dict:
    import shelfplus as sp
    from e0core.config import household_cfg, load_e0
    from household.guard import StateWriteGuard, refresh_obs
    from household.observer import Observer, TruthAccess
    from household.resident import HumanEmbodiment, ResidentExecutor, ResidentObservation
    from household.robot import StepCounter
    from household.scene import SceneBinding
    hh, seed = item["hh"], item["seed"]
    cfg = household_cfg(load_e0(), hh)
    sp.apply_layer_place_patch()
    env = sp.make_env(2, allow_state_access=True)
    env.reset(seed=seed)
    inner = sp.inner_env(env)
    guard, b = StateWriteGuard(inner), SceneBinding(cfg, inner)
    rc, oc = cfg["resident"], cfg["observation"]
    emb = HumanEmbodiment(inner.physics_client_id, b.zones, rc["held_offset_m"], rc["held_z_m"])
    emb.set_zone("AWAY")
    guard.set_cube_poses("scenario_setup", {o: b.resting_pose(p) for o, p in cfg["initial"].items()}, tick=-1)
    mon, cnt = sp.MultiObjectMonitor(env), StepCounter()
    robs = ResidentObservation(b)
    ex = ResidentExecutor(guard, b, robs, emb, lambda: refresh_obs(env))
    obsr = Observer(env, cnt, mon, [tuple(p) for p in oc["poses"]], "visibility_filtered", TruthAccess(b, emb),
                    {"proxy": emb.body, **inner._cubes}, list(b.zones), oc["coverage_human"], oc["coverage_objects"],
                    int(oc["tau_px"]))
    res = {"hh": hh, "seed": seed, "theta": rc["theta"], "initial": cfg["initial"], "tier": "privileged diagnostic"}
    place = lambda: {o: b.placement_of(o) for o in ("cube0", "cube1")}  # noqa: E731
    res["c_initial_roundtrip"] = place() == cfg["initial"]

    def view(label: str, zone: str) -> dict:
        emb.set_zone(zone)
        e = obsr.observe(0, label)
        return {"label": label, "resident_zone": zone, "truth": place(),
                "observed": {o: e["objects"][o]["detected"] for o in ("cube0", "cube1")},
                "values": {o: e["objects"][o]["placements"] for o in ("cube0", "cube1")},
                "human": e["human"], "max_px": e["_diag"]["max_px"], "unreached": e["_diag"]["unreached"]}

    views = [view("initial", "AWAY"), view("initial", "SHELF_SIDE")]
    th, init1 = rc["theta"]["cube1"], cfg["initial"]["cube1"]
    seq = [("SHELF_SIDE", "take", [init1]), ("DESK", "put", ["DESK_FLOOR"]), ("DESK", "take", ["DESK_FLOOR"]),
           ("SHELF_SIDE", "put", [th])]
    steps = []
    for t, (z, k, tg) in enumerate(seq):
        o = ex.perform(t, {"zone": z, "kind": k, "obj": "cube1", "purpose": "feasibility", "targets": tg})
        steps.append({"tick": t, "zone": z, "kind": k, "targets": tg, "took": o.get("took"), "put": o.get("put"),
                      "placements": place()})
        if k == "put" and tg == ["DESK_FLOOR"]:
            views.append(view("cube1@DESK_FLOOR", "AWAY"))
    res["c_steps"] = steps
    res["c_sequence_ok"] = (steps[0]["took"] == "cube1" and steps[1]["placements"]["cube1"] == "DESK_FLOOR"
                            and steps[2]["took"] == "cube1" and steps[3]["placements"]["cube1"] == th
                            and all(s["placements"]["cube0"] == "L2" for s in steps))
    res["c_inspect_L2"] = {"cube0": robs.inspect("SHELF_SIDE", "L2", "cube0"),
                           "cube1": robs.inspect("SHELF_SIDE", "L2", "cube1")}
    views += [view(f"cube1@{th}", "AWAY"), view(f"cube1@{th}", "SHELF_SIDE")]
    other = "L4" if th == "L3" else "L3"
    ex.perform(9, {"zone": "SHELF_SIDE", "kind": "take", "obj": "cube1", "purpose": "feasibility", "targets": [th]})
    ex.perform(10, {"zone": "SHELF_SIDE", "kind": "put", "obj": "cube1", "purpose": "feasibility", "targets": [other]})
    res["c_other_layer_roundtrip"] = place() == {"cube0": "L2", "cube1": other}
    views += [view(f"cube1@{other}", "AWAY"), view(f"cube1@{other}", "SHELF_SIDE")]
    res["views"] = views
    tau = int(oc["tau_px"])
    res["b_cube1_detected_correct"] = {f"{v['label']}|{v['resident_zone']}": v["observed"]["cube1"] == v["truth"]["cube1"]
                                       for v in views}
    res["b_cube1_px"] = {f"{v['label']}|{v['resident_zone']}": v["max_px"].get("cube1", 0) for v in views}
    res["b_cube0_px_L2"] = [v["max_px"].get("cube0", 0) for v in views]
    res["tau"] = tau
    res["state_writes"] = guard.summary()
    env.close()
    (Path(item["out"]) / f"checks_bc_{hh}_s{seed}.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [{"hh": h, "seed": s, "out": str(a.out)} for h in ("H2", "H3") for s in a.seeds]
    with mp.get_context("spawn").Pool(len(items), maxtasksperchild=1) as pool:
        rs = pool.map(job, items)
    summ = []
    for r in rs:
        summ.append({"hh": r["hh"], "seed": r["seed"], "c_initial": r["c_initial_roundtrip"],
                     "c_sequence": r["c_sequence_ok"], "c_other": r["c_other_layer_roundtrip"],
                     "c_inspect_L2": r["c_inspect_L2"], "b_all_correct": all(r["b_cube1_detected_correct"].values()),
                     "b_px": r["b_cube1_px"], "b_wrong": [k for k, v in r["b_cube1_detected_correct"].items() if not v],
                     "cube0_px_L2_max": max(r["b_cube0_px_L2"]), "violations": r["state_writes"]["violations"]})
    (a.out / "checks_bc_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
