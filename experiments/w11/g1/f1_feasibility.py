"""G1 T2 / F1: embodied MOVE cube1 DESK_FLOOR(candidate) -> L4 with cube0 on L3 and the proxy at DESK, starting from
a fixed observation pose (as in the rollouts), then return to the observation poses. Dev seeds 0-2.
PRIVILEGED planning (true observation vector, as G0). Requirement per candidate: placement 3/3 and full-MOVE >= 2/3.
  python experiments/w11/g1/f1_feasibility.py --out <G1>/f1 [--dest L4] [--cube0 L3]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import household  # noqa: E402,F401


def job(item: dict) -> dict:
    import shelfplus as sp
    from household.guard import StateWriteGuard, refresh_obs
    from household.resident import HumanEmbodiment
    from household.robot import StepCounter, goto, move, pose_target, robot_config
    from household.scene import SceneBinding, load_config
    cfg = load_config()
    cfg["placements"]["desk_floor"] = item["cand"]
    t0 = time.time()
    res = {"cand": item["cand"], "seed": item["seed"], "start_pose": item["start"], "dest": item["dest"],
           "cube0": item["cube0"], "provenance": "privileged planning; evaluator truth"}
    res["patch"] = sp.apply_layer_place_patch()
    env = sp.make_env(2, allow_state_access=True)
    obs, info = env.reset(seed=item["seed"])
    inner = sp.inner_env(env)
    guard, b = StateWriteGuard(inner), SceneBinding(cfg, inner)
    guard.set_cube_poses("scenario_setup", {"cube0": b.resting_pose(item["cube0"]), "cube1": b.resting_pose("DESK_FLOOR")})
    emb = HumanEmbodiment(inner.physics_client_id, b.zones, 0.35, 1.0)
    emb.set_zone("DESK")
    mon, cnt = sp.MultiObjectMonitor(env), StepCounter()
    res["initial"] = {o: b.placement_of(o) for o in ("cube0", "cube1")}
    for ph, k in cfg["observation"]["poses"] if item["start"] == "sequence" else [item["start"]]:
        tg = pose_target(ph, k)
        obs, rep = goto(env, cnt, tg["base"], tg["arm"], mon)
    res["start_config"] = robot_config(inner)
    res["terminated_before_move"] = bool(cnt.terminated_seen)
    rec, obs, info = move(env, obs, info, mon, cnt, "cube1", item["dest"], item["seed"])
    res["move"] = {k: rec.get(k) for k in ("completion", "loop_exit_raw", "plan_found", "plan_length", "step0",
                                           "last_step", "placement_success", "full_move_strict", "outcome",
                                           "planning_time_s", "exec_time_s", "exception")}
    ev = rec.get("eval") or {}
    res["move"]["nontarget"] = (ev.get("A1c_nontarget") or {}).get("nontargets")
    res["move"]["revert_steps_post_release"] = ev.get("revert_steps_post_release")
    res["move"]["w09_window"] = ev.get("A1e_mc_v1_dest_w09_window")
    res["final"] = {o: b.placement_of(o) for o in ("cube0", "cube1")}
    back = []
    for ph, k in cfg["observation"]["poses"]:
        tg = pose_target(ph, k)
        obs, rep = goto(env, cnt, tg["base"], tg["arm"], mon)
        back.append(rep["reached"])
    res["returned_to_poses"] = all(back)
    res["state_writes"] = guard.summary()
    res["wall_clock_s"] = round(time.time() - t0, 2)
    env.close()
    out = Path(item["out"]) / f"{item['cand']}_{item['dest']}_c0{item['cube0']}_{'-'.join(map(str, item['start'])) if item['start'] != 'sequence' else 'seq'}_s{item['seed']}.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cands", nargs="+", default=["a", "b"])
    ap.add_argument("--dest", default="L4")
    ap.add_argument("--cube0", default="L3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [{"cand": c, "seed": s, "start": st, "dest": a.dest, "cube0": a.cube0, "out": str(a.out)}
             for c in a.cands for s in a.seeds for st in ("sequence", ["S2", 6])]
    with mp.get_context("spawn").Pool(min(12, len(items)), maxtasksperchild=1) as pool:
        rs = pool.map(job, items)
    table = {}
    for r in rs:
        key = f"{r['cand']}|start={'seq' if r['start_pose'] == 'sequence' else r['start_pose']}"
        t = table.setdefault(key, {"n": 0, "placement": 0, "full_move": 0, "plan_completed": 0, "returned": 0,
                                   "nontarget_max_mm": 0.0})
        m = r["move"]
        t["n"] += 1
        t["placement"] += bool(m["placement_success"])
        t["full_move"] += bool(m["full_move_strict"])
        t["plan_completed"] += m["completion"] == "plan_completed"
        t["returned"] += bool(r["returned_to_poses"])
        nt = m.get("nontarget") or {}
        t["nontarget_max_mm"] = max([t["nontarget_max_mm"]] + [v["max_translation_mm"] for v in nt.values()])
    for t in table.values():
        t["pass_F1"] = t["placement"] == t["n"] and t["full_move"] >= t["n"] - 1
    (a.out / "f1_table.json").write_text(json.dumps(table, indent=1))
    print(json.dumps(table, indent=1))
    for r in rs:
        print(r["cand"], r["seed"], r["start_pose"], r["move"]["completion"], r["move"]["placement_success"],
              r["move"]["full_move_strict"], r["final"], r["move"]["revert_steps_post_release"], r["terminated_before_move"])


if __name__ == "__main__":
    main()
