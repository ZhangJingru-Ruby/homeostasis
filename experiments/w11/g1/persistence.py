"""G1 T8: persistence after the env's own termination condition (Shelf3D goal: all cubes up, gripper not open).

Per dev seed, ONE env, no reset: both cubes up (declared initial) -> env.step via observation motion until the env
reports terminated=True -> resident relocates cube1 to DESK_FLOOR -> robot MOVE cube1 -> L4 -> repeat once more
(2 relocations + 2 MOVEs after termination). Planning privileged (as G0).
  python experiments/w11/g1/persistence.py --out <G1>/persistence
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
    from household.robot import StepCounter, goto, move, pose_target
    from household.scene import SceneBinding, load_config
    cfg, seed = load_config(), item["seed"]
    t0 = time.time()
    sp.apply_layer_place_patch()
    env = sp.make_env(2, allow_state_access=True)
    obs, info = env.reset(seed=seed)
    inner = sp.inner_env(env)
    guard, b = StateWriteGuard(inner), SceneBinding(cfg, inner)
    guard.set_cube_poses("scenario_setup", {"cube0": b.resting_pose("L3"), "cube1": b.resting_pose("L4")})
    mon, cnt = sp.MultiObjectMonitor(env), StepCounter()
    res = {"seed": seed, "goal_reached_direct_after_setup": bool(inner.goal_reached()), "cycles": []}

    def observe():
        o = None
        for ph, k in cfg["observation"]["poses"]:
            tg = pose_target(ph, k)
            o, _ = goto(env, cnt, tg["base"], tg["arm"], mon)
        return o
    obs = observe()
    res["terminated_seen_before_first_relocation"] = cnt.terminated_seen[:3]
    for cycle in range(2):
        guard.set_cube_poses("resident_executor", {"cube1": b.resting_pose("DESK_FLOOR")}, tick=cycle)
        obs = refresh_obs(env)
        after_reloc = {o: b.placement_of(o) for o in ("cube0", "cube1")}
        obs = observe()
        rec, obs, info = move(env, obs, info, mon, cnt, "cube1", "L4", seed)
        n_term_before = len(cnt.terminated_seen)
        obs = observe()
        res["cycles"].append({"after_relocation": after_reloc, "completion": rec["completion"],
                              "placement_success": rec["placement_success"], "full_move_strict": rec["full_move_strict"],
                              "step0": rec["step0"], "last_step": rec.get("last_step"),
                              "env_terminated_at_move_end": rec.get("env_terminated"),
                              "terminated_during_post_observation": len(cnt.terminated_seen) - n_term_before,
                              "final": {o: b.placement_of(o) for o in ("cube0", "cube1")}})
    res["env_steps_total"], res["truncated_seen"] = cnt.n, cnt.truncated_seen
    res["n_terminated_steps"] = len(cnt.terminated_seen)
    res["state_writes"] = guard.summary()
    res["pass"] = bool(res["terminated_seen_before_first_relocation"] and all(
        c["completion"] == "plan_completed" and c["placement_success"] and c["final"]["cube1"] == "L4"
        for c in res["cycles"]))
    res["wall_clock_s"] = round(time.time() - t0, 2)
    env.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        rs = pool.map(job, [{"seed": s} for s in (0, 1, 2)])
    (a.out / "persistence.json").write_text(json.dumps(rs, indent=1, default=str))
    for r in rs:
        print(json.dumps({k: r[k] for k in ("seed", "pass", "goal_reached_direct_after_setup",
                                            "terminated_seen_before_first_relocation", "n_terminated_steps",
                                            "env_steps_total", "truncated_seen")}),
              [(c["completion"], c["placement_success"], c["full_move_strict"], c["final"]["cube1"],
                c["terminated_during_post_observation"]) for c in r["cycles"]])


if __name__ == "__main__":
    main()
