"""G0.5 source regions: can a cube that starts ON THE SHELF be picked / moved? (privileged feasibility diagnostic)

Scene: o2 env, reset(seed), then cube1 is set (experimenter override, no robot motion) to the pose it had after a
real embodied L3 placement (G0.3 run g03_o2_s0_cube1_L3, end_snapshot). Probes, each in a fresh process:
  native_move_L2   targeted goal OnFixture(cube1) + board L2, upstream operators
  native_holding   goal {Holding(robot, cube1)}, upstream operators (Pick needs OnGround)
  patched_holding  goal {Holding(robot, cube1)}, Pick WITHOUT the OnGround precondition (one-line runtime patch P3)
  python experiments/w11/g0/g05_shelf_source.py --out <G0>/runs/g05
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]
PLACED_L3 = [1.8622182607650757, 2.321669340133667, 0.6102030277252197,
             -0.5000674061549056, 0.5000945262711478, -0.4999083511434948, -0.49992968960858203]


def models_for(env, probe: str):
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    from relational_structs import GroundAtom
    from bilevel_planning.structs import RelationalAbstractGoal
    import shelfplus as sp
    m = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space, num_objects=2,
                                       config=Shelf3DEnvConfig())
    if probe == "native_move_L2":
        return sp.targeted_models(m, "cube1"), None
    preds = {p.name: p for p in m.predicates}
    patch = None
    if probe == "patched_holding":  # P3: drop OnGround from Pick preconditions (one line)
        skills = set()
        for sk in m.skills:
            op = sk.operator
            if op.name == "Pick":
                op = dataclasses.replace(op, preconditions={a for a in op.preconditions if a.predicate.name != "OnGround"})
                patch = {"id": "P3", "pick_preconditions": sorted(str(a) for a in op.preconditions)}
            skills.add(dataclasses.replace(sk, operator=op))
        m = dataclasses.replace(m, skills=skills)

    def goal(x):
        return RelationalAbstractGoal({GroundAtom(preds["Holding"], [x.get_object_from_name("robot"),
                                                                    x.get_object_from_name("cube1")])},
                                      m.state_abstractor)
    return dataclasses.replace(m, goal_deriver=goal), patch


def job(item: dict) -> dict:
    import shelfplus as sp
    from g0_moves import _override_init
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    probe, seed, out = item["probe"], item["seed"], Path(item["out"])
    out.mkdir(parents=True, exist_ok=True)
    res = {"probe": probe, "seed": seed, "provenance": "privileged feasibility diagnostic", "init": {"cube1": PLACED_L3}}
    t0, env = time.time(), None
    try:
        res["patch_P1"] = sp.apply_layer_place_patch()
        sp.set_place_board(1)
        env = sp.make_env(2, allow_state_access=True)
        obs, info = env.reset(seed=seed)
        obs = _override_init(env, {"cube1": PLACED_L3})
        mon = sp.MultiObjectMonitor(env)
        res["initial_regions"] = {c: mon.geom.region(c) for c in mon.names}
        models, res["patch_P3"] = models_for(env, probe)
        res["initial_abstract_state"] = sorted(str(a) for a in models.state_abstractor(models.observation_to_state(obs)).atoms)
        agent = BilevelPlanningAgent(models, seed=seed, **sp.AGENT_KWARGS)
        t1 = time.time()
        try:
            agent.reset(obs, info)
            res["plan_found"] = True
        except BaseException as e:  # noqa: BLE001
            res.update(plan_found=False, exception=f"{type(e).__name__}: {e}"[:300])
        res["planning_time_s"] = round(time.time() - t1, 3)
        if res["plan_found"]:
            mon.begin_move("cube1", 1)
            n = 0
            for n in range(1, sp.MOVE_STEP_BUDGET + 1):
                try:
                    a = agent.step()
                except AgentFailure:
                    break
                mon.set_step(n)
                before = obs
                obs, _, term, trunc, info = env.step(a)
                mon.after_step(n, a, before, obs)
            ev = mon.end_move(n)
            res["exec"] = {"steps": n, "held_at_end": mon.held(), "A1a": ev["A1a_grasp_identity"],
                           "A1c": ev["A1c_nontarget"], "revert_steps": ev["revert_steps"],
                           "cube1_max_rise_m": ev["A1a_grasp_identity"]["max_rise_m"]["cube1"],
                           "final_regions": {c: mon.geom.region(c)["region"] for c in mon.names}}
    except BaseException as e:  # noqa: BLE001
        res.update(error=f"{type(e).__name__}: {e}"[:500], traceback=traceback.format_exc()[-2000:])
    finally:
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if env is not None:
            env.close()
        (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = [{"probe": p, "seed": 0, "out": str(a.out / f"{p}_s0")} for p in ("native_move_L2", "native_holding")]
    items += [{"probe": "patched_holding", "seed": s, "out": str(a.out / f"patched_holding_s{s}")} for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(len(items), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            print(json.dumps({k: r.get(k) for k in ("probe", "seed", "plan_found", "exception", "planning_time_s", "error")}),
                  json.dumps({k: (r.get("exec") or {}).get(k) for k in ("steps", "held_at_end", "revert_steps", "cube1_max_rise_m", "final_regions")}),
                  flush=True)


if __name__ == "__main__":
    main()
