"""W11 Phase III WP1 stages C-E + negative controls through the TASK PLANNER (KinDER bilevel planner, AGENT_KWARGS of
W09/G0/G1-A) with the CounterPick-backed region models (`counter_skill.counter_models`). Privileged planning (true
observation vector); the evaluator reads simulator truth only to score. Strict contract (unchanged from G1-A, tightened
to the whole trajectory): plan completed · target in the requested region · only the target ever grasped · every
non-target's MAXIMUM displacement over the trajectory < 5 mm · hand empty · 0 collision-reverted steps.
  python experiments/w11/p3/counter_matrix.py --out <dir> --seeds 100 101 102 [--cases NAME ...] [--frames]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "g0"), str(HERE)]

import prpl_audit as pa  # noqa: E402
from counter_diag import collision_probe  # noqa: E402
from counter_skill import counter_models  # noqa: E402

# name: (src region, src slot m, goal, other region, other slot m, kind)
CASES = {
    "C_LR": ("COUNTER_LEFT", 0.20, "COUNTER_RIGHT", "FLOOR", None, "C"),
    "C_RL": ("COUNTER_RIGHT", 0.20, "COUNTER_LEFT", "FLOOR", None, "C"),
    "D_LR_otherDest": ("COUNTER_LEFT", 0.20, "COUNTER_RIGHT", "COUNTER_RIGHT", 0.22, "D"),
    "D_RL_otherDest": ("COUNTER_RIGHT", 0.20, "COUNTER_LEFT", "COUNTER_LEFT", 0.22, "D"),
    "D_LR_adjacent": ("COUNTER_LEFT", 0.26, "COUNTER_RIGHT", "COUNTER_LEFT", 0.11, "D"),
    "D_RL_adjacent": ("COUNTER_RIGHT", 0.26, "COUNTER_LEFT", "COUNTER_RIGHT", 0.11, "D"),
    "E_LR_inner": ("COUNTER_LEFT", 0.12, "COUNTER_RIGHT", "FLOOR", None, "E"),
    "E_LR_outer": ("COUNTER_LEFT", 0.28, "COUNTER_RIGHT", "FLOOR", None, "E"),
    "E_RL_inner": ("COUNTER_RIGHT", 0.12, "COUNTER_LEFT", "FLOOR", None, "E"),
    "E_RL_outer": ("COUNTER_RIGHT", 0.28, "COUNTER_LEFT", "FLOOR", None, "E"),
    # negative controls
    "N_goal_true": ("COUNTER_LEFT", 0.20, "COUNTER_LEFT", "FLOOR", None, "N"),      # already satisfied: touch nothing
    "N_unreachable": ("COUNTER_LEFT_BACK", 0.20, "COUNTER_RIGHT", "FLOOR", None, "N"),  # 0.45 m deep: expect refusal
    "N_floor_dest": ("COUNTER_LEFT", 0.20, "FLOOR", "FLOOR", None, "N"),          # no counter->floor operator
}
BACK_DY = 0.45


def setup(inner, region, slot):
    if region == "COUNTER_LEFT_BACK":
        xyz = pa.setup_xyz(inner, "COUNTER_LEFT", slot)
        return [xyz[0], xyz[1] + BACK_DY, xyz[2]]
    return pa.setup_xyz(inner, region, slot)


def attempt(name, seed, out, frames=False):
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    src, slot, goal, other, oslot, kind = CASES[name]
    rec = {"case": name, "kind": kind, "seed": seed, "source": src, "source_slot_m": slot, "goal": goal,
           "other": other, "other_slot_m": oslot, "reverts": 0, "revert_detail": [], "grasped_sequence": [],
           "provenance": "privileged planning (true obs vector); evaluator reads sim truth"}
    env = pa.make_env(2)
    t_all = time.time()
    try:
        env.reset(seed=seed)
        inner = pa.inner_of(env)
        pa.set_cube(inner, "cube0", setup(inner, src, slot))
        if other != "FLOOR":
            pa.set_cube(inner, "cube1", setup(inner, other, oslot))
        obs = pa.obs_now(env)
        rec["setup"] = {"cube0": pa.region_of(inner, "cube0"), "cube1": pa.region_of(inner, "cube1"),
                        "cube0_xyz": [round(v, 3) for v in pa.cube_pose(inner, "cube0")[0]],
                        "cube1_xyz": [round(v, 3) for v in pa.cube_pose(inner, "cube1")[0]]}
        p0 = {c: pa.cube_pose(inner, c)[0] for c in ("cube0", "cube1")}
        m, P = counter_models(env, 2)
        models = pa.with_goal(m, P, "cube0", goal)
        x0 = models.observation_to_state(obs)
        rec["goal_true_at_start"] = bool(models.goal_deriver(x0).check_state(x0))
        agent = BilevelPlanningAgent(models, seed=seed, **pa.AGENT_KWARGS)
        t = time.time()
        try:
            agent.reset(obs, {})
            rec.update(plan_found=True, planning_s=round(time.time() - t, 2), plan_length=len(agent._planned_actions))
        except BaseException as e:  # noqa: BLE001
            rec.update(plan_found=False, planning_s=round(time.time() - t, 2),
                       failure=f"planning: {type(e).__name__}: {e}"[:200])
            rec["final_region"] = {c: pa.region_of(inner, c) for c in ("cube0", "cube1")}
            return rec
        maxd, fr, n, exit_ = {"cube1": 0.0}, [], 0, "budget"
        for n in range(1, 3000):
            try:
                a = agent.step()
            except AgentFailure as e:
                exit_ = "plan_exhausted" if "Ran out" in str(e) else f"agent_failure: {e}"[:100]
                n -= 1
                break
            sig = pa.robot_sig(inner)
            obs, _, term, trunc, info = env.step(a)
            agent.update(obs, 0.0, term or trunc, info)
            if float(np.max(np.abs(a[:-1]))) > 1e-4 and float(np.max(np.abs(pa.robot_sig(inner) - sig))) < 1e-7:
                rec["reverts"] += 1
                if len(rec["revert_detail"]) < 5:
                    rec["revert_detail"].append({"step": n, **collision_probe(inner, a)})
            g = inner._grasped_object
            if g and (not rec["grasped_sequence"] or rec["grasped_sequence"][-1] != g):
                rec["grasped_sequence"].append(g)
            maxd["cube1"] = max(maxd["cube1"], 1000 * float(np.linalg.norm(np.subtract(pa.cube_pose(inner, "cube1")[0],
                                                                                       p0["cube1"]))))
            if frames and n % 4 == 0:
                fr.append(np.asarray(inner.render())[..., :3])
        rec.update(executed=n, loop_exit=exit_, max_nontarget_disp_mm={k: round(v, 2) for k, v in maxd.items()})
        rec["final_region"] = {c: pa.region_of(inner, c) for c in ("cube0", "cube1")}
        rec["final_nontarget_disp_mm"] = round(1000 * float(np.linalg.norm(np.subtract(pa.cube_pose(inner, "cube1")[0],
                                                                                    p0["cube1"]))), 2)
        rec["hand_empty_end"] = inner._grasped_object is None
        completed = exit_ == "plan_exhausted" and n == rec["plan_length"]
        placed = rec["final_region"]["cube0"] == goal
        target_touched = "cube0" in rec["grasped_sequence"]
        rec["plan_completed"] = completed
        rec["selective"] = rec["grasped_sequence"] in (["cube0"], []) and maxd["cube1"] < 5.0
        rec["full_move_strict"] = bool(completed and placed and target_touched and rec["selective"] and
                                       rec["hand_empty_end"] and rec["reverts"] == 0)
        rec["symbolic_only"] = bool(completed and placed and not rec["full_move_strict"])
        rec["failure"] = None if rec["full_move_strict"] else (
            "not_completed" if not completed else "wrong_placement" if not placed else
            "no_target_grasp" if not target_touched else "not_selective" if not rec["selective"] else
            "hand_not_empty" if not rec["hand_empty_end"] else "reverted_steps")
        if fr:
            import imageio.v2 as imageio
            imageio.mimsave(out / f"{name}_s{seed}.gif", [f[::2, ::2] for f in fr], duration=0.1, loop=0)
    except BaseException as e:  # noqa: BLE001
        rec["failure"] = f"exception: {type(e).__name__}: {e}"[:300]
        rec["traceback"] = traceback.format_exc()[-1200:]
    finally:
        rec["wall_s"] = round(time.time() - t_all, 1)
        env.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--frames", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.cases:
        for s in a.seeds:
            r = attempt(c, s, a.out, frames=a.frames and s == a.seeds[0])
            print(json.dumps({k: r.get(k) for k in ("case", "seed", "plan_found", "planning_s", "loop_exit",
                                                    "final_region", "grasped_sequence", "max_nontarget_disp_mm",
                                                    "reverts", "full_move_strict", "failure", "wall_s")}), flush=True)
            with open(a.out / "attempts.jsonl", "a") as f:
                f.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    main()
