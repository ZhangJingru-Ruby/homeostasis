"""W11 Phase III WP1 stages A-C (direct controller execution, no task planner): countertop pick -> (lift, retreat) ->
optional region place, on KinDER PrplLab3D-o2. Privileged diagnostic (controllers read the true state); the evaluator
reads simulator truth only to SCORE. Every env step is logged per skill phase: reverted steps, grasped object, maximum
non-target displacement over the WHOLE trajectory (not only the final pose).
  python experiments/w11/p3/counter_diag.py --out <dir> --seeds 100 101 102 --stage C --mode front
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
from counter_skill import make_counter_pick_cls  # noqa: E402

STEP_BUDGET = 1500


def build(env, mode):
    from kinder_bilevel_planning.env_models.kinematic3d import prpl3d as pm
    base = pm.create_bilevel_planning_models(env.observation_space, env.action_space, num_objects=2)
    sk = {s.operator.name: s for s in base.skills}
    Pick = make_counter_pick_cls(sk["Pick"].controller.controller_cls, mode=mode)
    PlaceCls = sk["Place"].controller.controller_cls

    def place_cls(lo_hi):
        class PlaceSub(PlaceCls):
            def sample_parameters(self, x, rng):
                return np.array([rng.uniform(*lo_hi), rng.uniform(-0.1, 0.1)])
        return PlaceSub
    return base, Pick, place_cls


def collision_probe(inner, a) -> dict:
    """Evaluator diagnostic for a reverted step: re-apply the clipped tentative motion, list contacting bodies/links
    (robot arm + held object vs every collision body), then restore the exact pre-step configuration."""
    import pybullet as p
    from pybullet_helpers.geometry import SE2Pose
    cid = inner.physics_client_id
    b0 = inner.robot.get_base()
    j0 = list(inner._robot_arm.get_joint_positions()[:7])
    f0 = inner._robot_arm.get_finger_state()
    m = inner.config.max_action_mag
    ba = np.clip(a[:3], -m, m)
    jt = list(np.clip(np.asarray(j0) + np.clip(a[3:10], -m, m), inner._robot_arm.joint_lower_limits[:7],
                      inner._robot_arm.joint_upper_limits[:7]))
    inner._set_robot_and_held_object(b0 + SE2Pose(*map(float, ba)), jt, f0)
    p.performCollisionDetection(physicsClientId=cid)
    names = {inner._lab_id: "lab", **{v: k for k, v in inner._cubes.items()}}
    hits = []
    movers = [("arm", inner.robot.arm.robot_id)]
    if inner._grasped_object_id is not None:
        movers.append(("held", inner._grasped_object_id))
    for tag, body in movers:
        for b in inner._get_collision_object_ids():
            if b == body or (tag == "arm" and b == inner._grasped_object_id):
                continue
            for c in p.getClosestPoints(body, b, 0.0, physicsClientId=cid):
                hits.append(f"{tag}:link{c[3]}-{names.get(b, b)}:{c[8] * 1000:.1f}mm")
    inner._set_robot_and_held_object(b0, j0, f0)
    ee = inner.robot.arm.get_end_effector_pose().position
    return {"contacts": sorted(set(hits))[:6], "ee": [round(v, 3) for v in ee]}


def run_ctrl(env, inner, models, ctrl, params, tag, track, rec):
    """Execute one controller to termination in the REAL env. Returns exit status."""
    from bilevel_planning.trajectory_samplers.trajectory_sampler import TrajectorySamplingFailure
    obs = pa.obs_now(env)
    x = models.observation_to_state(obs)
    ctrl.reset(x, params)
    n, exit_ = 0, "budget"
    while n < STEP_BUDGET:
        if ctrl.terminated():
            exit_ = "terminated"
            break
        ph = getattr(ctrl, "phase", tag)
        try:
            a = ctrl.step()
        except TrajectorySamplingFailure as e:
            exit_ = f"sampling_failure: {e}"[:160]
            break
        sig = pa.robot_sig(inner)
        obs, _, _, _, _ = env.step(a)
        n += 1
        moved = float(np.max(np.abs(pa.robot_sig(inner) - sig)))
        key = f"{tag}:{ph}"
        rec["steps"][key] = rec["steps"].get(key, 0) + 1
        if float(np.max(np.abs(a[:-1]))) > 1e-4 and moved < 1e-7:
            rec["reverts"][key] = rec["reverts"].get(key, 0) + 1
            rec.setdefault("revert_detail", []).append({"phase": key, "step": n, **collision_probe(inner, a)})
        g = inner._grasped_object
        if g and (not rec["grasped_sequence"] or rec["grasped_sequence"][-1] != g):
            rec["grasped_sequence"].append(g)
        for c, p0 in track.items():
            dmm = 1000 * float(np.linalg.norm(np.subtract(pa.cube_pose(inner, c)[0], p0)))
            rec["max_nontarget_disp_mm"][c] = round(max(rec["max_nontarget_disp_mm"].get(c, 0.0), dmm), 2)
        if rec.get("frames") is not None and n % 3 == 0:
            rec["frames"].append(np.asarray(inner.render())[..., :3])
        x = models.observation_to_state(obs)
        ctrl.observe(x)
    rec[f"{tag}_exit"] = exit_
    rec[f"{tag}_log"] = getattr(ctrl, "log", None)
    return exit_


def attempt(src, dst, other, seed, stage, mode, out, slot=0.2, other_slot=0.22, frames=False):
    rec = {"source": src, "destination": dst, "other": other, "seed": seed, "stage": stage, "mode": mode,
           "slot_m": slot, "steps": {}, "reverts": {}, "grasped_sequence": [], "max_nontarget_disp_mm": {},
           "provenance": "privileged controller state; evaluator reads sim truth", "frames": [] if frames else None}
    env = pa.make_env(2)
    t0 = time.time()
    try:
        env.reset(seed=seed)
        inner = pa.inner_of(env)
        pa.set_cube(inner, "cube0", pa.setup_xyz(inner, src, slot))
        if pa.setup_xyz(inner, other, other_slot):
            pa.set_cube(inner, "cube1", pa.setup_xyz(inner, other, other_slot))
        rec["setup"] = {"cube0": pa.region_of(inner, "cube0"), "cube1": pa.region_of(inner, "cube1")}
        rec["cube0_start"] = [round(v, 3) for v in pa.cube_pose(inner, "cube0")[0]]
        track = {"cube1": pa.cube_pose(inner, "cube1")[0]}
        models, Pick, place_cls = build(env, mode)
        x = models.observation_to_state(pa.obs_now(env))
        robot, c0, lab = (x.get_object_from_name(k) for k in ("robot", "cube0", "prpl_lab"))
        rng = np.random.default_rng(seed)
        pick = Pick([robot, c0])
        params = pick.sample_parameters(x, rng)
        rec["pick_params"] = [round(float(v), 3) for v in params]
        ex = run_ctrl(env, inner, models, pick, params, "pick", track, rec)
        rec["held_after_pick"] = inner._grasped_object
        rec["target_z_after_pick"] = round(pa.cube_pose(inner, "cube0")[0][2], 3)
        rec["pick_ok"] = ex == "terminated" and inner._grasped_object == "cube0"
        if stage == "C" and rec["pick_ok"]:
            lo_hi = pa.LEFT_X if dst == "COUNTER_LEFT" else pa.RIGHT_X
            x = models.observation_to_state(pa.obs_now(env))
            place = place_cls(lo_hi)([robot, c0, lab])
            pp = place.sample_parameters(x, rng)
            rec["place_params"] = [round(float(v), 3) for v in pp]
            run_ctrl(env, inner, models, place, pp, "place", track, rec)
        rec["final_region"] = {c: pa.region_of(inner, c) for c in ("cube0", "cube1")}
        rec["hand_empty_end"] = inner._grasped_object is None
        nrev = sum(rec["reverts"].values())
        sel = rec["grasped_sequence"] == ["cube0"] and all(v < 5.0 for v in rec["max_nontarget_disp_mm"].values())
        rec["selective"] = sel
        rec["reverted_total"] = nrev
        if stage in ("A", "B"):
            rec["stage_ok"] = bool(rec["pick_ok"] and sel and nrev == 0)
        else:
            rec["full_move_strict"] = bool(rec["pick_ok"] and rec.get("place_exit") == "terminated" and
                                           rec["final_region"]["cube0"] == dst and sel and nrev == 0 and
                                           rec["hand_empty_end"])
    except BaseException as e:  # noqa: BLE001
        rec["exception"] = f"{type(e).__name__}: {e}"[:300]
        rec["traceback"] = traceback.format_exc()[-1200:]
    finally:
        rec["wall_s"] = round(time.time() - t0, 1)
        fr = rec.pop("frames", None)
        if fr:
            import imageio.v2 as imageio
            imageio.mimsave(out / f"{stage}_{src}_{dst}_{other}_s{seed}_{mode}.gif", [f[::2, ::2] for f in fr],
                            duration=0.08, loop=0)
        env.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--stage", default="B", choices=["A", "B", "C"])
    ap.add_argument("--mode", default="top", choices=["front", "top"])
    ap.add_argument("--cases", nargs="+", default=["COUNTER_LEFT:COUNTER_RIGHT:FLOOR"],
                    help="src:dst:other triples")
    ap.add_argument("--slot", type=float, default=0.2)
    ap.add_argument("--frames", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in a.cases:
        src, dst, other = case.split(":")
        for s in a.seeds:
            r = attempt(src, dst, other, s, a.stage, a.mode, a.out, slot=a.slot, frames=a.frames and s == a.seeds[0])
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("source", "destination", "other", "seed", "pick_params", "pick_exit",
                                                    "held_after_pick", "place_exit", "final_region", "reverts",
                                                    "grasped_sequence", "max_nontarget_disp_mm", "stage_ok",
                                                    "full_move_strict", "exception", "wall_s")}), flush=True)
            with open(a.out / "attempts.jsonl", "a") as f:
                f.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    main()
