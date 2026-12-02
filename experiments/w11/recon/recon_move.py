"""W11 reconstructed-planning vertical slice (stretch): ONE MOVE planned in a world built from the robot's own RGB-D.
Planner input (observation vector):
  robot fields      robot's own proprioception (whitelisted, as W09)
  cube poses        PERCEIVED: A4 background-depth clusters (multi-view fused) -> W09 fit_cube (top-face rectangle +
                    support-plane height) against DECLARED support planes (floor z = 0; shelf board tops)
  cube size, shelf  DECLARED priors (default Shelf3DEnvConfig = known object model + known fixture, as W09 D3a)
  target identity   by ROLE: "the cube resting on DESK_FLOOR" (no simulator ids); the other instance fills cube0
Execution: open loop in the true env; MC-v1 evaluator (truth) scores it. Compared with privileged planning on the
same seeds. Estimate-vs-truth errors are evaluator-only.
  python experiments/w11/recon/recon_move.py --out <dir> --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a4"))
from a4_harness import VIEW_POSES, Harness  # noqa: E402
from cube_tracker import P, backproject, detect_view, fuse  # noqa: E402

OFF = [6.0, 6.0, -3.0, 0.0, 0.0, 0.0, 1.0]


def perceive(h: Harness, bgs: dict) -> tuple[list, list]:
    views = h.views()
    dets = [d for v in views for d in detect_view(v, bgs[v["view"]], P)]
    inst = fuse(dets, P)
    vb = {v["view"]: v for v in views}
    out = []
    for it in inst:
        pts = np.concatenate([backproject(vb[d["view"]]["depth"], vb[d["view"]]["K"], vb[d["view"]]["T"])[d["_mask"]]
                              for d in it["dets"]])
        out.append({"xyz": it["xyz"], "pts": pts, "views": [d["view"] for d in it["dets"]]})
    return out, views


SHELF_FOOTPRINT_M = 0.5   # declared: shelf boards are candidate supports only within this xy radius of the shelf


def support_plane(h: Harness, xyz) -> tuple:
    """Declared support planes: floor z = 0 everywhere; shelf board tops only inside the shelf footprint (fixture prior).
    (Bug fixed 2026-12-02: the first version ignored xy and put a floor cube on the lowest board, +13.5 mm.)"""
    tops = [0.0]
    if np.hypot(xyz[0] - h.b.geom.shelf_xy[0], xyz[1] - h.b.geom.shelf_xy[1]) < SHELF_FOOTPRINT_M:
        tops += [float(z) for z in h.b.geom.board_top]
    z = max(t for t in tops if t <= xyz[2] + 0.005)
    return np.array([0.0, 0.0, 1.0]), -z


def fit(h: Harness, inst: dict) -> dict:
    from homeostasis.perception.scene import SceneParams, fit_cube
    n, d = support_plane(h, [float(np.median(inst["pts"][:, i])) for i in range(3)])
    pts = inst["pts"][inst["pts"][:, 2] > -d + 0.003]          # drop support-surface points
    return fit_cube(pts, (n, d), SceneParams())


def perceived_obs(env, obs: np.ndarray, fits: dict) -> np.ndarray:
    from homeostasis.perception.perceived_state import field_index
    idx = field_index(env.observation_space)
    out = np.array(obs, copy=True)
    for o, f in fits.items():
        for k, v in zip(("pose_x", "pose_y", "pose_z"), f["pose"]["position"]):
            out[idx[(o, k)]] = v
        for k, v in zip(("pose_qx", "pose_qy", "pose_qz", "pose_qw"), f["pose"]["quat_xyzw"]):
            out[idx[(o, k)]] = v
    return out


def run(seed: int, mode: str) -> dict:
    import shelfplus as sp
    from household.robot import move
    h = Harness(seed)
    h.guard.set_cube_poses("scenario_setup", {"cube0": OFF, "cube1": OFF}, tick=-1)
    bgs = {v["view"]: v["depth"] for v in h.views()}                     # declared empty-scene depth (calibration)
    h.place({"cube0": "L3", "cube1": "DESK_FLOOR"})
    rec = {"seed": seed, "mode": mode}
    inst, _ = perceive(h, bgs)
    obs = np.asarray(h.obs)
    from homeostasis.perception.perceived_state import field_index
    idx = field_index(h.env.observation_space)
    truth = {o: [float(obs[idx[(o, k)]]) for k in ("pose_x", "pose_y", "pose_z")] for o in ("cube0", "cube1")}
    plan_obs = obs
    if mode == "reconstructed":
        dfxy = np.array(h.b.desk_floor_xy, float)
        tgt = min(inst, key=lambda i: np.linalg.norm(i["xyz"][:2] - dfxy)) if inst else None
        if tgt is None or np.linalg.norm(tgt["xyz"][:2] - dfxy) > 0.3 or len(inst) != 2:
            rec.update(outcome="perception_failed", n_instances=len(inst))
            return rec
        other = [i for i in inst if i is not tgt][0]
        fits = {"cube1": fit(h, tgt), "cube0": fit(h, other)}
        plan_obs = perceived_obs(h.env, obs, fits)
        rec["estimate_error_mm"] = {o: (np.linalg.norm(np.array(fits[o]["pose"]["position"]) - np.array(truth[o])) * 1000).round(1).tolist()
                                    for o in fits}                      # evaluator-only
        rec["estimate_xyz_error_mm"] = {o: ((np.array(fits[o]["pose"]["position"]) - np.array(truth[o])) * 1000).round(1).tolist()
                                        for o in fits}
        rec["n_views"] = {"cube1": len(set(tgt["views"])), "cube0": len(set(other["views"]))}
    mon = sp.MultiObjectMonitor(h.env)
    from household.robot import StepCounter
    t0 = time.time()
    mrec, _, _ = move(h.env, plan_obs, {}, mon, h.counter if hasattr(h, "counter") else StepCounter(), "cube1", "L4",
                      seed, gdr=True)
    rec.update({k: mrec.get(k) for k in ("plan_found", "completion", "placement_success", "full_move_strict", "outcome",
                                          "plan_length", "exception")}, wall_s=round(time.time() - t0, 1))
    rec["final_cube1"] = h.b.placement_of("cube1")
    rec["final_cube0"] = h.b.placement_of("cube0")
    h.env.close()
    return rec


def _job(item):
    import traceback
    try:
        return run(*item)
    except BaseException as e:  # noqa: BLE001
        return {"seed": item[0], "mode": item[1], "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp
    items = [(s, mode) for s in [int(x) for x in a.seeds.split(",")] for mode in ("privileged", "reconstructed")]
    rows = []
    with mp.get_context("spawn").Pool(4, maxtasksperchild=1) as pool:      # one fresh process per run (as E0)
        for r in pool.imap(_job, items):
            rows.append(r)
            print(json.dumps(r, default=str), flush=True)
    (a.out / "recon_results.json").write_text(json.dumps({"views": [list(v) for v in VIEW_POSES], "rows": rows}, indent=1,
                                                         default=str))


if __name__ == "__main__":
    main()
