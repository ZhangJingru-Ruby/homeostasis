"""G1 T3: minimal human observation from K <= 3 fixed robot poses selected from G0 evidence.

Step 1 (per dev seed): run the frozen W09 D6r2 scan and log the ACHIEVED robot configuration at every view; compare it
        with the commanded pose_target(phase, k) used by the G1 controller.
Step 2 (per dev seed): calibration scenes in the real execution env (cube0 on L3 throughout):
          A  proxy@DESK,       cube1@DESK_FLOOR(a)
          B  proxy@SHELF_SIDE, cube1@L4
          C  proxy@AWAY,       cube1@DESK_FLOOR(b)
        every candidate pose of the 3 x 16 D6r2 grid is reached via env.step (no teleport) and rendered (base + wrist);
        evaluator segmentation pixel counts per body are logged.
Step 3: candidates = G0 views that saw the proxy at DESK (S1-5, S1-8 base; S1b-5..8, S2-5..7 wrist) + the 3 poses with
        the highest min-over-seeds pixels on {cube1@DESK_FLOOR(a), cube1@L4}; greedy selection of K <= 3 poses covering
        {proxy@DESK, cube1@DESK_FLOOR, cube1@L4} with >= tau px in ALL dev seeds. Coverage table for the selected set.
PRIVILEGED calibration (segmentation ids); output = evidence for the visibility_filtered observer, not perception.
  python experiments/w11/g1/obs_poses.py --out <G1>/obs_poses
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import household  # noqa: E402,F401  (sys.path for src + g0)

PHASES = ("S1", "S1b", "S2")
G0_DESK_VIEWS = [("S1", 5), ("S1", 8), ("S1b", 5), ("S1b", 6), ("S1b", 7), ("S1b", 8), ("S2", 5), ("S2", 6), ("S2", 7)]
SCENES = {"A": ("DESK", "DESK_FLOOR", "a"), "B": ("SHELF_SIDE", "L4", None), "C": ("AWAY", "DESK_FLOOR", "b")}


def d6r2_configs(seed: int) -> list[dict]:
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    from household.robot import pose_target, _wrap
    ad, kin = KinderEnvironmentAdapter("kinder/KinematicShelf3D-o2-v0"), PinnedRobotKinematics()
    ad.reset(seed)
    rows = []

    def on_view(v):
        s = v.proprioception
        ph = {"S1_base_sweep": "S1", "S1b_wrist_mid": "S1b", "S2_wrist_lookup": "S2"}[v.phase]
        cmd = pose_target(ph, v.checkpoint)
        ach = {"base": [s.base_x_m, s.base_y_m, s.base_yaw_rad], "arm": list(s.arm_joints_rad)}
        diff = max([abs(a - b) for a, b in zip(ach["base"][:2], cmd["base"][:2])]
                   + [abs(_wrap(ach["base"][2] - cmd["base"][2]))]
                   + [abs(_wrap(a - b)) for a, b in zip(ach["arm"], cmd["arm"])])
        rows.append({"view": v.index, "phase": ph, "checkpoint": v.checkpoint, "achieved": ach,
                     "max_abs_diff_vs_commanded": round(float(diff), 5)})
    run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    ad.close()
    kin.close()
    return rows


def calibrate(item: dict) -> dict:
    import shelfplus as sp
    from household.guard import StateWriteGuard
    from household.resident import HumanEmbodiment
    from household.robot import StepCounter, goto, pose_target
    from household.scene import SceneBinding, load_config
    import g07_proxy as gp
    seed, out = item["seed"], Path(item["out"])
    cfg = load_config()
    t0 = time.time()
    res = {"seed": seed, "d6r2": d6r2_configs(seed), "scenes": {}}
    for scene, (zone, placement, cand) in SCENES.items():
        c = json.loads(json.dumps(cfg))
        if cand:
            c["placements"]["desk_floor"] = cand
        env = sp.make_env(2, allow_state_access=True)
        env.reset(seed=seed)
        inner = sp.inner_env(env)
        guard, b = StateWriteGuard(inner), SceneBinding(c, inner)
        guard.set_cube_poses("scenario_setup", {"cube0": b.resting_pose("L3"), "cube1": b.resting_pose(placement)})
        emb = HumanEmbodiment(inner.physics_client_id, b.zones, 0.35, 1.0)
        emb.set_zone(zone)
        bodies = {"proxy": emb.body, **inner._cubes}
        cnt, rows = StepCounter(), []
        for ph in PHASES:
            for k in range(16):
                tg = pose_target(ph, k)
                t1 = time.time()
                _, rep = goto(env, cnt, tg["base"], tg["arm"])
                v = gp.render_views(inner, bodies)
                rows.append({"pose": [ph, k], "reached": rep["reached"], "steps": rep["steps"],
                             "pixels": {cam: v[cam]["pixels"] for cam in v}, "wall_s": round(time.time() - t1, 3)})
                if scene == "A" and (ph, k) in G0_DESK_VIEWS and seed == 0:
                    from PIL import Image
                    (out / "frames").mkdir(parents=True, exist_ok=True)
                    for cam in v:
                        Image.fromarray(np.asarray(v[cam]["rgb"])[..., :3]).save(
                            out / "frames" / f"seed{seed}_A_{ph}-{k}_{cam}.png")
        res["scenes"][scene] = {"zone": zone, "cube1": placement, "desk_floor": cand,
                                "placements_check": {o: b.placement_of(o) for o in ("cube0", "cube1")},
                                "terminated_steps": len(cnt.terminated_seen), "rows": rows}
        env.close()
    res["wall_clock_s"] = round(time.time() - t0, 2)
    return res


def px(row: dict, body: str) -> int:
    return max(d.get(body, 0) for d in row["pixels"].values())


def select(results: list[dict], tau: int, kmax: int = 3) -> dict:
    seeds = sorted(r["seed"] for r in results)
    by = {r["seed"]: r for r in results}

    def minpx(scene: str, body: str, pose) -> int:
        vals = []
        for s in seeds:
            row = next(x for x in by[s]["scenes"][scene]["rows"] if tuple(x["pose"]) == tuple(pose))
            vals.append(px(row, body))
        return min(vals)
    grid = [(ph, k) for ph in PHASES for k in range(16)]
    targets = {"proxy@DESK": ("A", "proxy"), "cube1@DESK_FLOOR": ("A", "cube1"), "cube1@L4": ("B", "cube1")}
    table = {p: {t: minpx(sc, body, p) for t, (sc, body) in targets.items()} for p in grid}
    obj_best = sorted(grid, key=lambda p: -min(table[p]["cube1@DESK_FLOOR"], table[p]["cube1@L4"])
                      - 0.001 * (table[p]["cube1@DESK_FLOOR"] + table[p]["cube1@L4"]))[:3]
    obj_best_each = [max(grid, key=lambda p: table[p][t]) for t in ("cube1@DESK_FLOOR", "cube1@L4")]
    cands = list(dict.fromkeys(G0_DESK_VIEWS + obj_best + obj_best_each))
    chosen, uncovered = [], set(targets)
    while uncovered and len(chosen) < kmax:
        best = max(cands, key=lambda p: (sum(table[p][t] >= tau for t in uncovered),
                                          sum(min(table[p][t], 5000) for t in uncovered)))
        gain = [t for t in uncovered if table[best][t] >= tau]
        if not gain:
            break
        chosen.append(best)
        uncovered -= set(gain)
        cands.remove(best)
    # coverage of the selected set (min over seeds, max over chosen poses and cameras)
    cov = {}
    checks = {"proxy@DESK": ("A", "proxy"), "proxy@SHELF_SIDE": ("B", "proxy"), "proxy@AWAY": ("C", "proxy"),
              "cube1@DESK_FLOOR(a)": ("A", "cube1"), "cube1@DESK_FLOOR(b)": ("C", "cube1"), "cube1@L4": ("B", "cube1"),
              "cube0@L3": ("A", "cube0")}
    for name, (sc, body) in checks.items():
        cov[name] = max(minpx(sc, body, p) for p in chosen) if chosen else 0
    away_any = max(px(row, "proxy") for r in results for row in r["scenes"]["C"]["rows"])
    shelf_side_any = max(minpx("B", "proxy", p) for p in grid)
    return {"tau_px": tau, "kmax": kmax, "candidates": [list(p) for p in cands + chosen],
            "chosen": [list(p) for p in chosen], "uncovered_targets": sorted(uncovered),
            "coverage_min_px_over_seeds": cov,
            "coverage_human": {"DESK": cov["proxy@DESK"] >= tau, "SHELF_SIDE": cov["proxy@SHELF_SIDE"] >= tau,
                               "AWAY": cov["proxy@AWAY"] >= tau},
            "coverage_objects": {"DESK_FLOOR": cov["cube1@DESK_FLOOR(a)"] >= tau, "L2": False,
                                 "L3": cov["cube0@L3"] >= tau, "L4": cov["cube1@L4"] >= tau},
            "away_max_px_any_pose_any_seed": away_any, "shelf_side_best_min_px_any_pose": shelf_side_any,
            "table_min_px": {f"{p[0]}-{p[1]}": table[p] for p in grid}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [{"seed": s, "out": str(a.out)} for s in a.seeds]
    with mp.get_context("spawn").Pool(len(items), maxtasksperchild=1) as pool:
        results = pool.map(calibrate, items)
    for r in results:
        (a.out / f"calibration_seed{r['seed']}.json").write_text(json.dumps(r))
    from household.scene import load_config
    sel = select(results, int(load_config()["observation"]["tau_px"]))
    sel["d6r2_max_abs_diff_vs_commanded"] = max(v["max_abs_diff_vs_commanded"] for r in results for v in r["d6r2"])
    sel["unreached_poses"] = sum(1 for r in results for s in r["scenes"].values() for x in s["rows"] if not x["reached"])
    sel["placements_check"] = {r["seed"]: {k: s["placements_check"] for k, s in r["scenes"].items()} for r in results}
    sel["per_pose_wall_s_median"] = float(np.median([x["wall_s"] for r in results for s in r["scenes"].values()
                                                     for x in s["rows"]]))
    (a.out / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps({k: v for k, v in sel.items() if k != "table_min_px"}, indent=1))


if __name__ == "__main__":
    main()
