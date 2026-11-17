"""W09 P2a blind-ring diagnosis + scan-protocol selection (spec 2026-11-17 p2a-blindring, Part A).

ORACLE use is confined to this evaluator script: relocating/placing the cube body
to obtain cube-free depth and validation renders, segmentation, shelf link labels,
and the env's own collision test for the feasible spawn mask. The protocol under
test runs through estimator-facing ``perception.scan``; the visibility geometry
(``perception.coverage``) only consumes cube-free depth + camera model + boxes
drawn from the task-level prior (spawn bounds, cube size).

Stages (from code/homeostasis):
  .venv/bin/python experiments/w09/p2a_blindring.py library  --out <P2a/blindring>
  .venv/bin/python experiments/w09/p2a_blindring.py select   --out <P2a/blindring>
  .venv/bin/python experiments/w09/p2a_blindring.py validate --out <P2a/blindring>
  .venv/bin/python experiments/w09/p2a_blindring.py viz      --out <P2a/blindring>
  .venv/bin/python experiments/w09/p1_scan_fusion.py --protocol W09-P2-D6r2 --out <P2a/blindring>/acceptance_D6r2
  .venv/bin/python experiments/w09/p2a_blindring.py finalize --out <P2a/blindring> [--p1-repro <dir>]

View library: dev seed 0 env, cube moved out of the scene; for every wrist raise
level j in 0..8 (x0.15 rad, real env.step) the base yaw is swept over the pi/16
grid (32 poses, real env.step). Every candidate protocol's captures are a subset
of these (wrist level, yaw index) poses, so candidates are scored from one library;
the chosen protocol is then re-run for real (validate stage, acceptance run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import numpy as np

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
DEV_SEEDS = (0, 1, 2)
CUBE_HALF = (0.05, 0.025, 0.025)  # Shelf3DEnvConfig.block_half_extents (task prior)
CUBE_Z = 0.025  # sampler z = block_half_extents[2]
SPAWN_LO, SPAWN_HI, GRID_STEP = -1.0, 1.0, 0.05  # Shelf3DEnvConfig x/y bounds (task prior)
YAWS = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)
N_WRIST, N_YAW = 9, 32  # wrist raise levels 0..8 (x0.15 rad); yaw grid pi/16
YAW_STEP = math.pi / 16
AWAY = (50.0, 50.0, -10.0)
CAMS = ("base", "wrist")
WRIST_MIN_RANGE_M = 0.25
VAL_PER_VIEW = 4

# ---- Predeclared selection rule (spec A3; fixed before any candidate was scored) ----
PX_THRESH = 200
FRAC_REQ = 0.99
SELECTION_RULE_V1 = (
    "feasible: frac(feasible (cell,yaw) pairs with best-view visible cube px >= 200) >= 0.99 AND "
    "S2 layer-1 shelf entries >= 3 AND S2 max layer-1 px >= P1's. Among feasible: min env steps; "
    "ties: (1) P1 unchanged if feasible, (2) keep P1 checkpoint counts (all sweeps k=16), "
    "(3) max p5 best-view cube px, (4) fewer captured views, (5) smaller wrist pre-raise. "
    "If none feasible: report Pareto front (env steps, views, frac>=200, p5) and stop.")
# v2 (main thread, 2026-11-17, revised AFTER seeing v1 scores -- disclosed in REPORT):
# v1's aggregate 99% let a candidate with a contiguous 0-px blind patch (r ~0.3 m,
# incl. yaw 0 = the only Shelf3D spawn yaw) win. v2 is worst-case and adds one
# redundant view against single-view detector misses.
SELECTION_RULE_V2 = (
    "feasible: EVERY feasible (cell,yaw) pair is seen with >= 200 visible cube px in >= 2 views "
    "AND S2 layer-1 shelf entries >= 3 AND S2 max layer-1 px >= P1's. Among feasible: min views "
    "(detector calls), then min env steps, then max min second-best-view px, then name.")
SELECTION_RULE = SELECTION_RULE_V2


def candidates():
    from homeostasis.perception.scan import ScanProtocol, full_sweep, make_protocol
    out = [("a_P1", ScanProtocol())]
    for j in range(0, 8):
        for k in (8, 16, 32):
            if j == 0 and k == 16:
                continue  # identical to a_P1
            out.append((f"b_pre{j}_k{k}", make_protocol(
                f"b_pre{j}_k{k}", (full_sweep("S1_base_sweep", j, k),
                                   full_sweep("S2_wrist_lookup", 8 - j, 16)))))
    for j in range(1, 8):
        for k in (8, 16, 32):
            out.append((f"c_mid{j}_k{k}", make_protocol(
                f"c_mid{j}_k{k}", (full_sweep("S1_base_sweep", 0, 16),
                                   full_sweep("S1b_wrist_mid", j, k),
                                   full_sweep("S2_wrist_lookup", 8 - j, 16)))))
    return out


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def spawn_pairs():
    from homeostasis.perception.coverage import spawn_grid
    g = spawn_grid(SPAWN_LO, SPAWN_HI, GRID_STEP)
    xy = np.repeat(g, len(YAWS), axis=0)
    yaw = np.tile(np.array(YAWS), len(g))
    centers = np.column_stack([xy, np.full(len(xy), CUBE_Z)])
    return g, centers, yaw


def yaw_quat(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def place(inner, cube, pos, yaw=0.0):
    from pybullet_helpers.geometry import Pose, set_pose
    set_pose(cube, Pose(tuple(map(float, pos)), yaw_quat(yaw)), inner.physics_client_id)


def lib_index(view: dict) -> tuple[int, int]:
    yi = view["yaw_cmd_rad"] / YAW_STEP
    assert abs(yi - round(yi)) < 1e-6, view
    return view["wrist_raise_steps"], int(round(yi)) % N_YAW


# ------------------------------------------------------------------ library stage
def feasibility_worker() -> dict:
    """Spawn feasibility exactly as sample_collision_free_object_poses: cube at
    (x, y, half_z) must not collide with robot.base (home pose, after reset)."""
    from pybullet_helpers.inverse_kinematics import check_body_collisions
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    _, centers, yaw = spawn_pairs()
    ad = KinderEnvironmentAdapter(ENV_ID)
    ad.reset(0)
    inner = ad.env.unwrapped._object_centric_env
    cube, base, arm = inner._cubes["cube0"], inner.robot.base.robot_id, inner.robot.arm.robot_id
    client = inner.physics_client_id
    feas = np.zeros(len(centers), bool)
    arm_hit = np.zeros(len(centers), bool)
    for i, (c, y) in enumerate(zip(centers, yaw)):
        place(inner, cube, c, y)
        feas[i] = not check_body_collisions(cube, base, client)
        arm_hit[i] = check_body_collisions(cube, arm, client)
    ad.close()
    return {"feasible": feas, "arm_overlap": arm_hit}


def library_worker(j: int, feasible: np.ndarray) -> dict:
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import (
        acquire_rgbd_frames, evaluator_segmentation, robot_self_mask)
    from homeostasis.perception.coverage import (
        FloorGrid, box_visible_pixels, camera_ray_dirs, frame_floor_cells)
    from homeostasis.perception.scan import ScanProtocol, valid_mask
    from p1_scan_fusion import Oracle

    t0 = time.time()
    _, centers, yaw = spawn_pairs()
    P = ScanProtocol()
    grid = FloorGrid()
    rng = np.random.default_rng(100 + j)
    ad, kin = KinderEnvironmentAdapter(ENV_ID), PinnedRobotKinematics()
    ad.reset(0)
    oracle = Oracle(ad)
    inner, cube = oracle.inner, oracle.cube
    place(inner, cube, AWAY)
    shape = ad.env.action_space.shape

    def step(index, value):
        a = np.zeros(shape, np.float32)
        a[index] = value
        ad.step_robot(a)

    for _ in range(j):
        step(-8 + P.wrist_joint_index, P.wrist_raise_step_rad)
    n = len(centers)
    vis = np.zeros((N_YAW, 2, n), np.int32)
    vis_wrist_ge025 = np.zeros((N_YAW, n), np.int32)
    floor = np.zeros((N_YAW, 2, grid.n, grid.n), bool)
    shelf = np.zeros((N_YAW, 2, 3), np.int64)  # shelf_px, shelf_layer1_px, robot_px
    pose = np.zeros((N_YAW, 2), np.float64)  # achieved base yaw, wrist joint
    cam_T = np.zeros((N_YAW, 2, 4, 4))
    val = []
    for yi in range(N_YAW):
        st = ad.robot_state
        pose[yi] = (st.base_yaw_rad, st.arm_joints_rad[P.wrist_joint_index])
        frames = acquire_rgbd_frames(ad, kin)
        for ci, cam in enumerate(CAMS):
            f = frames[cam]
            cam_T[yi, ci] = f.cam_to_world
            sm = robot_self_mask(kin, st, f)
            floor[yi, ci] = frame_floor_cells(f, valid_mask(f, sm), grid)
            rd = camera_ray_dirs(f.intrinsics, f.cam_to_world, *f.depth_m.shape)
            vis[yi, ci] = box_visible_pixels(f.depth_m, f.intrinsics, f.cam_to_world, centers, yaw,
                                             CUBE_HALF, ray_dirs=rd)
            if cam == "wrist":
                vis_wrist_ge025[yi] = box_visible_pixels(
                    f.depth_m, f.intrinsics, f.cam_to_world, centers, yaw, CUBE_HALF,
                    ray_dirs=rd, min_depth_m=WRIST_MIN_RANGE_M)
            lab, link = oracle.labels(evaluator_segmentation(ad, cam))
            shelf[yi, ci] = ((lab == 2).sum(), ((lab == 2) & (link == 1)).sum(), (lab == 3).sum())
            # per-view raycaster validation: place the cube at a few hypotheses, render oracle seg
            pos = np.nonzero((vis[yi, ci] > 0) & feasible)[0]
            for i in (rng.choice(pos, min(VAL_PER_VIEW, len(pos)), replace=False) if len(pos) else []):
                place(inner, cube, centers[i], yaw[i])
                lab_c, _ = oracle.labels(evaluator_segmentation(ad, cam))
                val.append((j, yi, ci, int(i), int(vis[yi, ci, i]), int((lab_c == 1).sum())))
            place(inner, cube, AWAY)
        step(2, YAW_STEP)
    ad.close()
    kin.close()
    return {"j": j, "vis": vis, "vis_wrist_ge025": vis_wrist_ge025,
            "floor_bits": np.packbits(floor.reshape(N_YAW, 2, -1), axis=-1), "shelf": shelf,
            "pose": pose, "cam_T": cam_T, "val": np.array(val, np.int64), "elapsed_s": time.time() - t0}


def stage_library(out: Path) -> None:
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(10) as pool:
        fz = pool.apply(feasibility_worker)
        res = pool.starmap(library_worker, [(j, fz["feasible"]) for j in range(N_WRIST)])
    res.sort(key=lambda r: r["j"])
    np.savez_compressed(
        data / "library.npz", feasible=fz["feasible"], arm_overlap=fz["arm_overlap"],
        vis=np.stack([r["vis"] for r in res]), vis_wrist_ge025=np.stack([r["vis_wrist_ge025"] for r in res]),
        floor_bits=np.stack([r["floor_bits"] for r in res]), shelf=np.stack([r["shelf"] for r in res]),
        pose=np.stack([r["pose"] for r in res]), cam_T=np.stack([r["cam_T"] for r in res]),
        val=np.concatenate([r["val"] for r in res]))
    print(json.dumps({"elapsed_s": [round(r["elapsed_s"], 1) for r in res],
                      "feasible_pairs": int(fz["feasible"].sum()),
                      "arm_overlap_pairs": int(fz["arm_overlap"].sum())}))


# ------------------------------------------------------------------ select stage
def load_library(out: Path) -> dict:
    from homeostasis.perception.coverage import FloorGrid
    z = np.load(out / "data" / "library.npz")
    lib = {k: z[k] for k in z.files}
    n = FloorGrid().n
    lib["floor"] = np.unpackbits(lib["floor_bits"], axis=-1, count=n * n).reshape(
        N_WRIST, N_YAW, 2, n, n).astype(bool)
    return lib


def protocol_views(proto) -> list[dict]:
    from homeostasis.perception.scan import planned_views
    return [dict(v, lib=lib_index(v)) for v in planned_views(proto)]


def score(proto, lib: dict) -> dict:
    from homeostasis.perception.coverage import FloorGrid
    from homeostasis.perception.scan import planned_env_steps
    feas = lib["feasible"]
    views = protocol_views(proto)
    stack = np.stack([lib["vis"][v["lib"][0], v["lib"][1], ci] for v in views for ci in range(2)])
    best = stack.max(0)
    arg = stack.argmax(0)
    second = np.sort(stack, 0)[-2]
    n_ge = (stack >= PX_THRESH).sum(0)
    b = best[feas]
    yaw0 = np.tile(np.arange(len(YAWS)) == 0, len(feas) // len(YAWS))
    s2 = [lib["shelf"][v["lib"][0], v["lib"][1], ci] for v in views if v["phase"] == "S2_wrist_lookup"
          for ci in range(2)]
    grid = FloorGrid()
    X, Y = grid.centers()
    sq = (np.abs(X) <= SPAWN_HI) & (np.abs(Y) <= SPAWN_HI)
    floor = np.zeros_like(sq)
    for v in views:
        floor |= lib["floor"][v["lib"][0], v["lib"][1]].any(0)
    return {
        "name": proto.name, "env_steps": planned_env_steps(proto), "views": len(views),
        "frac_ge200": float((b >= PX_THRESH).mean()), "n_fail": int((b < PX_THRESH).sum()),
        "frac_ge200_yaw0": float((best[feas & yaw0] >= PX_THRESH).mean()),
        "min_px": int(b.min()), "p1_px": float(np.percentile(b, 1)), "p5_px": float(np.percentile(b, 5)),
        "median_px": float(np.median(b)),
        "min_px_yaw0": int(best[feas & yaw0].min()),
        "n_fail_2views": int((n_ge[feas] < 2).sum()),
        "n_fail_2views_yaw0": int((n_ge[feas & yaw0] < 2).sum()),
        "min2_px": int(second[feas].min()), "min2_px_yaw0": int(second[feas & yaw0].min()),
        "S2_layer1_entries": int(sum(s[1] > 0 for s in s2)), "S2_max_layer1_px": int(max(s[1] for s in s2)),
        "floor_spawn_square_frac": float(floor[sq].mean()),
        "_best": best, "_arg": arg, "_floor": floor, "_views": views,
    }


def select(scores: list[dict]) -> tuple[str | None, list[dict]]:
    p1 = next(s for s in scores if s["name"] == "W09-P1-D6r")
    for s in scores:
        s["shelf_ok"] = (s["S2_layer1_entries"] >= 3) and (s["S2_max_layer1_px"] >= p1["S2_max_layer1_px"])
        s["passes"] = s["shelf_ok"] and s["frac_ge200"] >= FRAC_REQ
    ok = [s for s in scores if s["passes"]]
    if not ok:
        return None, ok
    m = min(s["env_steps"] for s in ok)
    tied = [s for s in ok if s["env_steps"] == m]

    def key(s):
        k16 = all(v == 16 for v in s["_ks"])
        return (s["name"] != "W09-P1-D6r", not k16, -s["p5_px"], s["views"], s["_pre"])
    tied.sort(key=key)
    return tied[0]["name"], tied


def select_v2(scores: list[dict]) -> tuple[str | None, list[dict]]:
    """Rule v2 (SELECTION_RULE_V2). Call after select() (which sets shelf_ok)."""
    for s in scores:
        s["passes_v2"] = s["shelf_ok"] and s["n_fail_2views"] == 0
    ok = sorted((s for s in scores if s["passes_v2"]),
                key=lambda s: (s["views"], s["env_steps"], -s["min2_px"], s["name"]))
    if not ok:
        return None, ok
    return ok[0]["name"], [s for s in ok if (s["views"], s["env_steps"]) == (ok[0]["views"], ok[0]["env_steps"])]


def pareto(scores: list[dict]) -> list[str]:
    """Non-dominated on (env_steps min, views min, frac_ge200 max, p5_px max)."""
    def dom(a, b):
        ge = (a["env_steps"] <= b["env_steps"] and a["views"] <= b["views"]
              and a["frac_ge200"] >= b["frac_ge200"] and a["p5_px"] >= b["p5_px"])
        gt = (a["env_steps"] < b["env_steps"] or a["views"] < b["views"]
              or a["frac_ge200"] > b["frac_ge200"] or a["p5_px"] > b["p5_px"])
        return ge and gt
    return [s["name"] for s in scores if not any(dom(o, s) for o in scores)]


def diagnose(p1: dict, lib: dict, grid_xy: np.ndarray) -> dict:
    """Where do P1's failing (cell, yaw) pairs sit? radius, azimuth phase vs S1 checkpoints,
    which phase/camera gives the best view."""
    feas = lib["feasible"]
    best = p1["_best"]
    xy = np.repeat(grid_xy, len(YAWS), axis=0)
    r = np.hypot(xy[:, 0], xy[:, 1])
    az = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360
    fail = feas & (best < PX_THRESH)
    bins = np.arange(0.2, 1.5, 0.1)
    by_r = []
    for lo in bins:
        sel = feas & (r >= lo) & (r < lo + 0.1)
        if sel.sum():
            by_r.append({"r_lo": round(float(lo), 2), "pairs": int(sel.sum()),
                         "fail_frac": float(fail[sel].mean()),
                         "median_best_px": float(np.median(best[sel]))})
    phase = az % 22.5  # S1 checkpoint spacing; base cam optical axis at 0 phase
    views = p1["_views"]
    src = np.array([f"{views[a // 2]['phase']}/{CAMS[a % 2]}" for a in p1["_arg"]])
    srcs = {k: int(((src == k) & feas).sum()) for k in np.unique(src[feas])}
    return {"fail_pairs": int(fail.sum()), "fail_by_radius": by_r,
            "fail_r_min": float(r[fail].min()) if fail.any() else None,
            "fail_r_max": float(r[fail].max()) if fail.any() else None,
            "fail_azimuth_phase_hist_deg": np.histogram(phase[fail], bins=np.arange(0, 22.6, 2.5))[0].tolist(),
            "all_azimuth_phase_hist_deg": np.histogram(phase[feas], bins=np.arange(0, 22.6, 2.5))[0].tolist(),
            "fail_by_yaw": {f"{y:.3f}": int((fail & (np.tile(np.arange(4), len(feas) // 4) == i)).sum())
                            for i, y in enumerate(YAWS)},
            "best_view_source_counts": srcs}


def floor_breakdown(proto, lib: dict) -> dict:
    """Radial floor coverage (2 cm cells, 0.2 m annuli 0-3.5 m) by phase x camera."""
    from homeostasis.perception.coverage import FloorGrid, radial_profile
    grid = FloorGrid()
    groups = {}
    for v in protocol_views(proto):
        for ci, cam in enumerate(CAMS):
            key = f"{v['phase']}/{cam}"
            g = groups.setdefault(key, np.zeros((grid.n, grid.n), bool))
            g |= lib["floor"][v["lib"][0], v["lib"][1], ci]
    union = np.zeros((grid.n, grid.n), bool)
    for g in groups.values():
        union |= g
    X, Y = grid.centers()
    sq = (np.abs(X) <= SPAWN_HI) & (np.abs(Y) <= SPAWN_HI)
    prof = {k: radial_profile(g, grid) for k, g in groups.items()}
    prof["union"] = radial_profile(union, grid)
    return {"radial": prof, "spawn_square": {k: float(g[sq].mean()) for k, g in groups.items()}
            | {"union": float(union[sq].mean())}, "_groups": groups}


def reproduce_adhoc(out: Path) -> dict:
    """Try to reproduce the ad hoc session figure (80% of spawn square; 27%/44% at
    r 1.4-1.6/1.6-1.8 m) from the stored P1 seed-0 fused map."""
    from homeostasis.perception.coverage import FloorGrid, radial_profile
    p1 = out.parents[1] / "P1" / "data" / "seed0" / "fused_map.npz"
    pts = np.load(p1)["points"]
    res = {}
    for cell in (0.02, 0.05, 0.10):
        g = FloorGrid(cell_m=cell)
        obs = g.cells_hit(pts)
        X, Y = g.centers()
        sq = (np.abs(X) <= 1) & (np.abs(Y) <= 1)
        prof = {p["r_lo"]: p["observed_frac"] for p in radial_profile(obs, g)}
        res[f"cell_{cell}"] = {"spawn_square": float(obs[sq].mean()), "r1.4-1.6": prof[1.4],
                               "r1.6-1.8": prof[1.6], "r1.2-1.4": prof[1.2]}
    return res


def stage_select(out: Path) -> None:
    lib = load_library(out)
    grid_xy, _, _ = spawn_pairs()
    scores = []
    for name, proto in candidates():
        s = score(proto, lib)
        s["_ks"] = [sw.checkpoints for sw in proto.sweep_plan()]
        s["_pre"] = proto.sweep_plan()[0].wrist_raise_steps
        s["family"] = name.split("_")[0]
        scores.append(s)
    chosen_v1, tied_v1 = select(scores)
    chosen, tied = select_v2(scores)
    p1 = scores[0]
    # base camera identical across wrist levels? (sanity for the library construction)
    base_same = bool(all(np.array_equal(lib["vis"][0, :, 0], lib["vis"][j, :, 0]) for j in range(N_WRIST)))
    v = lib["val"]
    rel = np.abs(v[:, 4] - v[:, 5]) / np.maximum(v[:, 5], 1)
    res = {
        "selection_rule": SELECTION_RULE, "chosen": chosen,
        "tied_at_min_views_steps": [s["name"] for s in tied],
        "selection_rule_v1_superseded": SELECTION_RULE_V1, "chosen_v1": chosen_v1,
        "tied_v1_at_min_steps": [s["name"] for s in tied_v1],
        "pareto_front": pareto(scores),
        "candidates": [{k: x for k, x in s.items() if not k.startswith("_")} for s in scores],
        "feasible_pairs": int(lib["feasible"].sum()), "total_pairs": int(lib["feasible"].size),
        "feasible_pairs_yaw0": int(lib["feasible"][::4].sum()),
        "arm_overlap_pairs_among_feasible": int((lib["arm_overlap"] & lib["feasible"]).sum()),
        "library_base_cam_identical_across_wrist_levels": base_same,
        "library_wrist_level_achieved_joint_rad": lib["pose"][:, 0, 1].tolist(),
        "perview_raycast_validation": {
            "n": int(len(v)), "median_abs_px": float(np.median(np.abs(v[:, 4] - v[:, 5]))),
            "p95_abs_px": float(np.percentile(np.abs(v[:, 4] - v[:, 5]), 95)),
            "median_rel": float(np.median(rel)), "p95_rel": float(np.percentile(rel, 95)),
            "max_abs_px": int(np.abs(v[:, 4] - v[:, 5]).max()),
            "thresh200_agreement": float(((v[:, 4] >= PX_THRESH) == (v[:, 5] >= PX_THRESH)).mean()),
            "by_cam": {cam: {"n": int((v[:, 2] == ci).sum()),
                             "median_rel": float(np.median(rel[v[:, 2] == ci]))}
                       for ci, cam in enumerate(CAMS)}},
        "diagnosis_P1": diagnose(p1, lib, grid_xy),
        "adhoc_reproduction_P1_seed0_fused_map": reproduce_adhoc(out),
    }
    fb = {"W09-P1-D6r": floor_breakdown(candidates()[0][1], lib)}
    if chosen:
        cp = dict(candidates())[chosen] if chosen in dict(candidates()) else None
        cp = cp or next(p for n, p in candidates() if p.name == chosen)
        res["diagnosis_chosen"] = diagnose(next(s for s in scores if s["name"] == chosen), lib, grid_xy)
        fb[chosen] = floor_breakdown(cp, lib)
    if chosen_v1:
        res["diagnosis_v1_chosen"] = diagnose(next(s for s in scores if s["name"] == chosen_v1), lib, grid_xy)
    res["floor_coverage"] = {k: {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
                             for k, d in fb.items()}
    (out / "data").mkdir(exist_ok=True)
    np.savez_compressed(out / "data" / "best_px.npz", names=np.array([s["name"] for s in scores]),
                        best=np.stack([s["_best"] for s in scores]),
                        arg=np.stack([s["_arg"] for s in scores]), feasible=lib["feasible"])
    (out / "select.json").write_text(json.dumps(res, indent=1))
    keys = ("name", "env_steps", "views", "frac_ge200", "frac_ge200_yaw0", "n_fail", "min_px", "p5_px",
            "median_px", "min_px_yaw0", "n_fail_2views", "min2_px", "S2_layer1_entries",
            "S2_max_layer1_px", "floor_spawn_square_frac", "passes", "passes_v2")
    for s in scores:
        print({k: (round(s[k], 4) if isinstance(s[k], float) else s[k]) for k in keys})
    print("chosen (v2):", chosen, "tied:", res["tied_at_min_views_steps"])
    print("chosen (v1, superseded):", chosen_v1)
    print("pareto:", res["pareto_front"])


# ------------------------------------------------------------------ validate stage
def validate_worker(out: Path, cand_name: str, run_name: str, seed: int) -> dict:
    """One real run of a protocol (run_name in scan.PROTOCOLS, scored in the library
    as cand_name) on a dev seed. At every view (evaluator side): oracle cube px of the
    TRUE cube; cube moved away -> cube-free depth -> analytic px (true cube + sampled
    pairs); sampled pairs placed and rendered (oracle seg) at their library best view;
    on seed 0 every failing pair (< 200 px) is rendered at EVERY view."""
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import acquire_rgbd_frames, evaluator_segmentation
    from homeostasis.perception.coverage import box_visible_pixels, camera_ray_dirs
    from homeostasis.perception.scan import PROTOCOLS, run_active_scan
    from p1_scan_fusion import Oracle
    from pybullet_helpers.geometry import get_pose
    from PIL import Image

    assert seed in DEV_SEEDS
    lib = load_library(out)
    bp = np.load(out / "data" / "best_px.npz")
    names = list(bp["names"])
    _, centers, yaw = spawn_pairs()
    feas = lib["feasible"]
    cands = dict(candidates())
    proto = PROTOCOLS[run_name]
    lib_proto = cands.get(cand_name) or next(p for p in cands.values() if p.name == cand_name)
    assert proto.sweep_plan() == lib_proto.sweep_plan(), (run_name, cand_name)
    pv = protocol_views(proto)
    best_lib, arg_lib = bp["best"][names.index(lib_proto.name)], bp["arg"][names.index(lib_proto.name)]
    rng = np.random.default_rng(1000 + seed)
    fidx = np.nonzero(feas)[0]
    near = fidx[(best_lib[fidx] >= 100) & (best_lib[fidx] <= 400)]
    failing = fidx[best_lib[fidx] < PX_THRESH] if seed == 0 else np.zeros(0, int)
    sample = np.unique(np.concatenate([rng.choice(fidx, 40, replace=False),
                                       rng.choice(near, min(20, len(near)), replace=False), failing]))
    want = {}
    for i in sample:
        if i in failing:
            continue
        want.setdefault((int(arg_lib[i]) // 2, int(arg_lib[i]) % 2), []).append(int(i))
    kin = PinnedRobotKinematics()
    ad = KinderEnvironmentAdapter(ENV_ID)
    ad.reset(seed)
    oracle = Oracle(ad)
    inner, cube = oracle.inner, oracle.cube
    tp = get_pose(cube, inner.physics_client_id)
    true_c = np.array([tp.position])
    true_yaw = 2 * math.atan2(tp.orientation[2], tp.orientation[3])
    per_view, inrun, oracle_px, fail_oracle, gif = [], {}, {}, {int(i): 0 for i in failing}, []

    def on_view(view):
        assert (view.phase, view.checkpoint) == (pv[view.index]["phase"], pv[view.index]["checkpoint"])
        segs = {cam: oracle.labels(evaluator_segmentation(ad, cam))[0] for cam in CAMS}
        place(inner, cube, AWAY)
        frames = acquire_rgbd_frames(ad, kin)
        for ci, cam in enumerate(CAMS):
            f = frames[cam]
            rd = camera_ray_dirs(f.intrinsics, f.cam_to_world, *f.depth_m.shape)
            a_true = int(box_visible_pixels(f.depth_m, f.intrinsics, f.cam_to_world, true_c,
                                            [true_yaw], CUBE_HALF, ray_dirs=rd)[0])
            per_view.append((view.index, ci, int((segs[cam] == 1).sum()), a_true))
            inrun[(view.index, ci)] = box_visible_pixels(
                f.depth_m, f.intrinsics, f.cam_to_world, centers[sample], yaw[sample], CUBE_HALF,
                ray_dirs=rd)
            for i in want.get((view.index, ci), []):
                place(inner, cube, centers[i], yaw[i])
                oracle_px[i] = int((oracle.labels(evaluator_segmentation(ad, cam))[0] == 1).sum())
            for i in failing:
                place(inner, cube, centers[i], yaw[i])
                n = int((oracle.labels(evaluator_segmentation(ad, cam))[0] == 1).sum())
                fail_oracle[int(i)] = max(fail_oracle[int(i)], n)
            place(inner, cube, AWAY)
        place(inner, cube, tp.position, true_yaw)
        if seed == 0 and run_name != "W09-P1-D6r":
            im = np.concatenate([view.frames["base"].rgb, view.frames["wrist"].rgb], axis=1)
            gif.append((view.phase, view.checkpoint, np.asarray(Image.fromarray(im).resize((640, 180)))))

    t0 = time.time()
    bundle = run_active_scan(ad, kin, proto, on_view=on_view)
    ad.close()
    kin.close()
    pv_arr = np.array(per_view)
    inrun_best = np.max(np.stack([inrun[k] for k in sorted(inrun)]), axis=0)
    rend = np.array([i not in failing for i in sample])
    orc = np.array([oracle_px.get(int(i), fail_oracle.get(int(i), -1)) for i in sample])
    lb = best_lib[sample]
    r_, o_ = lb[rend], orc[rend]
    fo = np.array([fail_oracle[int(i)] for i in failing])
    return {
        "protocol": run_name, "library_candidate": cand_name, "seed": seed, "controls": bundle.controls,
        "true_cube": {"center": list(tp.position), "yaw": true_yaw,
                      "oracle_best_px": int(pv_arr[:, 2].max()), "analytic_best_px": int(pv_arr[:, 3].max()),
                      "oracle_best_view": [int(x) for x in pv_arr[pv_arr[:, 2].argmax(), :2]],
                      "analytic_best_view": [int(x) for x in pv_arr[pv_arr[:, 3].argmax(), :2]],
                      "views_with_px_oracle": int((pv_arr[:, 2] > 0).sum()),
                      "views_with_px_analytic": int((pv_arr[:, 3] > 0).sum()),
                      "perview_abs_diff_max": int(np.abs(pv_arr[:, 2] - pv_arr[:, 3]).max())},
        "sampled_pairs_best_view": {
            "n": int(rend.sum()),
            "median_rel": float(np.median(np.abs(r_ - o_) / np.maximum(o_, 1))),
            "p95_rel": float(np.percentile(np.abs(r_ - o_) / np.maximum(o_, 1), 95)),
            "max_abs_px": int(np.abs(r_ - o_).max()),
            "thresh200_agreement": float(((r_ >= PX_THRESH) == (o_ >= PX_THRESH)).mean()),
            "inrun_vs_library_best_max_abs_px": int(np.abs(inrun_best - lb).max())},
        "failing_pairs_all_views": ({
            "n": int(len(failing)), "library_max_px": int(best_lib[failing].max()),
            "oracle_max_over_all_views_px": int(fo.max()),
            "oracle_ge200": int((fo >= PX_THRESH).sum()),
            "oracle_zero": int((fo == 0).sum()), "library_zero": int((best_lib[failing] == 0).sum())}
            if len(failing) else None),
        "elapsed_s": round(time.time() - t0, 1),
        "_pairs": np.column_stack([sample, lb, orc, inrun_best]).tolist(), "_per_view": pv_arr.tolist(),
        "_gif": gif}


def stage_validate(out: Path, chosen: str) -> None:
    """Real protocol runs on dev seeds 0-2 (P1 and chosen), in parallel."""
    from homeostasis.perception.scan import PROTOCOLS
    run_chosen = next(n for n, p in PROTOCOLS.items()
                      if n != "W09-P1-D6r" and p.sweep_plan() == dict(candidates())[chosen].sweep_plan())
    jobs = [(out, "a_P1", "W09-P1-D6r", s) for s in DEV_SEEDS] + \
           [(out, chosen, run_chosen, s) for s in DEV_SEEDS]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        results = pool.starmap(validate_worker, jobs)
    gif = [g for r in results for g in r.pop("_gif")]
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}), flush=True)
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "validate_detail.json").write_text(json.dumps(results))
    (out / "validate.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in results], indent=1))
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    (out / "viz").mkdir(exist_ok=True)
    frames = []
    for ph, k, im in gif:
        pil = Image.fromarray(im)
        ImageDraw.Draw(pil).text((6, 4), f"{run_chosen} seed0 {ph} ckpt {k}  [base | wrist]", fill=(255, 255, 0))
        frames.append(np.asarray(pil))
    imageio.mimsave(out / "viz" / f"seed0_{run_chosen}_scan.gif", frames, duration=0.25, loop=0)


# ------------------------------------------------------------------ finalize stage
def _accept_summary(m: dict) -> list[dict]:
    out = []
    for r in m["results"]:
        mp_ = r["map"]
        out.append({"seed": r["seed"], "env_steps": r["controls"]["env_steps"],
                    "controls": r["controls"], "coverage": r["coverage"],
                    "robot_frac_raw": mp_["raw_label_fraction"]["robot"],
                    "robot_frac_voxel": mp_["voxel_label_fraction"]["robot"],
                    "raw_cube_dist": mp_["raw_cube_dist"], "raw_shelf_dist": mp_["raw_shelf_dist"],
                    "voxel_cube_dist": mp_["voxel_cube_dist"], "voxel_shelf_dist": mp_["voxel_shelf_dist"],
                    "h5_roundtrip_max_abs": r["h5_roundtrip_max_abs"],
                    "S1_max_cube_px_oracle": r["coverage"]["S1_max_cube_px"],
                    "max_cube_px_any_view_oracle": max(s["cube_px"] for s in r["view_stats"]),
                    "robot_px_missed_by_selffilter": sum(s["robot_px_missed_by_selffilter"]
                                                         for s in r["view_stats"])})
    return out


def stage_finalize(out: Path, p1_repro: Path | None) -> None:
    from dataclasses import asdict
    from homeostasis.perception.scan import PROTOCOLS
    root = Path(__file__).resolve().parents[2]
    p1_dir = out.parents[1] / "P1"
    sel = json.loads((out / "select.json").read_text())
    val = json.loads((out / "validate.json").read_text())
    p1m = json.loads((p1_dir / "metrics.json").read_text())
    acc = json.loads((out / "acceptance_D6r2" / "metrics.json").read_text())
    repro = None
    if p1_repro is not None and (p1_repro / "metrics.json").exists():
        rm = json.loads((p1_repro / "metrics.json").read_text())
        keys = ("controls", "coverage", "view_stats", "n_views")
        repro = {"dir": str(p1_repro), "identical_per_seed": {
            str(a["seed"]): {k: a[k] == b[k] for k in keys} | {"map_stats": a["map"] == b["map"]}
            for a, b in zip(p1m["results"], rm["results"])}}
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).split("\n")
    metrics = {
        "meta": {"spec": "weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p2a-blindring-owlv2.md (Part A)",
                 "env_id": ENV_ID, "dev_seeds": list(DEV_SEEDS),
                 "homeostasis_head": git_head(root), "homeostasis_uncommitted": [d for d in dirty if d],
                 "kindergarden_head": git_head(root.parent / "kindergarden"),
                 "protocols": {n: asdict(p) for n, p in PROTOCOLS.items()},
                 "grid": {"spawn_bounds": [SPAWN_LO, SPAWN_HI], "step_m": GRID_STEP, "yaws_rad": list(YAWS),
                          "cube_half_extents": list(CUBE_HALF), "px_thresh": PX_THRESH, "frac_req": FRAC_REQ},
                 "selection_rule": SELECTION_RULE,
                 "selection_rule_v1_superseded": SELECTION_RULE_V1},
        "selection": sel,
        "validation_real_runs": val,
        "acceptance": {"before_P1_stored": _accept_summary(p1m), "after_D6r2": _accept_summary(acc)},
        "p1_reproducibility_rerun": repro,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    files = {}
    for d in (out / "data", out / "acceptance_D6r2" / "data"):
        for f in sorted(d.rglob("*")):
            if f.is_file():
                files[str(f.relative_to(out))] = {"bytes": f.stat().st_size,
                                                  "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(
        {"note": "data/ dirs are gitignored (P2a/blindring/.gitignore); live on prpl-ws-0 "
                 "~/Ruby/homeostasis-workspace", "files": files}, indent=1))
    print(json.dumps({"manifest_files": len(files), "bytes": sum(v["bytes"] for v in files.values()),
                      "repro": repro}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["library", "select", "validate", "viz", "finalize"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chosen", default=None)
    ap.add_argument("--p1-repro", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.time()
    if args.stage == "library":
        stage_library(args.out)
    elif args.stage == "select":
        stage_select(args.out)
    elif args.stage == "validate":
        chosen = args.chosen or json.loads((args.out / "select.json").read_text())["chosen"]
        stage_validate(args.out, chosen)
    elif args.stage == "viz":
        from p2a_viz import make_viz
        make_viz(args.out)
    elif args.stage == "finalize":
        stage_finalize(args.out, args.p1_repro)
    print(f"{args.stage} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
