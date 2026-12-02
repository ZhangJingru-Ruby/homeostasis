"""G0.7 human proxy in the RENDERING (= execution) env: humanoid.urdf (pybullet_data, scale 0.25 -> 1.62 m), kinematic
teleport between declared zone poses, rendered in the robot's own base + wrist RGB-D cameras.

PRIVILEGED FEASIBILITY DIAGNOSTIC. The proxy is a visual body only: it is NOT in KinDER's collision set
(_get_collision_object_ids = shelf + cubes), so the robot neither collides with nor avoids it, and the planner's
internal sim does not contain it. Proxy pixel counts come from evaluator-only segmentation; no detector is run ($0).
Parts:
  A  scan_with_proxy : proxy at DESK, frozen D6r2 scan; per-view proxy / cube pixels; then teleport to SHELF_SIDE in
                       the same env and render the post-scan base + wrist views; remove -> body count restored
  B  move_with_proxy : fresh o2 env seed 0, proxy at SHELF_SIDE, MOVE cube1 -> L3 exactly as G0.3; frames at fixed
                       steps; plan sha must equal the proxy-free G0.3 run (proxy does not alter robot behaviour)
  python experiments/w11/g0/g07_proxy.py --out <G0>/runs/g07 --ref <G0>/runs/critical/g03_o2_s0_cube1_L3/result.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE)]

# Declared zone poses (x, y, yaw) for G0 only; shelf at (2.0, 2.4), robot starts at (0, 0, 0). Not calibrated.
ZONES = {"DESK": (-1.3, 0.9, 0.0), "SHELF_SIDE": (2.75, 2.3, np.pi / 2)}
HUMANOID_SCALE, HUMANOID_Z = 0.25, 0.881  # measured: rx90 @ 0.25 -> AABB z in [-0.881, 0.738], height 1.62 m


class HumanProxy:
    def __init__(self, cid: int, kind: str = "humanoid") -> None:
        import pybullet as p
        import pybullet_data
        self.p, self.cid, self.kind = p, cid, kind
        if kind == "humanoid":
            self.body = p.loadURDF(pybullet_data.getDataPath() + "/humanoid/humanoid.urdf", [0, 0, HUMANOID_Z],
                                   p.getQuaternionFromEuler([np.pi / 2, 0, 0]), useFixedBase=True,
                                   globalScaling=HUMANOID_SCALE, physicsClientId=cid)
            self.z = HUMANOID_Z
        else:  # fallback: distinct-colour capsule, labelled as proxy
            col = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.2, height=1.2, physicsClientId=cid)
            vis = p.createVisualShape(p.GEOM_CAPSULE, radius=0.2, length=1.2, rgbaColor=[0.9, 0.3, 0.6, 1],
                                      physicsClientId=cid)
            self.body = p.createMultiBody(0, col, vis, [0, 0, 0.8], physicsClientId=cid)
            self.z = 0.8

    def set_zone(self, zone: str) -> dict:
        x, y, yaw = ZONES[zone]
        q = self.p.getQuaternionFromEuler([np.pi / 2, 0, yaw]) if self.kind == "humanoid" else [0, 0, 0, 1]
        self.p.resetBasePositionAndOrientation(self.body, [x, y, self.z], q, physicsClientId=self.cid)
        pos, _ = self.p.getBasePositionAndOrientation(self.body, physicsClientId=self.cid)
        return {"zone": zone, "pose": [round(v, 4) for v in pos]}

    def remove(self) -> None:
        self.p.removeBody(self.body, physicsClientId=self.cid)


def render_views(inner, bodies: dict) -> dict:
    """Robot base + wrist RGB-D (+ evaluator-only segmentation pixel counts per named body)."""
    from homeostasis.adapters.kinder_rgbd import render_camera_rgbd, simulator_camera_specs
    out = {}
    for cam, s in simulator_camera_specs(inner).items():
        rgb, depth, seg = render_camera_rgbd(inner.physics_client_id, s["position"], s["quat_xyzw"], s["width"],
                                             s["height"], s["fov"], segmentation=True)
        ids = seg & ((1 << 24) - 1)
        out[cam] = {"rgb": rgb, "depth": depth.astype(np.float16), "pixels": {n: int((ids == b).sum()) for n, b in bodies.items()}}
    return out


def part_a(out: Path) -> dict:
    import pybullet as p
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    (out / "views").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ad, kin = KinderEnvironmentAdapter("kinder/KinematicShelf3D-o2-v0"), PinnedRobotKinematics()
    ad.reset(0)
    inner = ad.env.unwrapped._object_centric_env
    cid = inner.physics_client_id
    n_bodies0 = p.getNumBodies(physicsClientId=cid)
    proxy = HumanProxy(cid)
    res = {"part": "A", "seed": 0, "num_cubes": 2, "proxy": "humanoid.urdf x0.25", "zones": ZONES,
           "n_bodies_before": n_bodies0, "n_bodies_with_proxy": p.getNumBodies(physicsClientId=cid),
           "proxy_in_collision_set": proxy.body in inner._get_collision_object_ids(),
           "teleports": [proxy.set_zone("DESK")], "views": []}
    bodies = {"proxy": proxy.body, **inner._cubes}

    def on_view(v):
        for cam, f in v.frames.items():
            if not (v.phase == "S1_base_sweep" or cam == "wrist"):
                continue
            ids = np.asarray(evaluator_segmentation(ad, cam)) & ((1 << 24) - 1)
            px = {n: int((ids == b).sum()) for n, b in bodies.items()}
            vid = f"{v.index:02d}_{v.phase}_{cam}"
            res["views"].append({"view": vid, "camera": cam, "pixels": px})
            if px["proxy"] > 0:
                np.savez_compressed(out / "views" / f"DESK_{vid}.npz", rgb=f.rgb, depth=f.depth_m.astype(np.float16))

    run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    res["teleports"].append(proxy.set_zone("SHELF_SIDE"))
    post = render_views(inner, bodies)
    for cam, v in post.items():
        np.savez_compressed(out / "views" / f"SHELF_SIDE_postscan_{cam}.npz", rgb=v["rgb"], depth=v["depth"])
    res["post_scan_shelf_side_pixels"] = {cam: v["pixels"] for cam, v in post.items()}
    proxy.remove()
    res["n_bodies_after_remove"] = p.getNumBodies(physicsClientId=cid)
    res["proxy_visible_views_desk"] = [v["view"] for v in res["views"] if v["pixels"]["proxy"] > 0]
    res["wall_clock_s"] = round(time.time() - t0, 2)
    ad.close()
    kin.close()
    return res


def part_b(out: Path, ref: dict) -> dict:
    import shelfplus as sp
    from homeostasis.planning.place_refinement import GDRParams, GDR_DEFAULTS
    (out / "views").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sp.apply_layer_place_patch()
    env = sp.make_env(2)
    obs, info = env.reset(seed=0)
    inner = sp.inner_env(env)
    proxy = HumanProxy(inner.physics_client_id)
    tele = proxy.set_zone("SHELF_SIDE")
    mon = sp.MultiObjectMonitor(env)
    bodies = {"proxy": proxy.body, **inner._cubes}
    shots, counter = {}, {"n": 0}
    keep = {0, 60, 150, 200, 227, 300}

    def frame():
        counter["n"] += 1
        if counter["n"] in keep:
            shots[counter["n"]] = render_views(inner, bodies)

    shots[0] = render_views(inner, bodies)
    rec, obs, info = sp.execute_move(env, obs, info, mon, "cube1", 2, 0, gdr=GDRParams.from_dict(GDR_DEFAULTS),
                                     frame=frame)
    for n, v in shots.items():
        for cam, f in v.items():
            np.savez_compressed(out / "views" / f"move_step{n:03d}_{cam}.npz", rgb=f["rgb"], depth=f["depth"])
    ref_move = ref["moves"][0]
    res = {"part": "B", "teleport": tele, "outcome": rec["outcome"], "selective_strict": rec["eval"]["selective_strict"],
           "plan_actions_sha256": rec["plan_actions_sha256"], "ref_plan_actions_sha256": ref_move["plan_actions_sha256"],
           "plan_identical_to_proxy_free_run": rec["plan_actions_sha256"] == ref_move["plan_actions_sha256"],
           "revert_steps": rec["eval"]["revert_steps"], "ref_revert_steps": ref_move["eval"]["revert_steps"],
           "proxy_pixels_by_step": {n: {c: f["pixels"]["proxy"] for c, f in v.items()} for n, v in shots.items()},
           "wall_clock_s": round(time.time() - t0, 2)}
    env.close()
    return res


def job(item):
    out = Path(item["out"])
    out.mkdir(parents=True, exist_ok=True)
    r = part_a(out / "A") if item["part"] == "A" else part_b(out / "B", json.loads(Path(item["ref"]).read_text()))
    (out / f"result_{item['part']}.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    a = ap.parse_args()
    items = [{"part": "A", "out": str(a.out)}, {"part": "B", "out": str(a.out), "ref": str(a.ref)}]
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            print(json.dumps({k: v for k, v in r.items() if k not in ("views",)}, default=float)[:1500], flush=True)


if __name__ == "__main__":
    main()
