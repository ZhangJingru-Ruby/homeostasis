"""A5 Stage 1: robot RGB-D frames from the two fixed G1 observation poses under declared resident conditions.

Robot-side data per view (the only thing a detector may read): rgb, depth_m, K and cam_to_world from FK on whitelisted
simulated proprioception (W09 E1d-B path, `PinnedRobotKinematics`), camera id, pose id.
Eval-only labels (written to a separate labels file, never read by the detector): proxy segmentation mask and pixel
count, pixel count with the A5 occluder removed, true zone, condition parameters, cube placements, distractor ids.
All A5 bodies (occluder panel, distractors) are visual-only (no collision shape) and exist only in this harness; the G1
scenes and config are untouched.

Usage: a5_frames.py --seeds 200-219 --data <A5>/data --labels <A5>/labels
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g1"))
import household  # noqa: E402,F401  (sys.path for src + g0)
from household.guard import StateWriteGuard  # noqa: E402
from household.resident.embodiment import HumanEmbodiment  # noqa: E402
from household.robot import StepCounter, goto, pose_target  # noqa: E402
from household.scene import SceneBinding, load_config  # noqa: E402

CFG_PATH = HERE / "configs" / "a5_v1.toml"


def load_a5() -> dict:
    import tomllib
    return tomllib.loads(CFG_PATH.read_text())


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


class Harness:
    """One env per seed; proxy + optional visual-only A5 bodies; renders robot cameras at the current robot pose."""

    def __init__(self, seed: int, g1: dict, a5: dict) -> None:
        import pybullet as p
        import shelfplus as sp
        from g07_proxy import HUMANOID_Z
        self.p, self.seed, self.a5 = p, seed, a5
        self.env = sp.make_env(2, allow_state_access=True)
        self.obs, _ = self.env.reset(seed=seed)
        self.inner = sp.inner_env(self.env)
        self.cid = self.inner.physics_client_id
        self.guard = StateWriteGuard(self.inner)
        self.b = SceneBinding(g1, self.inner)
        self.emb = HumanEmbodiment(self.cid, self.b.zones, g1["resident"]["held_offset_m"], g1["resident"]["held_z_m"])
        self.z = HUMANOID_Z
        self.extra: list[int] = []
        self.counter = StepCounter()

    # ------------------------------------------------------------------ scene

    def set_cubes(self, cube1_placement: str) -> None:
        self.guard.set_cube_poses("scenario_setup", {"cube0": self.b.resting_pose("L3"),
                                                     "cube1": self.b.resting_pose(cube1_placement)})

    def place_proxy(self, xy, yaw: float) -> None:
        q = self.p.getQuaternionFromEuler([math.pi / 2, 0, yaw])
        self.p.resetBasePositionAndOrientation(self.emb.body, [xy[0], xy[1], self.z], q, physicsClientId=self.cid)

    def hold_cube(self, xy) -> None:
        d = math.hypot(xy[0], xy[1]) or 1.0
        off = self.emb.held_offset_m
        self.guard.set_cube_poses("scenario_setup", {"cube1": [xy[0] - off * xy[0] / d, xy[1] - off * xy[1] / d,
                                                               self.emb.held_z_m, 0.0, 0.0, 0.0, 1.0]})

    def visual_body(self, shape: str, rgba, pos, yaw: float = 0.0, **kw) -> int:
        p = self.p
        if shape == "box":
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=kw["half"], rgbaColor=rgba, physicsClientId=self.cid)
        else:
            vis = p.createVisualShape(p.GEOM_CAPSULE, radius=kw["radius"], length=kw["length"], rgbaColor=rgba,
                                      physicsClientId=self.cid)
        bid = p.createMultiBody(0, -1, vis, pos, p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=self.cid)
        self.extra.append(bid)
        return bid

    def clear_extra(self) -> None:
        for bid in self.extra:
            self.p.removeBody(bid, physicsClientId=self.cid)
        self.extra = []

    # ------------------------------------------------------------------ robot
    def goto_pose(self, ph: str, k: int) -> dict:
        tg = pose_target(ph, k)
        self.obs, rep = goto(self.env, self.counter, tg["base"], tg["arm"])
        return rep

    def robot_cameras(self) -> dict:
        """K and cam_to_world from FK on whitelisted proprioception (robot-side, legitimate)."""
        from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, extract_simulated_proprioception
        from homeostasis.adapters.kinder_rgbd import calibration_to_matrices
        if not hasattr(self, "_kin"):
            self._kin = PinnedRobotKinematics()
        st = extract_simulated_proprioception(self.obs, self.env.observation_space)
        return {c.camera_id: calibration_to_matrices(c) for c in self._kin.camera_calibration(st)}

    def render(self) -> dict:
        """Simulator-side sensor (W09 D1 idealized RGB-D). Segmentation returned separately, for labels only."""
        from homeostasis.adapters.kinder_rgbd import render_camera_rgbd, simulator_camera_specs
        out = {}
        for cam, s in simulator_camera_specs(self.inner).items():
            rgb, depth, seg = render_camera_rgbd(self.cid, s["position"], s["quat_xyzw"], s["width"], s["height"],
                                                 s["fov"], segmentation=True)
            out[cam] = {"rgb": rgb, "depth": depth, "proxy_mask": (seg & ((1 << 24) - 1)) == self.emb.body}
        return out


def configs_for_seed(seed: int, g1: dict, a5: dict) -> list[dict]:
    """Declared condition list for one seed (draws from a per-seed RNG; identical for every rerun)."""
    f = a5["frames"]
    rng = np.random.default_rng(seed)
    zones = {z: g1["zones"][z] for z in f["zones"]}
    cube1 = str(rng.choice(f["cube1_placements"]))

    def jit(z):
        x, y, yaw = zones[z]
        r, a = f["jitter_radius_m"] * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
        return [x + r * math.cos(a), y + r * math.sin(a)], yaw

    out = []
    for z in f["zones"]:
        for yo in f["yaw_offsets_deg"]:
            xy, yaw = jit(z)
            out.append({"cond": "nominal", "zone": z, "xy": xy, "yaw": yaw + math.radians(yo), "yaw_offset": yo})
        xy, yaw = jit(z)
        out.append({"cond": "holding", "zone": z, "xy": xy, "yaw": yaw + math.radians(float(rng.choice(f["yaw_offsets_deg"]))),
                    "hold": True})
        for lv in f["occlusion_levels"]:
            xy, yaw = jit(z)
            out.append({"cond": "occlusion", "zone": z, "xy": xy, "yaw": yaw, "level": lv,
                        "side": int(rng.choice([-1, 1]))})
        xy, yaw = jit(z)
        out.append({"cond": "distractor", "kind": "white_capsule_no_proxy", "zone": "AWAY", "decoy_zone": z,
                    "decoy_xy": xy})
        xy, yaw = jit(z)
        a = rng.uniform(0, 2 * math.pi)
        out.append({"cond": "distractor", "kind": "white_box_with_proxy", "zone": z, "xy": xy, "yaw": yaw,
                    "box_xy": [xy[0] + 0.6 * math.cos(a), xy[1] + 0.6 * math.sin(a)]})
        xy, yaw = jit(z)
        out.append({"cond": "distractor", "kind": "pale_floor_cover_with_proxy", "zone": z, "xy": xy, "yaw": yaw})
    for kind in f["absent"]:
        out.append({"cond": "absent", "kind": kind, "zone": "AWAY", "cube1": kind.split("cube1_")[1]})
    for i, c in enumerate(out):
        c["id"] = f"s{seed}_c{i:02d}_{c['cond']}"
        c.setdefault("cube1", cube1)
    return out


def apply_config(h: Harness, c: dict, cam_pos_xy) -> dict:
    """Set the scene for one condition. Returns label extras (eval-only)."""
    f = h.a5["frames"]
    h.clear_extra()
    h.set_cubes(c["cube1"])
    extra = {}
    if c["zone"] == "AWAY":
        h.emb.set_zone("AWAY")
    else:
        h.place_proxy(c["xy"], c["yaw"])
        h.emb.zone = c["zone"]
        if c.get("hold"):
            h.hold_cube(c["xy"])
    if c["cond"] == "occlusion":
        px, py = c["xy"]
        dx, dy = cam_pos_xy[0] - px, cam_pos_xy[1] - py
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d                       # proxy -> camera
        nx, ny = -uy, ux                              # lateral
        hw = f["occluder_half_extents"][1]
        m = 1.0 / (1.0 - f["occluder_frac_to_camera"])
        delta = (0.25 - 0.5 * c["level"] + hw * m) * c["side"]
        cx = px + ux * d * f["occluder_frac_to_camera"] + nx * delta
        cy = py + uy * d * f["occluder_frac_to_camera"] + ny * delta
        yaw = math.atan2(uy, ux)
        extra["occluder"] = h.visual_body("box", f["occluder_rgba"], [cx, cy, f["occluder_half_extents"][2]], yaw,
                                          half=f["occluder_half_extents"])
    if c["cond"] == "distractor":
        if c["kind"] == "white_capsule_no_proxy":
            h.visual_body("capsule", f["white_rgba"], [c["decoy_xy"][0], c["decoy_xy"][1], 0.8], radius=0.2, length=1.2)
        elif c["kind"] == "white_box_with_proxy":
            h.visual_body("box", f["white_rgba"], [c["box_xy"][0], c["box_xy"][1], 0.15], half=[0.15, 0.15, 0.15])
        elif c["kind"] == "pale_floor_cover_with_proxy":
            b = f["floor_cover_box"]
            h.visual_body("box", f["floor_cover_rgba"], b[:3], half=b[3:])
    return extra


def run_seed(seed: int, data: Path, labels: Path, g1: dict, a5: dict) -> dict:
    t0 = time.time()
    h = Harness(seed, g1, a5)
    cfgs = configs_for_seed(seed, g1, a5)
    sd = data / f"seed{seed}"
    sd.mkdir(parents=True, exist_ok=True)
    rows, masks, manifest = [], {}, {}
    for ph, k in a5["poses"]:
        rep = h.goto_pose(ph, k)
        cams = h.robot_cameras()
        for c in cfgs:
            wrist_xy = cams["wrist"][1][:2, 3]
            extra = apply_config(h, c, wrist_xy)
            views = h.render()
            free_px = None
            if "occluder" in extra:
                h.p.resetBasePositionAndOrientation(extra["occluder"], [0, 0, -50], [0, 0, 0, 1],
                                                    physicsClientId=h.cid)
                free = h.render()
                free_px = {cam: int(v["proxy_mask"].sum()) for cam, v in free.items()}
            for cam, v in views.items():
                vid = f"{c['id']}_{ph}-{k}_{cam}"
                K, T = cams[cam]
                fn = sd / f"{vid}.npz"
                np.savez_compressed(fn, rgb=v["rgb"], depth=v["depth"].astype(np.float16), K=K, T=T,
                                    camera=cam, pose=f"{ph}-{k}")
                manifest[str(fn.relative_to(data))] = hashlib.sha256(fn.read_bytes()).hexdigest()
                px = int(v["proxy_mask"].sum())
                masks[vid] = np.packbits(v["proxy_mask"])
                rows.append({"view": vid, "seed": seed, "file": str(fn.relative_to(data)), "camera": cam,
                             "pose": f"{ph}-{k}", "pose_reached": bool(rep["reached"]), **{
                                 kk: vv for kk, vv in c.items() if kk != "id"}, "config": c["id"],
                             "proxy_px": px, "proxy_px_unoccluded": None if free_px is None else free_px[cam],
                             "visible_fraction": None if free_px is None or free_px[cam] == 0
                             else round(px / free_px[cam], 4),
                             "true_zone": c["zone"], "proxy_in_room": c["zone"] != "AWAY",
                             "image_hw": list(v["rgb"].shape[:2])})
    h.clear_extra()
    h.env.close()
    (labels / "masks").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(labels / "masks" / f"seed{seed}.npz", **masks)
    with open(labels / f"a5_frames_seed{seed}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return {"seed": seed, "views": len(rows), "configs": len(cfgs), "wall_s": round(time.time() - t0, 1), "manifest": manifest}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="200-219")
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    g1, a5 = load_config("g1_v1"), load_a5()
    data, labels = Path(a.data), Path(a.labels)
    summary, manifest = [], {}
    for s in parse_seeds(a.seeds):
        r = run_seed(s, data, labels, g1, a5)
        manifest.update(r.pop("manifest"))
        summary.append(r)
        print(json.dumps(r), flush=True)
    mf = data / "manifest.json"
    old = json.loads(mf.read_text()) if mf.exists() else {}
    old.update(manifest)
    mf.write_text(json.dumps(old, indent=0, sort_keys=True))
    (labels / "frames_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
