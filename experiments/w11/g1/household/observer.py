"""Observer: robot-side observation from K fixed camera poses (reached via env.step), three explicit modes.

  privileged           truth for every entity (diagnostic only; every zone/placement treated as covered)
  visibility_filtered  an entity is `detected` iff its evaluator-segmentation pixel count is >= tau in at least one
                       (pose, camera) view of this tick; its zone/placement label then comes from simulator truth.
                       Identity = simulator segmentation id (privileged correspondence). NOT perception.
  sensor_grounded      the RGB-D frames themselves (saved); no detector in G1 -> "not_implemented"
Value per entity per zone/placement: detected | not_detected_covered | unobserved. `absent` is never produced:
not seeing something in a covered region is non-detection (occlusion possible), not evidence of absence.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import PRIVILEGED, SENSOR_GROUNDED, VISIBILITY_FILTERED
from .robot import goto, pose_target

VALUES = ("detected", "not_detected_covered", "unobserved")
OBJECT_PLACEMENTS = ("DESK_FLOOR", "L2", "L3", "L4")


class TruthAccess:
    """PRIVILEGED path, explicit: used only by the privileged / visibility_filtered observer modes and the evaluator."""
    tier = PRIVILEGED

    def __init__(self, binding, embodiment) -> None:
        self._b, self._e = binding, embodiment

    def human_zone(self) -> str | None:
        return self._e.zone

    def placement(self, obj: str) -> str:
        return self._b.placement_of(obj)


class Observer:
    def __init__(self, env, counter, mon, poses: list, mode: str, truth: TruthAccess, bodies: dict, zones: list,
                 coverage_human: dict, coverage_objects: dict, tau: int, frame_dir: Path | None = None,
                 strip_sink=None) -> None:
        assert mode in (PRIVILEGED, VISIBILITY_FILTERED, SENSOR_GROUNDED)
        self.env, self.counter, self.mon, self.poses, self.mode = env, counter, mon, poses, mode
        self.truth, self.bodies, self.zones, self.tau = truth, bodies, zones, tau
        self.cov_h, self.cov_o = coverage_human, coverage_objects
        self.frame_dir, self.strip_sink = frame_dir, strip_sink
        self.inner = env.unwrapped._object_centric_env
        self.obs = None

    def _views(self, t: int, tag: str) -> tuple[list, dict]:
        import g07_proxy as gp
        views, motion = [], {"steps": 0, "unreached": []}
        for ph, k in self.poses:
            tg = pose_target(ph, k)
            self.obs, rep = goto(self.env, self.counter, tg["base"], tg["arm"], self.mon)
            motion["steps"] += rep["steps"]
            if not rep["reached"]:
                motion["unreached"].append([ph, k, rep])
            v = gp.render_views(self.inner, self.bodies)
            views.append({"pose": [ph, k], "pixels": {cam: v[cam]["pixels"] for cam in v}})
            if self.frame_dir is not None:
                self._save(v, t, tag, ph, k)
            if self.strip_sink is not None:
                self.strip_sink(t, tag, (ph, k))
        return views, motion

    def _save(self, v: dict, t: int, tag: str, ph: str, k: int) -> None:
        from PIL import Image
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        for cam, f in v.items():
            Image.fromarray(np.asarray(f["rgb"])[..., :3]).resize((320, 180)).save(
                self.frame_dir / f"t{t:02d}_{tag}_{ph}-{k}_{cam}.png")

    def observe(self, t: int, tag: str = "obs") -> dict:
        t0 = time.time()
        views, motion = self._views(t, tag)
        px = {}
        for v in views:
            for cam, d in v["pixels"].items():
                for name, n in d.items():
                    px[name] = max(px.get(name, 0), int(n))
        entry = {"tick": t, "tag": tag, "mode": self.mode, "poses": [list(p) for p in self.poses],
                 "human": {}, "objects": {}, "sensor_grounded": "not_implemented"}
        if self.mode == SENSOR_GROUNDED:
            entry["human"] = {z: "not_implemented" for z in self.zones}
            entry["objects"] = {o: {"detected": None, "placements": {p: "not_implemented" for p in OBJECT_PLACEMENTS}}
                                for o in sorted(self.inner._cubes)}
        else:
            priv = self.mode == PRIVILEGED
            hz = self.truth.human_zone()
            h_vis = priv or px.get("proxy", 0) >= self.tau
            for z in self.zones:
                if h_vis and hz == z:
                    entry["human"][z] = "detected"
                elif priv or self.cov_h.get(z, False):
                    entry["human"][z] = "not_detected_covered"
                else:
                    entry["human"][z] = "unobserved"
            for o in sorted(self.inner._cubes):
                vis = priv or px.get(o, 0) >= self.tau
                pl = self.truth.placement(o) if vis else None
                vals = {}
                for p in OBJECT_PLACEMENTS:
                    if vis and pl == p:
                        vals[p] = "detected"
                    elif priv or self.cov_o.get(p, False):
                        vals[p] = "not_detected_covered"
                    else:
                        vals[p] = "unobserved"
                entry["objects"][o] = {"detected": pl, "placements": vals}
        entry["_diag"] = {"max_px": px, "motion_steps": motion["steps"], "unreached": motion["unreached"],
                          "wall_s": round(time.time() - t0, 3)}
        return entry
