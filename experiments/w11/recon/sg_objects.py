"""Fully sensor-grounded observer (`sg_full`): human channel = A5 detector (as sg_human); OBJECT channel = A4 background-
depth instances from the same robot views, identity = A4 tracker labels (T1, T2, ...; ambiguity sets allowed), placement =
declared region of the instance's 3D centroid. No segmentation, body id, true placement or sim name reaches the history.
Declared priors: empty-scene depth per observation view (calibration before tick 0), the DESK_FLOOR spot, the shelf
footprint and board heights, the per-placement camera coverage flags of g1_v1 (same declaration as the vf observer).
Every tick is an unwatched gap for identity (ticks are 15 min apart).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "a5", HERE.parent / "a4", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from sg_observer import SGHumanObserver  # noqa: E402

SG_FULL = "human:sensor_grounded|objects:sensor_grounded(A4)"
PLACEMENTS = ("L2", "L3", "L4", "DESK_FLOOR")
BOARD = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}


def region(binding, xyz) -> str:
    x, y, z = (float(v) for v in xyz)
    if np.hypot(x - binding.desk_floor_xy[0], y - binding.desk_floor_xy[1]) < 0.3 and z < 0.15:
        return "DESK_FLOOR"
    if np.hypot(x - binding.geom.shelf_xy[0], y - binding.geom.shelf_xy[1]) < 0.5:
        tops = binding.geom.board_top
        for name, k in sorted(BOARD.items(), key=lambda kv: -kv[1]):
            if z >= float(tops[k]):
                return name
    return "OTHER"


class SGFullObserver(SGHumanObserver):
    def __init__(self, *args, binding=None, bgs=None, **kw) -> None:
        super().__init__(*args, **kw)
        from cube_tracker import Tracker
        self.mode = SG_FULL
        self.binding, self.bgs, self.tracker = binding, bgs, Tracker()
        self.last_instances = []

    def observe(self, t: int, tag: str = "obs") -> dict:
        from cube_tracker import P, detect_view, fuse
        views = None
        orig = self._views

        def capture(tt, tg):
            nonlocal views
            out = orig(tt, tg)
            views = [{"view": f"{v['pose']}_{v['cam']}", **v} for v in self._robot_views]
            return out
        self._views = capture
        try:
            entry = super().observe(t, tag)         # human channel from the A5 detector; vf objects computed, discarded
        finally:
            self._views = orig
        entry["_diag"]["vf_objects_for_eval_only"] = entry["objects"]
        dets = [d for v in views for d in detect_view(v, self.bgs[v["view"]], P)]
        out = self.tracker.step(views, self.bgs, gap=True) if tag == "obs" else [
            {"label": "post", "how": "post", "xyz": it["xyz"].round(3).tolist(), "views": []} for it in fuse(dets, P)]
        objs = {}
        if tag == "obs":
            for it in out:
                reg = region(self.binding, it["xyz"])
                vals = {p: ("detected" if p == reg else "not_detected_covered" if self.cov_o.get(p, False) else "unobserved")
                        for p in PLACEMENTS}
                objs[it["label"]] = {"detected": reg, "placements": vals}
            self.last_instances = [{"label": it["label"], "region": region(self.binding, it["xyz"]), "xyz": it["xyz"]}
                                   for it in out]
        entry["objects"] = objs
        entry["mode"] = SG_FULL
        entry["sensor_grounded"] = "human+objects"
        entry["_diag"]["sg_objects"] = {"instances": [{k: v for k, v in i.items()} for i in self.last_instances],
                                        "track_status": {k: v["status"] for k, v in self.tracker.tracks.items()}}
        return entry
