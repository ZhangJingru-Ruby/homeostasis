"""A6 budgeted observation: ONE pose per tick (alternating S2-6 / S2-1) + an on-demand `glance` from a chosen pose.
Per-pose declared coverage comes from the G1 pose calibration (weeks/W11_*/experiments/G1/obs_poses/calibration_seed{0,1,2}.json,
min pixels over seeds 0-2 >= tau 50; privileged calibration -> declared constant, as for the G1 pose set):
  S2-6: proxy@DESK 33713 px, cube1@DESK_FLOOR >= 850 px; L3 / L4 / SHELF_SIDE 0 px
  S2-1: proxy@SHELF_SIDE 7513 px, cube1@L4 293 px, cube0@L3 291 px; DESK / DESK_FLOOR 0 px
The object/human values are the vf code path (privileged segmentation gating) with the per-pose coverage.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g1"))
import household  # noqa: E402,F401
from household.observer import VISIBILITY_FILTERED, Observer  # noqa: E402

POSE_COVERAGE = {
    ("S2", 6): {"human": {"DESK": True, "SHELF_SIDE": False, "AWAY": False},
                "objects": {"DESK_FLOOR": True, "L2": False, "L3": False, "L4": False}},
    ("S2", 1): {"human": {"DESK": False, "SHELF_SIDE": True, "AWAY": False},
                "objects": {"DESK_FLOOR": False, "L2": False, "L3": True, "L4": True}},
}
SCHEDULE = (("S2", 6), ("S2", 1))
GLANCE_POSE_FOR = {"DESK_FLOOR": ("S2", 6), "L3": ("S2", 1), "L4": ("S2", 1)}
MODE = "visibility_filtered|schedule=alternate_1pose"


class ScheduledObserver(Observer):
    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        assert self.mode == VISIBILITY_FILTERED
        self.mode = MODE

    def _set(self, pose) -> None:
        pose = tuple(pose)
        self.poses = [pose]
        self.cov_h = dict(POSE_COVERAGE[pose]["human"])
        self.cov_o = dict(POSE_COVERAGE[pose]["objects"])

    def observe(self, t: int, tag: str = "obs") -> dict:
        if tag == "obs":
            self._set(SCHEDULE[t % len(SCHEDULE)])
        return super().observe(t, tag)

    def glance(self, t: int, pose) -> dict:
        keep = self.poses[0]
        self._set(pose)
        e = super().observe(t, "glance")
        self._set(keep)
        return e
