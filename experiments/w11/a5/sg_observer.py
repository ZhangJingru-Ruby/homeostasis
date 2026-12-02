"""A5 Stage 3: `sg_human` observer mode (spec weeks/W11_*/sessions/2026-12-01_spec_a5-sensor-human-observation.md, task 6).

Mode label: "human:sensor_grounded|objects:visibility_filtered".
  human channel   frozen A5 detector (a5_v1_params.json) on the robot's own RGB-D frames, with K and cam_to_world from FK
                  on whitelisted proprioception (robot-side). AWAY has no declared zone volume -> always `unobserved`.
                  Detector details (score / confidence / sub_reason) go to `_diag` only (stripped from PublicHistory, whose
                  schema is unchanged).
  object channel  the UNCHANGED visibility_filtered code path of the G1 Observer (privileged segmentation gating) -- it is
                  computed by the parent class from the same render, so it is identical to vf by construction (tested).
  MOVE planning   unchanged (privileged). Nothing here is sensor-grounded planning.
Forbidden at the detector: segmentation, body ids, pixel counts, TruthAccess, HumanEmbodiment.zone (leakage tests).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g1"))
import household  # noqa: E402,F401  (sys.path for src + g0)
from household.observer import VISIBILITY_FILTERED, Observer  # noqa: E402
from household.robot import goto, pose_target  # noqa: E402

sys.path.insert(0, str(HERE))
import human_detector as hd  # noqa: E402

SG_HUMAN = "human:sensor_grounded|objects:visibility_filtered"
PARAMS = HERE / "configs" / "a5_v1_params.json"


def load_params() -> tuple[dict, dict]:
    pj = json.loads(PARAMS.read_text())
    return pj["params"], pj["meta"]["zones"]


def fk_cameras(obs, observation_space) -> dict:
    """Robot-side camera geometry: {camera_id: (K, cam_to_world)} from FK on whitelisted proprioception."""
    from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
    from homeostasis.adapters.kinder_rgbd import calibration_to_matrices
    st = extract_simulated_proprioception(obs, observation_space)
    return {c.camera_id: calibration_to_matrices(c) for c in _KIN().camera_calibration(st)}


_kin_cache: list = []


def _KIN():
    if not _kin_cache:
        from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
        _kin_cache.append(PinnedRobotKinematics())
    return _kin_cache[0]


class SGHumanObserver(Observer):
    """G1 Observer with the human channel replaced by the A5 detector. Object channel = parent vf path, untouched."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        assert self.mode == VISIBILITY_FILTERED, "construct with the vf mode; the label is replaced below"
        self.mode = SG_HUMAN
        self.params, self.det_zones = load_params()
        self._robot_views: list[dict] = []

    def _views(self, t: int, tag: str) -> tuple[list, dict]:
        import g07_proxy as gp
        views, motion = [], {"steps": 0, "unreached": []}
        self._robot_views = []
        for ph, k in self.poses:
            tg = pose_target(ph, k)
            self.obs, rep = goto(self.env, self.counter, tg["base"], tg["arm"], self.mon)
            motion["steps"] += rep["steps"]
            if not rep["reached"]:
                motion["unreached"].append([ph, k, rep])
            v = gp.render_views(self.inner, self.bodies)          # same render as the parent (vf object channel)
            views.append({"pose": [ph, k], "pixels": {cam: v[cam]["pixels"] for cam in v}})
            cams = fk_cameras(self.obs, self.env.observation_space)
            for cam, f in v.items():                              # robot-side arrays only -> detector
                K, T = cams[cam]
                self._robot_views.append({"pose": f"{ph}-{k}", "cam": cam, "rgb": np.asarray(f["rgb"])[..., :3],
                                          "depth": f["depth"], "K": K, "T": T})
            if self.frame_dir is not None:
                self._save(v, t, tag, ph, k)
            if self.strip_sink is not None:
                self.strip_sink(t, tag, (ph, k))
        return views, motion

    def observe(self, t: int, tag: str = "obs") -> dict:
        entry = super().observe(t, tag)                            # vf objects + vf human (replaced below)
        vf_human = dict(entry["human"])
        feats = [hd.detect_view(v["rgb"], v["depth"].astype(np.float64), v["K"], v["T"], self.det_zones, self.params)
                 for v in self._robot_views]
        agg = hd.aggregate(feats, self.det_zones, self.params)
        human = {}
        for z in self.zones:
            human[z] = agg[z]["value"] if z in agg else "unobserved"
        entry["human"] = human
        entry["mode"] = SG_HUMAN
        entry["sensor_grounded"] = "human_only"
        entry["_diag"]["sg_human"] = {"detector": {z: agg[z] for z in agg}, "vf_human_for_eval_only": vf_human,
                                      "params": "a5_v1"}
        self._robot_views = []
        return entry
