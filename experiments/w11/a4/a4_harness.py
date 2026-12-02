"""A4 structural-suite harness (scene setup is PRIVILEGED by design: the experimenter places cubes; segmentation is
returned separately as eval-only labels and never passed to the detector / tracker)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g1"))
import household  # noqa: E402,F401
from household.guard import StateWriteGuard  # noqa: E402
from household.resident.embodiment import HumanEmbodiment  # noqa: E402
from household.robot import StepCounter, goto, pose_target  # noqa: E402
from household.scene import SceneBinding, load_config  # noqa: E402

VIEW_POSES = (("S1b", 6), ("S2", 6), ("S2", 1), ("S2", 2))   # declared: >= 2 views per used placement (G1 calibration)


class Harness:
    def __init__(self, seed: int = 0) -> None:
        import pybullet as p
        import shelfplus as sp
        self.p = p
        sp.apply_layer_place_patch()
        self.env = sp.make_env(2, allow_state_access=True)
        self.obs, _ = self.env.reset(seed=seed)
        self.inner = sp.inner_env(self.env)
        self.cid = self.inner.physics_client_id
        self.cfg = load_config("g1_v1")
        self.guard = StateWriteGuard(self.inner)
        self.b = SceneBinding(self.cfg, self.inner)
        rc = self.cfg["resident"]
        self.emb = HumanEmbodiment(self.cid, self.b.zones, rc["held_offset_m"], rc["held_z_m"])
        self.emb.set_zone("AWAY")
        self.counter = StepCounter()
        self.extra = []
        self._kin = None

    def place(self, placements: dict) -> None:
        self.guard.set_cube_poses("scenario_setup", {o: self.b.resting_pose(pl) for o, pl in placements.items()}, tick=-1)

    def original_look(self, cube: str) -> tuple:
        p = self.p
        d = p.getVisualShapeData(self.inner._cubes[cube], flags=p.VISUAL_SHAPE_DATA_TEXTURE_UNIQUE_IDS,
                                 physicsClientId=self.cid)[0]
        return tuple(d[7]), d[8]

    def recolour(self, cube: str, rgba, texture: int = -1) -> None:
        """Visual-only change. texture -1 removes the texture (truly identical-looking objects; a tint alone keeps
        the texture and therefore the identity cue)."""
        self.p.changeVisualShape(self.inner._cubes[cube], -1, rgbaColor=list(rgba), textureUniqueId=int(texture),
                                 physicsClientId=self.cid)

    def occluder(self, xyz, half, yaw: float = 0.0) -> int:
        p = self.p
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.45, 0.30, 0.20, 1.0], physicsClientId=self.cid)
        bid = p.createMultiBody(0, -1, vis, list(xyz), p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=self.cid)
        self.extra.append(bid)
        return bid

    def clear_extra(self) -> None:
        for bid in self.extra:
            self.p.removeBody(bid, physicsClientId=self.cid)
        self.extra = []

    def views(self, poses=VIEW_POSES) -> list[dict]:
        """Robot-side arrays (rgb, depth, K, T) + eval-only `seg_ids` per camera at each declared pose."""
        from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, extract_simulated_proprioception
        from homeostasis.adapters.kinder_rgbd import calibration_to_matrices, render_camera_rgbd, simulator_camera_specs
        if self._kin is None:
            self._kin = PinnedRobotKinematics()
        out = []
        for ph, k in poses:
            tg = pose_target(ph, k)
            self.obs, rep = goto(self.env, self.counter, tg["base"], tg["arm"])
            st = extract_simulated_proprioception(self.obs, self.env.observation_space)
            cams = {c.camera_id: calibration_to_matrices(c) for c in self._kin.camera_calibration(st)}
            for cam, s in simulator_camera_specs(self.inner).items():
                rgb, depth, seg = render_camera_rgbd(self.cid, s["position"], s["quat_xyzw"], s["width"], s["height"],
                                                     s["fov"], segmentation=True)
                K, T = cams[cam]
                ids = seg & ((1 << 24) - 1)
                out.append({"view": f"{ph}-{k}_{cam}", "rgb": np.asarray(rgb)[..., :3], "depth": np.asarray(depth, float),
                            "K": K, "T": T, "_eval_masks": {o: ids == b for o, b in self.inner._cubes.items()}})
        return out
