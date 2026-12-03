"""W11 Phase III WP2 — trace recorder for HD videos (record-then-render).

The scientific episode runs EXACTLY as in p2-v1 (no EGL plugin, no rendering, no visualization writes to the sim). This
recorder only READS state:
  * after every env.step of the world's KinDER env (robot driving to observation poses, MOVE execution) it stores the
    full kinematic state (robot base, 7 arm joints, finger, every movable object pose, resident proxy pose);
  * at every resident action completion / decision / MOVE result it stores a keyframe with the panel + timeline
    fields built by the P2 `Demo` logic (robot-visible fields = ROBOT, evaluator annotations = EVAL);
  * resident walks are stored as route segments (t0, t1, from, to, carried objects); the renderer interpolates them
    along the declared route (visualization of the kinematic model, not validated locomotion);
  * the robot's own camera views used for the decision (g07_proxy.render_views, the visibility_filtered observer) are
    stored downsampled at decision epochs that precede a MOVE and at the first epoch.
The renderer (`render.py`, separate process with the EGL plugin) replays the states; it never changes event order,
outcomes or durations.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "p2"), str(HERE.parents[2].parent / "src")]

from demo_embodied import STATUS, Demo  # noqa: E402,F401

PROG_LABEL = {"reading": "Reading", "cooking": "Interrupted Cooking", "cooking_seq": "Cooking after Reading (make room)"}


def kin_state(world) -> dict:
    import pybullet as p
    inner, cid = world.inner, world.cid
    b = inner.robot.get_base()
    objs = {}
    for n in sorted(inner._get_movable_object_names()):
        pos, q = p.getBasePositionAndOrientation(inner._object_name_to_pybullet_id(n), physicsClientId=cid)
        objs[n] = [*pos, *q]
    pp, pq = p.getBasePositionAndOrientation(world.proxy.body, physicsClientId=cid)
    return {"base": [b.x, b.y, b.rot], "joints": list(map(float, inner._robot_arm.get_joint_positions()[:7])),
            "finger": float(inner._robot_arm.get_finger_state()), "objects": objs, "proxy": [*pp, *pq],
            "grasped": inner._grasped_object}


class TraceDemo(Demo):
    """Demo subclass: identical panel/timeline content, but stores a trace instead of rendering frames."""

    def __init__(self, world, binding, profile, it, policy_name, cams=None, prov=None, meta=None) -> None:
        super().__init__(world, binding, profile, it, policy_name, render=True, cams=cams, prov=prov)
        self.items: list[dict] = []
        self.states: list[dict] = []
        self.pending_motion: list[int] = []
        self.motion_kind = "observe"
        self.t_now = 0.0
        self.meta = meta or {}
        self.views: dict = {}
        self._last_views = None
        self._wrap_env()

    # ---- read-only taps
    def _wrap_env(self):
        env = self.w.env
        orig = env.step

        def step(a):
            out = orig(a)
            self.states.append(kin_state(self.w))
            self.pending_motion.append(len(self.states) - 1)
            return out
        env.step = step
        try:
            import g07_proxy as gp
            orig_rv = gp.render_views

            def rv(inner, bodies, *a, **k):
                v = orig_rv(inner, bodies, *a, **k)
                self._last_views = {cn: np.asarray(c["rgb"])[::2, ::2, :3].copy() for cn, c in v.items()
                                    if isinstance(c, dict) and "rgb" in c}
                return v
            gp.render_views = rv
        except Exception:  # noqa: BLE001
            pass

    def _flush_motion(self, label):
        if self.pending_motion:
            self.items.append({"type": "motion", "t": self.t_now, "states": list(self.pending_motion),
                               "kind": self.motion_kind, "label": label, "panel": self._panel_cache,
                               "timeline": self._tl_cache})
            self.pending_motion = []

    # ---- hooks (extend Demo)
    def decision(self, t, obs, a):
        self.t_now = t
        self._flush_motion("robot observes from its fixed poses")
        if a["action"] == "MOVE" or not self.views:
            self.views[t] = self._last_views
        self.motion_kind = "move" if a["action"] == "MOVE" else "observe"
        super().decision(t, obs, a)

    def after_move(self, t, rep):
        self._flush_motion(f"robot executes MOVE {rep['target']} -> {rep['dest']}")
        self.motion_kind = "observe"
        self.last_report = rep
        super().after_move(t, rep)

    def move_frame(self):
        pass                                     # every env step is already captured by the step tap

    def _walk(self, r):
        self.items.append({"type": "walk", "t0": r["t_start"], "t1": r["t_end"], "zf": r["zone_from"],
                           "zt": r["zone_to"], "held": sorted(self.res.holding), "category": r["category"],
                           "state": len(self.states), "panel": None, "timeline": None})
        self.states.append(kin_state(self.w))

    # ---- keyframe instead of a rendered frame
    def snap(self, t, hold=4, note="", rec=None, restore=True):
        if self.res is None:
            return
        self.t_now = max(self.t_now, t)
        import hh2.render as R
        orig_scene, orig_compose = R.scene_with_insets, R.compose
        box = {}
        R.scene_with_insets = lambda *a, **k: None   # noqa: E731
        R.compose = lambda scene, panel, tl: box.update(panel=panel, tl=tl)  # noqa: E731
        try:
            super().snap(t, hold=hold, note=note, rec=rec, restore=restore)
        finally:
            R.scene_with_insets, R.compose = orig_scene, orig_compose
        self.frames.clear()
        self.holds.clear()
        if box.get("panel"):                     # label of the CURRENT activity (P2 Demo uses activity #1's variant)
            acts = [e for e in self.res.events if e["kind"] in STATUS]
            if acts:
                aid = acts[-1]["activity"].split(":")[0]
                a = next((x for x in self.it["activities"] if x["id"] == aid), None)
                if a:
                    box["panel"]["activity"] = (f"{PROG_LABEL.get(a['program'], a['program'])} "
                                                f"({a['params'].get('variant', '')})")
        self._panel_cache, self._tl_cache = box.get("panel"), box.get("tl")
        self._flush_motion("robot moving")
        for it in self.items:
            if it["type"] == "walk" and it["panel"] is None:
                it["panel"], it["timeline"] = box.get("panel"), box.get("tl")
        self.states.append(kin_state(self.w))
        self.items.append({"type": "key", "t": t, "hold": hold, "note": note, "state": len(self.states) - 1,
                           "panel": box.get("panel"), "timeline": box.get("tl"),
                           "report": getattr(self, "last_report", None) if "MOVE result" in note else None})

    _panel_cache = None
    _tl_cache = None

    def save(self, path: Path, summary: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._flush_motion("robot moving")
        with open(path, "wb") as f:
            pickle.dump({"meta": self.meta, "states": self.states, "items": self.items, "views": self.views,
                         "summary": {k: v for k, v in summary.items() if k != "_objects"}}, f)
