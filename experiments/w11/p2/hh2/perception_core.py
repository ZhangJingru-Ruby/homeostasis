"""W11 Phase IV WP2.A: environment-independent perception core (shared by every embodied sensing rig).

Split (D6): this module holds the REUSABLE mechanisms; a rig (env-specific) supplies views and declared calibration.
  reusable here    A5 human aggregation over declared zone volumes; A4 depth-background instances + identity tracking
                   seeded at the declared public S0 (lookalikes -> explicit ambiguity sets); positive-evidence absence;
                   binding placement classification of SENSED positions; per-object freshness (last positive time);
                   per-capture timestamps (views of one call are one instant; different instants are different calls).
  rig (env-specific) camera poses / routine, empty-scene background per view name, declared zone volumes, local-look
                   poses, planning-state encoder, manipulation adapter (hh2/prpl_sensor.py for PrplLab3D; the frozen
                   Shelf3D+ T3-sg `SensorObserver` keeps its own byte-identical implementation and shares the functions
                   imported below).
A view is {"view": name (key into the background dict), "rgb", "depth", "K", "T"}; robot-side only: K, T come from FK on
whitelisted proprioception (onboard) or a declared external calibration. Never read: segmentation, body ids, simulator
poses, world.slot / held, resident private state.

Timing (P4 WP1.E): `observe(views, t)` is ONE capture instant. Identity continuity is time-based: a track counts as
continuously watched iff its last positive observation is <= `cont_s` seconds old (declared; default 90 s); otherwise the
A4 tracker re-identifies it by appearance (identical-looking objects -> ambiguity). Views taken at different times are
never fused into one tick.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .sensor import STATES, SemanticTracker, SensorObserver, sensed_placement  # noqa: F401  (shared, not copied)

A5_PARAMS = Path(__file__).resolve().parents[2] / "a5" / "configs" / "a5_v1_params.json"


def declared_zone_volumes(binding, names, radius_m: float | None = None) -> dict:
    """A5 zone volumes (vertical cylinders) from the binding's DECLARED zone poses."""
    p = json.loads(A5_PARAMS.read_text())["params"]
    r = float(radius_m if radius_m is not None else p.get("zone_radius_m", 0.55))
    return {n: {"x": float(binding.zones[n][0]), "y": float(binding.zones[n][1]), "r": r} for n in names}


class TimedTracker(SemanticTracker):
    """SemanticTracker with time-based continuity (see module docstring). Wraps the frozen A4 Tracker without editing
    it: before a step, tracks positively seen within cont_s are marked as seen at the previous tick (continuity by
    position); after the step their true last-seen tick is restored if they were not seen now."""

    def __init__(self, seeds: dict, cont_s: float = 90.0, t0: float = 0.0):
        super().__init__(seeds)
        self.cont_s = float(cont_s)
        self.last_pos_t = {o: float(t0) for o in seeds}

    def step_at(self, views, bgs, t: float):
        tr = self.tr
        saved = {}
        for k, v in tr.tracks.items():
            lt = self.last_pos_t.get(k)
            fresh = lt is not None and t - lt <= self.cont_s and v.get("status") != "ambiguous"
            if fresh and v["last_seen"] != tr.t:
                saved[k] = v["last_seen"]
                v["last_seen"] = tr.t            # the A4 step increments t, so this reads as "seen last tick"
            elif not fresh and v["last_seen"] == tr.t:
                # fix (WP2 control N1, 2026-12-04): the frozen tick rule would treat a track seen at the previous tick
                # as continuous however long ago that tick was (300 s lookalike swap -> wrong object moved).
                saved[k] = v["last_seen"]
                v["last_seen"] = tr.t - 10 ** 6
        out = self.step(views, bgs, gap=False)
        seen = {r["label"] for r in out if r["how"] in ("position", "appearance")}
        for k, old in saved.items():
            if k not in seen and tr.tracks[k]["last_seen"] != tr.t:
                tr.tracks[k]["last_seen"] = old
        for k in seen:
            self.last_pos_t[k] = float(t)
        return out


class PerceptionCore:
    """views of ONE capture instant -> hh2 observation schema (+ object_state, freshness, diagnostics)."""

    def __init__(self, binding, s0: dict, zones: dict, bgs: dict, tier: str, cont_s: float = 90.0) -> None:
        import human_detector as hd
        self.b, self.hd, self.zones, self.bgs, self.tier = binding, hd, zones, bgs, tier
        self.params = json.loads(A5_PARAMS.read_text())["params"]
        self.objects = list(s0)
        self.tracker = TimedTracker({o: binding.resting_pose(pl, s)[:3] for o, (pl, s) in s0.items()}, cont_s=cont_s)
        self.last_detected_t = {o: 0.0 for o in s0}       # declared public S0 at t = 0
        self.last: dict = {}
        self.diag: list[dict] = []

    def seen_empty(self, xyz, views) -> bool:
        return SensorObserver._seen_empty(SimpleNamespace(bg=self.bgs), xyz, views)

    def observe(self, views: list[dict], t: float, tag: str = "obs") -> dict:
        feats = [self.hd.detect_view(v["rgb"], v["depth"], v["K"], v["T"], self.zones, self.params) for v in views]
        agg = self.hd.aggregate(feats, self.zones, self.params) if views else {}
        human = {z: (agg[z]["value"] if z in agg else "unobserved") for z in self.b.zones}
        res = self.tracker.step_at(views, self.bgs, t)
        tracks = self.tracker.tr.tracks
        objs, state, amb, inst = {}, {}, [], []
        for r in res:
            pl = sensed_placement(self.b, r["xyz"])
            inst.append({"label": r["label"], "how": r["how"], "xyz": r["xyz"], "placement": pl,
                         "views": sorted(set(r["views"])),
                         "_masks": [(d["view"], d["_mask"]) for d in r.get("_dets", [])]})
            if r["how"] == "ambiguous":
                amb.append({"candidates": r["label"].split("|"), "xyz": r["xyz"], "placement": pl})
        identified = {i["label"]: i for i in inst if i["how"] in ("position", "appearance") and i["label"] in self.objects}
        for o in self.objects:
            if o in identified and identified[o]["placement"] != "OTHER":
                objs[o], state[o] = identified[o]["placement"], "detected"
                self.last_detected_t[o] = float(t)
            elif any(o in a["candidates"] for a in amb):
                objs[o], state[o] = None, "ambiguous"
            else:
                objs[o] = None
                state[o] = "not_detected_covered" if self.seen_empty(tracks.get(o, {}).get("xyz"), views) \
                    else "unobserved"
        fresh = {o: round(float(t) - self.last_detected_t[o], 3) for o in self.objects}
        self.last = {"t": float(t), "instances": inst, "identified": identified, "ambiguous": amb, "state": state,
                     "age_s": fresh, "views": [v["view"] for v in views]}
        self.diag.append({"t": round(float(t), 3), "tag": tag, "views": [v["view"] for v in views],
                          "n_instances": len(inst), "ambiguous": [a["candidates"] for a in amb], "state": dict(state),
                          "objects": dict(objs), "human": dict(human), "age_s": fresh,
                          "a5": {z: {k: agg[z].get(k) for k in ("value", "score", "sub_reason")} for z in agg}})
        return {"t": round(float(t), 3), "tag": tag, "tier": self.tier, "human": human, "objects": objs,
                "object_state": state}
