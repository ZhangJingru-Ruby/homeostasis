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
    """SemanticTracker with time-bounded continuity. Wraps the frozen A4 Tracker without editing it.
    version "v1" (first P4 runs): continuity EXTENDED to tracks positively seen within cont_s even if missed at the
      previous capture, and RESTRICTED (N1 fix) for tracks seen at the previous capture but longer ago than cont_s.
    version "v2" (default since 2026-12-04 22:40 CST, after the WP1 replay showed wrong identities): no extension (A4 rule:
      seen at the previous capture, and <= cont_s ago) + a post-hoc CONSISTENCY check on every identity A4 proposes:
      a position match must agree with the track's known appearance and have no other unaccounted household track within
      the gate; an appearance match must have no other unaccounted household track whose appearance is compatible or
      unknown. Violation -> re-identify by appearance if exactly one candidate remains, else declare ambiguous."""

    def __init__(self, seeds: dict, cont_s: float = 90.0, t0: float = 0.0, version: str = "v2"):
        super().__init__(seeds)
        assert version in ("v1", "v2")
        self.cont_s, self.version = float(cont_s), version
        self.extend, self.consistency = version == "v1", version == "v2"
        self.household = set(seeds)
        self.REST_M = 0.05
        self.placement_fn = None                    # set by PerceptionCore: sensed placement of an instance position
        self.confirmed: set = set()
        self.n_consistency_fixes = 0
        self.last_pos_t = {o: float(t0) for o in seeds}

    def step_at(self, views, bgs, t: float):
        tr = self.tr
        saved = {}
        for k, v in tr.tracks.items():
            lt = self.last_pos_t.get(k)
            fresh = lt is not None and t - lt <= self.cont_s and v.get("status") != "ambiguous"
            unconfirmed_seed = k in self.household and k not in self.confirmed
            if fresh and v["last_seen"] != tr.t and (self.extend or unconfirmed_seed):
                # v2: only a declared S0 seed that was never confirmed keeps position continuity (<= cont_s after S0)
                saved[k] = v["last_seen"]
                v["last_seen"] = tr.t            # the A4 step increments t, so this reads as "seen last tick"
            elif not fresh and v["last_seen"] == tr.t:
                # fix (WP2 control N1, 2026-12-04): the frozen tick rule would treat a track seen at the previous tick
                # as continuous however long ago that tick was (300 s lookalike swap -> wrong object moved).
                saved[k] = v["last_seen"]
                v["last_seen"] = tr.t - 10 ** 6
        snap = {k: {kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in v.items()} for k, v in tr.tracks.items()}
        for k, old in saved.items():
            snap[k]["last_seen"] = old
        out = self.step(views, bgs, gap=False)
        if self.consistency:
            out = self._consistency(out, snap)
        seen = {r["label"] for r in out if r["how"] in ("position", "appearance")}
        for k, old in saved.items():
            if k not in seen and tr.tracks[k]["last_seen"] != tr.t:
                tr.tracks[k]["last_seen"] = old
        for k in seen:
            self.last_pos_t[k] = float(t)
            self.confirmed.add(k)
        return out


    def _consistency(self, out, snap):
        P, tr = self.ct.P, self.tr

        def app_of(r):
            dets = r.get("_dets") or []
            w = np.array([d["n_px"] for d in dets], float)
            return np.average([d["app"] for d in dets], 0, w) if dets else None

        def known(a):
            return a is not None and np.all(np.isfinite(a))
        ident = {r["label"] for r in out if r["how"] in ("position", "appearance")}
        # v2.2 (2026-12-04 23:20 CST, WP1 replay lookalike 5 s stream): an OFF-SUPPORT instance (in a hand / in the air)
        # never consumes a household identity -- objects swap in the hand between captures. Release it first.
        released = []
        if self.placement_fn is not None:
            keep = []
            for r in out:
                k = r["label"]
                if r["how"] in ("position", "appearance") and k in self.household and \
                        self.placement_fn(r["xyz"]) == "OTHER":
                    tr.tracks[k].update({kk: snap[k][kk] for kk in ("xyz", "app", "last_seen", "status")})
                    ident.discard(k)
                    released.append(k)
                    self.n_consistency_fixes += 1
                    keep.append({**r, "label": f"offsupport:{k}", "how": "off_support",
                                 "consistency": f"released {k} (off-support instance)"})
                else:
                    keep.append(r)
            out = keep
        res = []
        for r in out:
            k = r["label"]
            if r["how"] == "new" and released and self.placement_fn is not None and \
                    self.placement_fn(r["xyz"]) != "OTHER":
                a = app_of(r)
                cands = [j for j in self.household if j not in ident and (not known(snap[j]["app"]) or
                         (a is not None and np.abs(a - snap[j]["app"]).max() < P["app_tol"]))]
                if len(cands) == 1:
                    tr.tracks[cands[0]].update(xyz=np.asarray(r["xyz"], float), app=a, last_seen=tr.t, status="tracked")
                    ident.add(cands[0])
                    res.append({**r, "label": cands[0], "how": "appearance", "consistency": "reassigned after release"})
                    continue
                if len(cands) > 1:
                    for j in cands:
                        tr.tracks[j].update(last_seen=tr.t, status="ambiguous")
                    res.append({**r, "label": "|".join(sorted(cands)), "how": "ambiguous",
                                "consistency": f"ambiguous after release {sorted(cands)}"})
                    continue
            if r["how"] not in ("position", "appearance") or k not in self.household:
                res.append(r)
                continue
            a, xyz = app_of(r), np.asarray(r["xyz"], float)
            others = [j for j in self.household if j != k and j not in ident]
            if r["how"] == "position":
                bad_app = known(snap[k]["app"]) and a is not None and np.abs(a - snap[k]["app"]).max() >= P["app_tol"]
                comp = [j for j in others if np.linalg.norm(np.asarray(snap[j]["xyz"], float) - xyz) < P["gate_m"]]
                # rest rule (v2.1, 2026-12-04 23:10 CST): an object at rest does not move by itself; a position match that
                # moved more than REST_M (above the viewpoint-dependent centroid bias) was manipulated -> appearance only
                moved = np.linalg.norm(np.asarray(snap[k]["xyz"], float) - xyz) > self.REST_M
                if moved:
                    comp = comp + ["MOVED"]
                if not bad_app and not comp:
                    res.append(r)
                    continue
            else:
                comp = [j for j in others if not known(snap[j]["app"]) or
                        (a is not None and np.abs(a - snap[j]["app"]).max() < P["app_tol"])]
                bad_app = False
                if not comp:
                    res.append(r)
                    continue
            # violation: candidates = household tracks not identified elsewhere whose appearance is compatible/unknown
            cands = [j for j in [k] + others if not known(snap[j]["app"]) or
                     (a is not None and np.abs(a - snap[j]["app"]).max() < P["app_tol"])]
            if "MOVED" in comp and len(cands) == 1 and cands[0] == k and not known(snap[k]["app"]):
                cands = [k] + [j for j in others]          # moved and nothing distinguishes it: keep all candidates
            self.n_consistency_fixes += 1
            tr.tracks[k].update({kk: snap[k][kk] for kk in ("xyz", "app", "last_seen", "status")})
            if len(cands) == 1 and cands[0] != k:
                j = cands[0]
                tr.tracks[j].update(xyz=xyz, app=a, last_seen=tr.t, status="tracked")
                res.append({**r, "label": j, "how": "appearance", "consistency": f"relabelled {k}->{j}"})
                ident.add(j)
            elif len(cands) == 1:
                tr.tracks[k].update(xyz=xyz, app=a, last_seen=tr.t, status="tracked")
                res.append({**r, "consistency": "kept (only compatible candidate)"})
            else:
                cs = sorted(set(c for c in cands if c != "MOVED") | ({k} if not bad_app else set()))
                for j in cs:
                    tr.tracks[j].update(last_seen=tr.t, status="ambiguous")
                res.append({**r, "label": "|".join(cs), "how": "ambiguous", "consistency": f"ambiguous {cs}"})
            ident.discard(k)
        return res


class PerceptionCore:
    """views of ONE capture instant -> hh2 observation schema (+ object_state, freshness, diagnostics)."""

    def __init__(self, binding, s0: dict, zones: dict, bgs: dict, tier: str, cont_s: float = 90.0,
                 tracker_version: str = "v2") -> None:
        import human_detector as hd
        self.b, self.hd, self.zones, self.bgs, self.tier = binding, hd, zones, bgs, tier
        self.params = json.loads(A5_PARAMS.read_text())["params"]
        self.objects = list(s0)
        self.tracker = TimedTracker({o: binding.resting_pose(pl, s)[:3] for o, (pl, s) in s0.items()}, cont_s=cont_s,
                                    version=tracker_version)
        self.tracker.placement_fn = lambda xyz: sensed_placement(binding, xyz)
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
