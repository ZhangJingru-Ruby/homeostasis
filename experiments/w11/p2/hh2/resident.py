"""Resident (components 3-5): ResidentController (private decisions, activity programs, per-object commitments, memory)
+ HumanExecutor (primitive feasibility, effects, action-time records) + embodiment hooks.

Time semantics. The resident is ONE agent executing primitives sequentially on the household clock. A primitive is
decided at its start time with the resident's knowledge at that time and takes effect at its end time; feasibility is
checked against the ACTUAL world at the end time (so a robot MOVE between start and end is encountered, not foreseen).
Durations come from TimeModel (declared, uncalibrated) and are recorded with their formula.

Information boundary. Reads: profile (own), intentions (own), memory (own), what it LOOKS at (one placement at its
current zone, cost t_inspect), what it holds. Never reads the robot policy, PublicHistory, belief, evaluator, or any
robot-correctness label. The only robot information it can get is physical co-location at MOVE time (awareness
"witnessed") or the explicit "informed" diagnostic condition; default "unaware".

Effort categories (W07 eq. 1): find (searching: walks + inspections after an expectation failed), retrieve (taking a
found object and bringing it back to where it is needed), clear (removing obstructions from a required region), recover
(relocating a released object found at a non-acceptable placement). Reported separately, NOT in eq. 1: tidy (habitual
put-back of own released objects), activity (nominal program actions), idle (waiting / away).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .world import HELD

EFFORT_CATS = ("find", "retrieve", "clear", "recover")
OTHER_CATS = ("tidy", "activity", "idle")


@dataclass
class TimeModel:
    v_walk_mps: float = 1.0
    t_inspect_s: float = 4.0
    t_take_s: float = 3.0
    t_put_s: float = 3.0
    source: str = "declared"

    @classmethod
    def from_dict(cls, d: dict) -> "TimeModel":
        return cls(**{k: d[k] for k in ("v_walk_mps", "t_inspect_s", "t_take_s", "t_put_s", "source") if k in d})


@dataclass
class Action:
    prim: str
    category: str
    duration: float
    formula: str
    obj: str | None = None
    activity: str | None = None
    zone_from: str | None = None
    zone_to: str | None = None
    placement: str | None = None
    distance_m: float = 0.0
    effect: object = None            # callable(t_end) -> outcome dict
    t_start: float = 0.0
    t_end: float = 0.0
    outcome: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {"prim": self.prim, "category": self.category, "obj": self.obj, "activity": self.activity,
                "t_start": round(self.t_start, 3), "t_end": round(self.t_end, 3), "duration_s": round(self.duration, 3),
                "formula": self.formula, "zone_from": self.zone_from, "zone_to": self.zone_to,
                "placement": self.placement, "distance_m": round(self.distance_m, 3),
                "success": bool(self.outcome.get("ok", True)), "outcome": self.outcome}


class Resident:
    def __init__(self, profile, intentions: dict, world, binding, tm: TimeModel, awareness: str = "unaware",
                 rng=None, cleanup_reaction: str = "search") -> None:
        assert awareness in ("unaware", "witnessed", "informed")
        # Declared reaction when self-cleanup finds the object missing at the remembered placement (sensitivity,
        # Ruby go 2026-12-03): "search" (default, v1) = verification search (find); "trust" = assume it was put
        # away, believe it is at the habitual placement theta[0], stop (no find now; a later acquire may search).
        assert cleanup_reaction in ("search", "trust")
        self.cleanup_reaction = cleanup_reaction
        self.rng = rng                         # resident-outcomes stream (endogenous draws, e.g. correction)
        self.p, self.it, self.w, self.b, self.tm = profile, intentions, world, binding, tm
        self.awareness = awareness
        self.zone = profile.start_zone
        self.memory: dict[str, str | None] = {o: pl for o, (pl, _) in profile.reset.items()}
        self.holding: list[str] = []
        self.t = 0.0
        self.records: list[dict] = []
        self.events: list[dict] = []          # private activity events: start/step/suspend/resume/complete/abandon
        self.commit: dict[tuple, str] = {}    # (activity, obj) -> held | in_use | parked_needed | released
        self.commit_log: list[dict] = []
        self.active: dict[str, str] = {}      # activity id -> status (active | suspended | completed | abandoned)
        self.program_of: dict[str, str] = {}
        self.current_step: dict[str, str] = {}
        self.pending: Action | None = None
        self._last = None
        self._gen = self._main()
        self.finished = False
        self.zone_track: list[tuple] = [(0.0, self.zone, self.zone, 0.0)]   # (t_start, from, to, t_end) for rendering
        self.listeners: list = []             # evaluator snapshot hooks (called with household time)

    def _notify(self, t: float) -> None:
        for f in self.listeners:
            f(t)

    # ================================================================== clock
    def advance_to(self, T: float) -> list[dict]:
        """Execute every primitive that ends at or before T (in order). Returns the new action records."""
        new = []
        while not self.finished:
            if self.pending is None:
                try:
                    act = self._gen.send(self._last) if self._last is not None else next(self._gen)
                except StopIteration:
                    self.finished = True
                    break
                act.t_start, act.t_end = self.t, self.t + act.duration
                self.pending = act
            if self.pending.t_end > T + 1e-9:
                break
            a = self.pending
            a.outcome = (a.effect(a.t_end) if a.effect else {}) or {}
            self.t, self.pending = a.t_end, None
            self._last = a.outcome if a.outcome else {"ok": True}
            rec = a.record()
            self.records.append(rec)
            new.append(rec)
            self._notify(self.t)
        return new

    # ================================================================== private state helpers
    def context(self) -> str:
        live = [a for a, s in self.active.items() if s in ("active", "suspended")]
        return self.program_of[live[0]] if live else "default"

    def needed(self, obj: str) -> bool:
        return any(o == obj and s != "released" for (a, o), s in self.commit.items())

    def g(self, obj: str) -> int:
        """Resting-arrangement expectation applies (W07 eq. 5 g_t): object not held by the resident and not required
        by any unfinished activity. Private activity state only; independent of robot actions."""
        return int(obj not in self.holding and not self.needed(obj))

    def _set_commit(self, act: str, obj: str, state: str) -> None:
        self.commit[(act, obj)] = state
        self.commit_log.append({"t": round(self.t, 3), "activity": act, "obj": obj, "state": state})
        self._notify(self.t)

    def _event(self, act: str, kind: str, detail: str = "") -> None:
        self.events.append({"t": round(self.t, 3), "activity": act, "kind": kind, "detail": detail})
        if kind == "start":
            self.active[act] = "active"
        elif kind == "suspend":
            self.active[act] = "suspended"
        elif kind == "resume":
            self.active[act] = "active"
        elif kind in ("complete", "abandon"):
            self.active[act] = "completed" if kind == "complete" else "abandoned"
            for (a, o) in list(self.commit):
                if a == act and self.commit[(a, o)] != "released":
                    self._set_commit(act, o, "released")
        elif kind == "step":
            self.current_step[act] = detail
        self._notify(self.t)

    # ================================================================== awareness hook (called by the episode loop)
    def on_robot_move(self, report: dict, t: float) -> None:
        """Physical co-location only (witnessed) or the explicit informed diagnostic; never a correctness label."""
        if not report.get("placed"):
            return
        src_zone = self.b.placement_zone(report["source"]) if report["source"] in self.b.placements else None
        dst_zone = self.b.placement_zone(report["dest"])
        if self.awareness == "informed" or (self.awareness == "witnessed" and self.zone in (src_zone, dst_zone)):
            self.memory[report["target"]] = report["dest"]

    # ================================================================== primitives (generators: out = yield Action)
    def go(self, zone: str, cat: str, act: str | None = None):
        if zone == self.zone:
            return {"ok": True}
        d = self.b.route_length(self.zone, zone)
        z0 = self.zone

        def eff(t):
            self.zone_track.append((t - d / self.tm.v_walk_mps, z0, zone, t))
            self.zone = zone
            self.w.set_resident_zone(zone, t)
            for o in self.holding:
                self.w.resident_carry(o, zone, t)
            return {"ok": True}
        return (yield Action("navigate", cat, d / self.tm.v_walk_mps, f"route {d:.2f} m / v_walk {self.tm.v_walk_mps} m/s",
                             activity=act, zone_from=z0, zone_to=zone, distance_m=d, effect=eff))

    def look(self, obj: str, placement: str, cat: str, act: str | None = None):
        assert self.b.placement_zone(placement) == self.zone, (placement, self.zone)

        def eff(t):
            present = self.w.placement_of(obj) == placement
            seen = [o for o in self.w.objects if o not in self.holding and self.w.placement_of(o) == placement]
            for o in seen:
                self.memory[o] = placement
            if not present and self.memory.get(obj) == placement:
                self.memory[obj] = None
            return {"ok": present, "present": present, "seen": seen}
        return (yield Action("inspect", cat, self.tm.t_inspect_s, f"t_inspect {self.tm.t_inspect_s} s", obj=obj,
                             activity=act, zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff))

    def take(self, obj: str, placement: str, cat: str, act: str | None = None):
        def eff(t):
            if self.w.placement_of(obj) != placement or self.b.placement_zone(placement) != self.zone:
                return {"ok": False, "reason": "not_there"}
            self.w.resident_take(obj, t)
            self.holding.append(obj)
            self.memory[obj] = HELD
            return {"ok": True}
        return (yield Action("take", cat, self.tm.t_take_s, f"t_take {self.tm.t_take_s} s", obj=obj, activity=act,
                             zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff))

    def put(self, obj: str, placement: str, cat: str, act: str | None = None, slot: str | None = None,
            avoid_region: str | None = None):
        def eff(t):
            s = self.w.free_slot(placement, prefer=slot, avoid_region=avoid_region)
            if s is None:
                return {"ok": False, "reason": "no_free_slot"}
            self.w.resident_put(obj, placement, s, t)
            self.holding.remove(obj)
            self.memory[obj] = placement
            return {"ok": True, "slot": s}
        return (yield Action("put_down", cat, self.tm.t_put_s, f"t_put {self.tm.t_put_s} s", obj=obj, activity=act,
                             zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff))

    def use(self, act: str, dur: float, objs: list[str], label: str):
        return (yield Action("use", "activity", dur, f"drawn {label} duration (intentions)", obj=",".join(objs),
                             activity=act, zone_from=self.zone, zone_to=self.zone))

    def wait(self, dur: float, why: str, act: str | None = None):
        if dur <= 0:
            return {"ok": True}
        return (yield Action("wait", "idle", dur, f"drawn {why} duration (intentions)", activity=act,
                             zone_from=self.zone, zone_to=self.zone))

    # ================================================================== composite behaviours
    def search_order(self, obj: str, exclude=()) -> list[str]:
        order = []
        rem = self.memory.get(obj)
        cands = ([rem] if rem not in (None, HELD) else []) + self.p.theta(obj, "default") + \
                sorted(self.b.placements, key=lambda q: (self.b.placement_zone(q) != self.zone, q))
        for q in cands:
            if q not in order and q not in exclude:
                order.append(q)
        return order

    def acquire(self, act: str, obj: str, nominal: str = "activity"):
        """Get `obj` into hand. Nominal path: go to the remembered placement, look, take (category `nominal`).
        If it is not there: search (find) and take (retrieve). Returns 'nominal' | 'searched' | 'not_found'."""
        if obj in self.holding:
            return "nominal"
        tried = []
        rem = self.memory.get(obj)
        if rem not in (None, HELD):
            yield from self.go(self.b.placement_zone(rem), nominal, act)
            o = yield from self.look(obj, rem, nominal, act)
            tried.append(rem)
            yield from self.maybe_correct(act, [x for x in o.get("seen", []) if x != obj], rem)
            if o.get("present"):
                t = yield from self.take(obj, rem, nominal, act)
                if t.get("ok"):
                    return "nominal"
        while True:
            order = self.search_order(obj, exclude=tried)
            if not order:
                return "not_found"
            q = order[0]
            yield from self.go(self.b.placement_zone(q), "find", act)
            o = yield from self.look(obj, q, "find", act)
            tried.append(q)
            yield from self.maybe_correct(act, [x for x in o.get("seen", []) if x != obj], q)
            if o.get("present"):
                t = yield from self.take(obj, q, "retrieve", act)
                if t.get("ok"):
                    return "searched"

    def bring_to(self, act: str, obj: str, how: str, placement: str, slot: str | None, nominal: str = "activity",
                 avoid_region: str | None = None):
        cat = "retrieve" if how == "searched" else nominal
        yield from self.go(self.b.placement_zone(placement), cat, act)
        return (yield from self.put(obj, placement, cat, act, slot=slot, avoid_region=avoid_region))

    def clear_region(self, act: str, region: str, keep_held=()):
        """Footprint test of the required region (resident looks at it: one inspection); every overlapping resting
        object is removed: aside (free slot outside the region) or to its acceptable placement (profile rule)."""
        pl = self.b.clear_regions[region]["placement"]
        yield from self.go(self.b.placement_zone(pl), "activity", act)
        res = yield from self._region_look(act, region)
        cleared = []
        for obj in res["obstructions"]:
            if obj in keep_held:
                continue
            t = yield from self.take(obj, pl, "clear", act)
            if not t.get("ok"):
                continue
            if self.p.placement["clear_to"] == "aside" and self.w.free_slot(pl, avoid_region=region):
                yield from self.put(obj, pl, "clear", act, avoid_region=region)
            else:
                dest = self.p.theta(obj, self.context())[0]
                here = self.zone
                yield from self.go(self.b.placement_zone(dest), "clear", act)
                yield from self.put(obj, dest, "clear", act)
                yield from self.go(here, "clear", act)
            cleared.append(obj)
        return {"obstructions": res["obstructions"], "cleared": cleared}

    def _region_look(self, act, region):
        def eff(t):
            pl = self.b.clear_regions[region]["placement"]
            obs = self.b.obstructions(region, self.w.resting_footprints(pl))
            return {"ok": not obs, "obstructions": obs}
        return (yield Action("inspect_region", "activity", self.tm.t_inspect_s, f"t_inspect {self.tm.t_inspect_s} s",
                             activity=act, zone_from=self.zone, zone_to=self.zone,
                             placement=self.b.clear_regions[region]["placement"], effect=eff))

    def put_back(self, act: str, obj: str):
        """Habitual self-cleanup. Go to the remembered placement and look (tidy); if absent, search (find) without
        taking. Found at an acceptable placement -> nothing carried. Found where the resident left it -> carry to theta
        (tidy). Found at a non-acceptable placement the resident did not choose -> carry to theta (recover).
        cleanup_reaction "trust": absent at the remembered placement -> no search; memory := theta[0]."""
        ctx = self.context()
        tried, found_at, how = [], None, None
        rem = self.memory.get(obj)
        if rem not in (None, HELD):
            yield from self.go(self.b.placement_zone(rem), "tidy", act)
            o = yield from self.look(obj, rem, "tidy", act)
            tried.append(rem)
            if o.get("present"):
                found_at, how = rem, "nominal"
            elif self.cleanup_reaction == "trust":
                self.memory[obj] = self.p.theta(obj, ctx)[0]
                return "assumed_put_away"
        while found_at is None:
            order = self.search_order(obj, exclude=tried)
            if not order:
                return "not_found"
            q = order[0]
            yield from self.go(self.b.placement_zone(q), "find", act)
            o = yield from self.look(obj, q, "find", act)
            tried.append(q)
            if o.get("present"):
                found_at, how = q, "searched"
        if self.p.acceptable(obj, found_at, ctx):
            return "already_acceptable"
        cat = "tidy" if how == "nominal" else "recover"
        t = yield from self.take(obj, found_at, cat, act)
        if not t.get("ok"):
            return "lost_during_take"
        dest = self.p.theta(obj, ctx)[0]
        yield from self.go(self.b.placement_zone(dest), cat, act)
        yield from self.put(obj, dest, cat, act)
        return "put_back" if how == "nominal" else "recovered"

    def maybe_correct(self, act: str, seen: list[str], placement: str):
        """Recover: relocate released objects seen at a non-acceptable placement to an acceptable placement in the
        SAME zone (profile correct_prob; draw from the resident-outcomes RNG stream)."""
        for o in seen:
            rng_draw = float(self.rng.random()) if self.rng is not None else 0.0
            if self.needed(o) or o in self.holding or self.p.acceptable(o, placement, self.context()):
                continue
            dests = [q for q in self.p.theta(o, self.context()) if self.b.placement_zone(q) == self.zone]
            if not dests or rng_draw >= self.p.placement["correct_prob"]:
                continue
            t = yield from self.take(o, placement, "recover", act)
            if t.get("ok"):
                yield from self.put(o, dests[0], "recover", act)

    # ================================================================== main agenda
    def _main(self):
        from .activity import PROGRAMS
        for a in self.it["activities"]:
            yield from self.wait(max(0.0, a["onset_s"] - self.t), "onset")
            self.program_of[a["id"]] = a["program"]
            yield from PROGRAMS[a["program"]](self, a["id"], a["params"])
            if a["cleanup"]["do"]:
                yield from self.wait(a["cleanup"]["delay_s"], "cleanup delay", a["id"])
                for o in sorted({o for (x, o), s in self.commit.items() if x == a["id"] and s == "released"}):
                    rem = self.memory.get(o)
                    if rem is not None and rem != HELD and self.p.acceptable(o, rem, self.context()):
                        continue      # believes it is already acceptable: no action (believed-tidy skip)
                    yield from self.put_back(a["id"] + ":cleanup", o)
                yield from self.go(self.b.roles["away_zone"], "tidy", a["id"] + ":cleanup")
