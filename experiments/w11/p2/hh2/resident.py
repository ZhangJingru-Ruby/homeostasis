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
    meta: dict | None = None         # P4 WP3 opt-in access-chain annotation (absent in legacy records)

    def record(self) -> dict:
        r = {"prim": self.prim, "category": self.category, "obj": self.obj, "activity": self.activity,
             "t_start": round(self.t_start, 3), "t_end": round(self.t_end, 3), "duration_s": round(self.duration, 3),
             "formula": self.formula, "zone_from": self.zone_from, "zone_to": self.zone_to,
             "placement": self.placement, "distance_m": round(self.distance_m, 3),
             "success": bool(self.outcome.get("ok", True)), "outcome": self.outcome}
        if self.meta:
            r["meta"] = self.meta
        return r


class Resident:
    def __init__(self, profile, intentions: dict, world, binding, tm: TimeModel, awareness: str = "unaware",
                 rng=None, cleanup_reaction: str = "search", search_model: str = "memory_first",
                 search_cfg: dict | None = None, search_rng=None, trace_chains: bool = False,
                 witness_rule: str = "colocated", memory: dict | None = None, zone: str | None = None,
                 feedback=None) -> None:
        assert awareness in ("unaware", "witnessed", "informed")
        # Declared reaction when self-cleanup finds the object missing at the remembered placement (sensitivity,
        # Ruby go 2026-12-03): "search" (default, v1) = verification search (find); "trust" = assume it was put
        # away, believe it is at the habitual placement theta[0], stop (no find now; a later acquire may search).
        assert cleanup_reaction in ("search", "trust")
        self.cleanup_reaction = cleanup_reaction
        # P4 WP3 (versioned behavioural hypotheses; defaults = legacy p2-v1, byte-identical):
        #   search_model "memory_first" (legacy: remembered -> theta -> other placements zone-first, any context) |
        #   "context_v1" (START: habitual first; RESUME: remembered first; CLEANUP: legacy put_back; see acquire()).
        #   witness_rule "colocated" (legacy: resident's current zone in {source zone, dest zone}) | "colocated_idle"
        #   (candidate: additionally not mid-walk). memory/zone: carried state for continuous deployment (WP5).
        assert search_model in ("memory_first", "context_v1"), search_model
        assert witness_rule in ("colocated", "colocated_idle"), witness_rule
        self.search_model, self.search_cfg = search_model, {"recent_s": None, "fallback": "zone_order",
                                                            **(search_cfg or {})}
        self.search_rng, self.trace_chains, self.witness_rule = search_rng, trace_chains, witness_rule
        self.feedback = feedback                # P4 WP4 resident-side FeedbackModel (private), or None
        self._meta: dict | None = None
        self.chains: list[dict] = []
        self.mem_log: list[dict] = []           # memory provenance: own_action | inspection | witnessed | informed | ...
        self.witness_log: list[dict] = []
        self.rng = rng                         # resident-outcomes stream (endogenous draws, e.g. correction)
        self.p, self.it, self.w, self.b, self.tm = profile, intentions, world, binding, tm
        self.awareness = awareness
        self.zone = zone or profile.start_zone
        self.memory: dict[str, str | None] = dict(memory) if memory is not None else \
            {o: pl for o, (pl, _) in profile.reset.items()}
        self.memory_init = dict(self.memory)          # what the resident believed at session start (own knowledge)
        # time of the last memory update; carried memory (continuous deployment) is from an earlier session -> stale
        self.mem_t: dict[str, float] = {o: (0.0 if memory is None else -1e9) for o in self.memory}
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

    def _mem(self, obj: str, value, source: str) -> None:
        self.memory[obj] = value
        self.mem_t[obj] = self.t
        self.mem_log.append({"t": round(self.t, 3), "obj": obj, "value": value, "source": source})

    # ================================================================== awareness hook (called by the episode loop)
    def on_robot_move(self, report: dict, t: float) -> None:
        """Physical co-location only (witnessed) or the explicit informed diagnostic; never a correctness label."""
        if not report.get("placed"):
            return
        src_zone = self.b.placement_zone(report["source"]) if report["source"] in self.b.placements else None
        dst_zone = self.b.placement_zone(report["dest"])
        walking = self.pending is not None and self.pending.prim == "navigate"
        coloc = self.zone in (src_zone, dst_zone)
        seen = coloc and (self.witness_rule == "colocated" or not walking)
        self.witness_log.append({"t": round(t, 3), "target": report["target"], "dest": report["dest"],
                                 "zone": self.zone, "colocated": coloc, "mid_walk": walking,
                                 "walk": [self.pending.zone_from, self.pending.zone_to] if walking else None,
                                 "rule": self.witness_rule, "awareness": self.awareness,
                                 "memory_updated": self.awareness == "informed" or (self.awareness == "witnessed" and seen)})
        if self.awareness == "informed" or (self.awareness == "witnessed" and seen):
            self.t_save, self.t = self.t, t
            self._mem(report["target"], report["dest"], "informed" if self.awareness == "informed" else "witnessed")
            self.t = self.t_save
        if self.feedback is not None:
            self.feedback.on_robot_move(self, report, t, witnessed=self.awareness == "witnessed" and seen)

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
                             activity=act, zone_from=z0, zone_to=zone, distance_m=d, effect=eff,
                             meta=self._meta and dict(self._meta)))

    def look(self, obj: str, placement: str, cat: str, act: str | None = None):
        assert self.b.placement_zone(placement) == self.zone, (placement, self.zone)

        def eff(t):
            present = self.w.placement_of(obj) == placement
            seen = [o for o in self.w.objects if o not in self.holding and self.w.placement_of(o) == placement]
            for o in seen:
                self._mem(o, placement, "inspection")
            if not present and self.memory.get(obj) == placement:
                self._mem(obj, None, "inspection(absent)")
            return {"ok": present, "present": present, "seen": seen}
        return (yield Action("inspect", cat, self.tm.t_inspect_s, f"t_inspect {self.tm.t_inspect_s} s", obj=obj,
                             activity=act, zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff,
                             meta=self._meta and dict(self._meta)))

    def take(self, obj: str, placement: str, cat: str, act: str | None = None):
        def eff(t):
            if self.w.placement_of(obj) != placement or self.b.placement_zone(placement) != self.zone:
                return {"ok": False, "reason": "not_there"}
            self.w.resident_take(obj, t)
            self.holding.append(obj)
            self._mem(obj, HELD, "own_action")
            return {"ok": True}
        return (yield Action("take", cat, self.tm.t_take_s, f"t_take {self.tm.t_take_s} s", obj=obj, activity=act,
                             zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff,
                             meta=self._meta and dict(self._meta)))

    def put(self, obj: str, placement: str, cat: str, act: str | None = None, slot: str | None = None,
            avoid_region: str | None = None):
        def eff(t):
            s = self.w.free_slot(placement, prefer=slot, avoid_region=avoid_region)
            if s is None:
                return {"ok": False, "reason": "no_free_slot"}
            self.w.resident_put(obj, placement, s, t)
            self.holding.remove(obj)
            self._mem(obj, placement, "own_action")
            return {"ok": True, "slot": s}
        return (yield Action("put_down", cat, self.tm.t_put_s, f"t_put {self.tm.t_put_s} s", obj=obj, activity=act,
                             zone_from=self.zone, zone_to=self.zone, placement=placement, effect=eff,
                             meta=self._meta and dict(self._meta)))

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

    def _tag(self, cid, role: str) -> None:
        self._meta = None if cid is None else {"chain": cid, "role": role}

    def expected_order(self, obj: str, ctx: str) -> list[str]:
        """context_v1: locations the resident EXPECTS before inspecting (first = the expectation).
        START  habitual theta(o, c) first, then the remembered placement (a recent own memory, if `recent_s` is set,
               is searched first); RESUME remembered first, then habitual. Memory is placement-level."""
        rem = self.memory.get(obj)
        rem_l = [rem] if rem not in (None, HELD) else []
        hab = self.p.theta(obj, self.context())
        recent = self.search_cfg.get("recent_s")
        rem_recent = bool(rem_l) and recent is not None and (self.t - self.mem_t.get(obj, -1e18)) <= float(recent)
        order = rem_l + hab if (ctx == "RESUME" or rem_recent) else hab + rem_l
        out = []
        for q in order:
            if q not in out:
                out.append(q)
        return out

    def fallback_order(self, exclude=()) -> list[str]:
        """Plausible alternatives = the household's declared placements (known to the resident), never true state:
        `zone_order` (legacy deterministic: current zone first, then name) or `random` (seeded search_rng)."""
        cands = [q for q in sorted(self.b.placements, key=lambda q: (self.b.placement_zone(q) != self.zone, q))
                 if q not in exclude]
        if self.search_cfg.get("fallback") == "random" and self.search_rng is not None and cands:
            cands = [cands[i] for i in self.search_rng.permutation(len(cands))]
        return cands

    def acquire(self, act: str, obj: str, nominal: str = "activity", ctx: str = "START"):
        """Get `obj` into hand. Returns 'nominal' | 'searched' | 'not_found'.
        memory_first (legacy p2-v1, `ctx` ignored): remembered placement (nominal), then search (find) + take (retrieve).
        context_v1: expected_order(ctx) -- the first inspected placement is the expectation (nominal); every further
        inspection is search (find), then fallback_order(); no placement is inspected twice."""
        if obj in self.holding:
            return "nominal"
        cid, n0 = None, len(self.records)
        if self.trace_chains:
            cid = len(self.chains)
            self.chains.append({"chain": cid, "obj": obj, "activity": act, "ctx": ctx, "model": self.search_model,
                                "memory_before": self.memory.get(obj), "t0": round(self.t, 3)})
        try:
            if self.search_model == "memory_first":
                out = yield from self._acquire_memory_first(act, obj, nominal, cid)
            else:
                out = yield from self._acquire_context(act, obj, nominal, ctx, cid)
        finally:
            self._meta = None
        if cid is not None:
            self._close_chain(cid, n0, out)
        if self.feedback is not None:
            looks = [r for r in self.records[n0:] if r["prim"] == "inspect" and r["obj"] == obj]
            found = next((r["placement"] for r in self.records[n0:] if r["prim"] == "take" and r["obj"] == obj
                          and r["success"]), None)
            self.feedback.on_access(self, act, obj, ctx, out, looks, found)
        return out

    def _acquire_memory_first(self, act, obj, nominal, cid):
        tried = []
        rem = self.memory.get(obj)
        if rem not in (None, HELD):
            self._tag(cid, "expected")
            yield from self.go(self.b.placement_zone(rem), nominal, act)
            o = yield from self.look(obj, rem, nominal, act)
            tried.append(rem)
            self._tag(cid, "correct")
            yield from self.maybe_correct(act, [x for x in o.get("seen", []) if x != obj], rem)
            if o.get("present"):
                self._tag(cid, "take_expected")
                t = yield from self.take(obj, rem, nominal, act)
                if t.get("ok"):
                    return "nominal"
        while True:
            order = self.search_order(obj, exclude=tried)
            if not order:
                return "not_found"
            q = order[0]
            self._tag(cid, "search")
            yield from self.go(self.b.placement_zone(q), "find", act)
            o = yield from self.look(obj, q, "find", act)
            tried.append(q)
            self._tag(cid, "correct")
            yield from self.maybe_correct(act, [x for x in o.get("seen", []) if x != obj], q)
            if o.get("present"):
                self._tag(cid, "take_found")
                t = yield from self.take(obj, q, "retrieve", act)
                if t.get("ok"):
                    return "searched"

    def _acquire_context(self, act, obj, nominal, ctx, cid):
        tried, first, k = [], self.expected_order(obj, ctx), 0
        while True:
            if first:
                q = first.pop(0)
                if q in tried:
                    continue
            else:
                order = self.fallback_order(exclude=tried)
                if not order:
                    return "not_found"
                q = order[0]
            expected = k == 0
            cat = nominal if expected else "find"
            self._tag(cid, "expected" if expected else "search")
            yield from self.go(self.b.placement_zone(q), cat, act)
            o = yield from self.look(obj, q, cat, act)
            tried.append(q)
            k += 1
            self._tag(cid, "correct")
            yield from self.maybe_correct(act, [x for x in o.get("seen", []) if x != obj], q)
            if o.get("present"):
                self._tag(cid, "take_expected" if expected else "take_found")
                t = yield from self.take(obj, q, nominal if expected else "retrieve", act)
                if t.get("ok"):
                    return "nominal" if expected else "searched"

    def _close_chain(self, cid: int, n0: int, out: str) -> None:
        """Access-chain summary (diagnostic; records keep their frozen categories)."""
        recs = [r for r in self.records[n0:] if (r.get("meta") or {}).get("chain") == cid]
        looks = [r for r in recs if r["prim"] == "inspect"]
        c = self.chains[cid]
        c.update(t1=round(self.t, 3), outcome=out, expected=looks[0]["placement"] if looks else None,
                 inspections=[{"placement": r["placement"], "t": r["t_end"], "present": r["outcome"].get("present"),
                               "role": r["meta"]["role"], "category": r["category"]} for r in looks],
                 found_at=next((r["placement"] for r in recs if r["prim"] == "take" and r["success"]), None),
                 walk_m=round(sum(r["distance_m"] for r in recs), 3),
                 by_role_s={k: round(sum(r["duration_s"] for r in recs if r["meta"]["role"] == k), 3)
                            for k in sorted({r["meta"]["role"] for r in recs})},
                 by_category_s={k: round(sum(r["duration_s"] for r in recs if r["category"] == k), 3)
                                for k in sorted({r["category"] for r in recs})},
                 expected_failed=bool(looks) and not looks[0]["outcome"].get("present"),
                 expected_failed_s=round(sum(r["duration_s"] for r in recs if r["meta"]["role"] == "expected")
                                         if looks and not looks[0]["outcome"].get("present") else 0.0, 3))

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
                self._mem(obj, self.p.theta(obj, ctx)[0], "assumption(trust)")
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
        if self.feedback is not None:
            self.feedback.on_cleanup_found(self, act, obj, found_at, how)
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
