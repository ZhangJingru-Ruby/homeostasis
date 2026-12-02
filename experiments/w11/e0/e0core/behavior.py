"""ResidentBehaviorE0 / ResidentMemoryE0: E0 resident (DESIGN §1, §5, §6), subclasses of the frozen G1 classes.

Shared phases (fetch, use, put, pause, resume, access search, cleanup, cleanup search) run through the G1 code
unchanged. E0 adds: explicit durations; S-Finish-linger (released, stays at DESK for l ticks); S-Away-Release (parked,
silent end_in_place release s ticks into the absence, never resumes); sequential activities on one object (ids
`cube1#k`); R2 corrective relocation after a *learned* off-theta placement of a released object (q = 1.0); R3
believed-tidy cleanup skip. Inputs are intentions, the resident's own memory and the outcomes of its own actions;
nothing from the robot policy, observer, public history or evaluator is imported here (test_e0_info).
"""

from __future__ import annotations

import hashlib
import json

from household.resident.behavior import ResidentBehavior
from household.resident.memory import ResidentMemory

RESIDENT_PLACEMENTS = ("DESK_FLOOR", "L2", "L3", "L4")
NON_ACTIVITY = ("pre", "away_wait", "done")


class ResidentBehaviorE0(ResidentBehavior):
    def __init__(self, activities: list[dict], rcfg: dict, obj: str = "cube1", rules: dict | None = None,
                 intentions: dict | None = None) -> None:
        # G1's __init__ draws durations from an RNG; E0 durations are explicit, so the attributes are set here.
        self.obj = obj
        self.theta = dict(rcfg["theta"])
        self.layers_order = ["L4", "L3", "L2"]
        self.self_cleanup = bool(rcfg["self_cleanup"])
        self.rules = {"corrective_q": 1.0, "believed_tidy_skip": True, **(rules or {})}
        self.activities = [dict(a) for a in activities]
        self.intentions = intentions or {"profile": "e0-explicit", "object": obj, "theta": self.theta,
                                         "activities": [{k: a[k] for k in ("id", "family", "durations", "start")}
                                                        for a in self.activities]}
        self.k = -1
        self.scenario, self.d, self.activity_id = None, {}, None
        self.phase, self.left, self.mark = "pre", 0, None
        self.search_done: list[str] = []
        self.search_purpose = None
        self.committed = False
        self.released_at: int | None = None
        self.pending_corrective: dict | None = None
        self.corrective_return: str | None = None
        self.log: list[dict] = []          # private event log (activity starts, releases, skips, correctives)
        if self.activities and self.activities[0]["start"] <= 0:
            self._start_next(0)

    @classmethod
    def compat(cls, g1_behavior: ResidentBehavior, rcfg: dict, rules: dict | None = None) -> "ResidentBehaviorE0":
        """G1 scenario with the G1-drawn durations; intentions dict identical to G1 (same intention_sha)."""
        d = dict(g1_behavior.d)
        act = {"id": "cube1#1", "family": g1_behavior.scenario, "durations": d, "start": 0, "params": {}}
        return cls([act], rcfg, g1_behavior.obj, rules, intentions=dict(g1_behavior.intentions))

    def intention_sha(self) -> str:
        return hashlib.sha256(json.dumps(self.intentions, sort_keys=True).encode()).hexdigest()

    # ------------------------------------------------------------------ helpers
    @property
    def family(self) -> str | None:
        return self.scenario

    def _start_next(self, t: int) -> None:
        self.k += 1
        a = self.activities[self.k]
        self.scenario, self.d, self.activity_id = a["family"], dict(a["durations"]), a["id"]
        self.phase, self.left, self.search_done = "fetch", 0, []
        self.committed, self.released_at = False, None
        if self.pending_corrective is not None:     # a notice never carries over into a new activity
            self.log.append({"tick": t, "event": "corrective_dropped", **self.pending_corrective})
            self.pending_corrective = None
        self.log.append({"tick": t, "event": "activity_start", "activity": self.activity_id})

    def _next_due(self, t: int) -> bool:
        return self.k + 1 < len(self.activities) and self.activities[self.k + 1]["start"] <= t

    def _post_release_zone(self, t: int) -> tuple[str, str]:
        if self.scenario == "S-Finish-linger" and self.released_at is not None and t <= self.released_at + self.d["l"]:
            return "DESK", "linger"
        return "AWAY", "away" if self.phase == "away_wait" else "done"

    def _release(self, t: int, cause: str = "put_release") -> None:
        super()._release(t)
        self.log.append({"tick": t, "event": "release", "activity": self.activity_id, "cause": cause})

    def notice(self, obj: str, placement: str | None, source: str, t: int) -> None:
        """R2 trigger: the resident LEARNED (witnessed / informed / own inspection) that `obj` is at `placement`.
        Initial knowledge and the resident's own puts are not 'learning' and never trigger R2."""
        if (obj == self.obj and placement in RESIDENT_PLACEMENTS and placement != self.theta[obj]
                and not self.committed and self.phase in NON_ACTIVITY and self.rules["corrective_q"] >= 1.0):
            self.pending_corrective = {"obj": obj, "placement": placement, "source": source, "noticed_tick": t}

    # ------------------------------------------------------------------ decide
    def decide(self, t: int, memory) -> dict:
        o = self.obj
        if self.phase in ("pre", "done") and self._next_due(t):
            self._start_next(t)
        if self.pending_corrective is not None and self.phase in NON_ACTIVITY:
            pc, self.pending_corrective = self.pending_corrective, None
            self.corrective_return, self.phase = self.phase, "corrective"
            self.log.append({"tick": t, "event": "corrective_start", **pc})
            return {"zone": self._zone_of(pc["placement"]), "kind": "check_then_relocate", "obj": o,
                    "purpose": "corrective", "targets": [pc["placement"]], "theta": self.theta[o]}
        if self.phase == "corrective_put":
            return {"zone": self._zone_of(self.theta[o]), "kind": "put", "obj": o,
                    "purpose": "corrective_put", "targets": [self.theta[o]]}
        if (self.phase == "cleanup" and self.rules["believed_tidy_skip"]
                and memory.remembered(o) == self.theta[o]):
            self.phase = "done"
            self.log.append({"tick": t, "event": "cleanup_skipped_believed_tidy", "activity": self.activity_id})
            z, _ = self._post_release_zone(t)
            return {"zone": z, "kind": "idle", "obj": o, "purpose": "cleanup_skipped_believed_tidy", "targets": []}
        if self.phase in NON_ACTIVITY:
            z, purpose = self._post_release_zone(t)
            if self.phase == "pre":
                purpose = "pre"
            return {"zone": z, "kind": "idle", "obj": o, "purpose": purpose, "targets": []}
        return super().decide(t, memory)

    # ------------------------------------------------------------------ update from ACTUAL outcome
    def update(self, out: dict) -> None:
        ph, t = self.phase, out["tick"]
        if ph == "corrective":
            if out.get("took"):
                self.phase = "corrective_put"
            else:   # relocated in one tick, found at theta, or not found: corrective over
                self.phase = self._after_corrective(t, out)
            return
        if ph == "corrective_put":
            if out.get("put"):
                self.phase = self._after_corrective(t, out)
            return
        if ph == "put1" and out.get("put"):
            if self.scenario in ("S-Finish", "S-Finish-linger"):
                self._release(t)
            elif self.scenario == "S-Away-Release":
                self.phase, self.left = "pause", self.d["s"]
            else:
                self.phase, self.left = "pause", self.d["p"]
            return
        if ph == "pause" and self.scenario == "S-Away-Release":
            self.left -= 1
            if self.left <= 0:
                self._release(t, cause="end_in_place")    # silent: no zone change, no resident action
            return
        if ph in ("pre", "done"):
            return
        super().update(out)

    def _after_corrective(self, t: int, out: dict) -> str:
        self.log.append({"tick": t, "event": "corrective_end", "relocated": bool(out.get("relocated") or out.get("put")),
                         "found_at_theta": bool(out.get("found_at_theta"))})
        back, self.corrective_return = self.corrective_return or "done", None
        if back == "away_wait" and self.self_cleanup and self.released_at is not None \
                and t + 1 >= self.released_at + self.d["c"]:
            return "cleanup"
        return back


class ResidentMemoryE0(ResidentMemory):
    """G1 memory + a source tag on every change: own_action / own_inspection / witnessed / informed."""

    def __init__(self, theta: dict, initial: dict) -> None:
        super().__init__(theta, initial)
        self.changes: list[dict] = []

    def _diff(self, before: dict, tick: int, source_of) -> None:
        for o in sorted(set(before) | set(self.last_known)):
            if before.get(o) != self.last_known.get(o):
                self.changes.append({"tick": tick, "obj": o, "from": before.get(o), "to": self.last_known.get(o),
                                     "source": source_of(o)})

    def update(self, outcome: dict) -> None:
        before = dict(self.last_known)
        super().update(outcome)
        acted = {outcome.get("took")} | ({outcome["put"][0]} if outcome.get("put") else set())
        self._diff(before, outcome["tick"], lambda o: "own_action" if o in acted else "own_inspection")

    def learn(self, obj: str, placement: str | None, source: str, tick: int) -> None:
        assert source in ("witnessed", "informed"), source
        before = dict(self.last_known)
        self.last_known[obj] = placement
        self._diff(before, tick, lambda o: source)
        self.log.append({"last_known": dict(self.last_known), "holding": self.holding, "source": source})
