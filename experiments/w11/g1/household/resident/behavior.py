"""ResidentBehavior: private intentions and decisions of the scripted resident (embodied-v0-g1).

Exogenous intentions (scenario, theta, duration draws u1 / p / u2 / c) are drawn ONCE from the `intentions` RNG stream
at construction, so they are identical across robot policies for a (scenario, seed). Decisions per tick depend on
those intentions, the resident's memory and the actual outcomes of its own previous actions (intention != outcome).

Per tick the resident changes zone at most once and performs at most one manipulation (take / put / take+put
relocation at one zone); inspections at the current zone are counted but take no extra tick.
Scenarios
  S-Finish         fetch from L4 -> use u1 -> put DESK_FLOOR (activity done, released) -> AWAY -> cleanup at +c
  S-Pause-visible  fetch -> use u1 -> put DESK_FLOOR (parked, commitment active) -> stay at DESK (not holding) p ticks
                   -> resume: access at remembered placement -> use u2 -> put DESK_FLOOR (released) -> AWAY -> cleanup
  S-Pause-away     as S-Pause-visible, but the pause is spent in AWAY
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

SCENARIOS = ("S-Finish", "S-Pause-visible", "S-Pause-away")
STREAMS = ("intentions", "observations", "policy", "outcomes")


def rng_streams(seed: int) -> dict:
    return {name: np.random.default_rng(s) for name, s in zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS)))}


class ResidentBehavior:
    def __init__(self, scenario: str, rcfg: dict, rng_intentions: np.random.Generator) -> None:
        assert scenario in SCENARIOS, scenario
        lo_hi = lambda k: (int(rcfg[k][0]), int(rcfg[k][1]) + 1)  # noqa: E731  inclusive U{a..b}
        d = {"u1": int(rng_intentions.integers(*lo_hi("use_ticks"))),
             "p": int(rng_intentions.integers(*lo_hi("pause_ticks"))),
             "u2": int(rng_intentions.integers(*lo_hi("use_ticks"))),
             "c": int(rng_intentions.integers(*lo_hi("cleanup_delay_ticks")))}
        self.scenario, self.obj = scenario, rcfg["active_object"]
        self.theta = dict(rcfg["theta"])
        self.layers_order = ["L4", "L3", "L2"]
        self.self_cleanup = bool(rcfg["self_cleanup"])
        self.intentions = {"scenario": scenario, "profile": rcfg["profile"], "object": self.obj,
                           "theta": self.theta, "durations": d}
        self.d = d
        self.phase, self.left, self.mark = "fetch", 0, None
        self.search_done: list[str] = []
        self.search_purpose: str | None = None
        self.committed = False          # activity commitment active (private; evaluator reads it)
        self.released_at: int | None = None

    def intention_sha(self) -> str:
        return hashlib.sha256(json.dumps(self.intentions, sort_keys=True).encode()).hexdigest()

    # ------------------------------------------------------------------ search order (no global knowledge)
    def _search_list(self, memory) -> list[str]:
        order = []
        rem = memory.remembered(self.obj)
        for p in (rem if rem not in (None, "HELD") else None, self.theta[self.obj], *self.layers_order, "DESK_FLOOR"):
            if p is not None and p not in order and p not in self.search_done:
                order.append(p)
        return order

    @staticmethod
    def _zone_of(p: str) -> str:
        return "DESK" if p == "DESK_FLOOR" else "SHELF_SIDE"

    def _search_intent(self, memory, purpose: str) -> dict:
        order = self._search_list(memory)
        if not order:
            return {"zone": "AWAY", "kind": "idle", "obj": self.obj, "purpose": f"{purpose}_gave_up", "targets": []}
        z = self._zone_of(order[0])
        targets = [p for p in order if self._zone_of(p) == z]
        kind = "check_then_relocate" if purpose == "cleanup_search" else "take"
        return {"zone": z, "kind": kind, "obj": self.obj, "purpose": purpose, "targets": targets,
                "theta": self.theta[self.obj] if purpose == "cleanup_search" else None}

    # ------------------------------------------------------------------ decide
    def decide(self, t: int, memory) -> dict:
        o, ph = self.obj, self.phase
        if ph == "fetch":
            return {"zone": "SHELF_SIDE", "kind": "take", "obj": o, "purpose": "fetch",
                    "targets": [memory.remembered(o)]}
        if ph in ("use1", "use2"):
            return {"zone": "DESK", "kind": "use", "obj": o, "purpose": ph, "targets": []}
        if ph in ("put1", "put2"):
            return {"zone": "DESK", "kind": "put", "obj": o, "purpose": ph, "targets": ["DESK_FLOOR"]}
        if ph == "pause":
            z = "DESK" if self.scenario == "S-Pause-visible" else "AWAY"
            return {"zone": z, "kind": "idle", "obj": o, "purpose": "pause", "targets": []}
        if ph == "resume":
            rem = memory.remembered(o)
            return {"zone": self._zone_of(rem) if rem not in (None, "HELD") else "DESK", "kind": "take", "obj": o,
                    "purpose": "access", "targets": [rem] if rem not in (None, "HELD") else []}
        if ph == "access_search":
            return self._search_intent(memory, "retrieve")
        if ph == "away_wait":
            return {"zone": "AWAY", "kind": "idle", "obj": o, "purpose": "away", "targets": []}
        if ph == "cleanup":
            rem = memory.remembered(o)
            if rem in (None, "HELD"):
                self.phase = "cleanup_search"
                return self._search_intent(memory, "cleanup_search")
            return {"zone": self._zone_of(rem), "kind": "take", "obj": o, "purpose": "cleanup_pickup", "targets": [rem]}
        if ph == "cleanup_put":
            return {"zone": "SHELF_SIDE", "kind": "put", "obj": o, "purpose": "cleanup_put",
                    "targets": [self.theta[o]]}
        if ph == "cleanup_search":
            return self._search_intent(memory, "cleanup_search")
        return {"zone": "AWAY", "kind": "idle", "obj": o, "purpose": "done", "targets": []}

    # ------------------------------------------------------------------ update from ACTUAL outcome
    def update(self, out: dict) -> None:
        ph, t = self.phase, out["tick"]
        took, put = out.get("took"), out.get("put")
        insp = [p for p, _ in out.get("inspected", [])]
        if ph == "fetch":
            if took:
                self.committed, self.phase, self.left = True, "use1", self.d["u1"]
            else:
                self.phase, self.search_done = "access_search", insp
        elif ph in ("use1", "use2"):
            self.left -= 1
            if self.left <= 0:
                self.phase = "put1" if ph == "use1" else "put2"
        elif ph == "put1" and put:
            if self.scenario == "S-Finish":
                self._release(t)
            else:
                self.phase, self.left = "pause", self.d["p"]
        elif ph == "put2" and put:
            self._release(t)
        elif ph == "pause":
            self.left -= 1
            if self.left <= 0:
                self.phase = "resume"
        elif ph in ("resume", "access_search"):
            if took:
                self.phase, self.left, self.search_done = "use2", self.d["u2"], []
            else:
                self.search_done = self.search_done + insp
                self.phase = "access_search"
                if out.get("purpose", "").endswith("_gave_up"):
                    self.phase = "done"
        elif ph == "away_wait":
            if self.self_cleanup and t + 1 >= self.released_at + self.d["c"]:
                self.phase = "cleanup"
        elif ph == "cleanup":
            if took:
                self.phase = "cleanup_put"
            else:
                self.phase, self.search_done = "cleanup_search", insp
        elif ph == "cleanup_put" and put:
            self.phase = "done"
        elif ph == "cleanup_search":
            if out.get("found_at_theta") or out.get("relocated") or out.get("purpose", "").endswith("_gave_up"):
                self.phase = "done"
            elif took:
                self.phase = "cleanup_put"
            else:
                self.search_done = self.search_done + insp

    def _release(self, t: int) -> None:
        self.committed, self.released_at, self.phase = False, t, "away_wait"
        if self.self_cleanup and self.d["c"] <= 1:
            self.phase = "cleanup"
