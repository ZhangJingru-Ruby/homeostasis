"""HouseholdBelief (component 10, learner slot) + BeliefStore + the REFERENCE evidence accumulator.

This is a transparent testbed-validation mechanism (counts), NOT the proposed learning method. It reads typed public
events only (PublicHistory.events); it never sees profiles, intentions, commitments or evaluator output.

WHERE evidence: storage placements an object came to rest at after a non-robot relocation (resident put-backs and
corrections). Estimate = argmax count among robot-reachable destinations; no evidence -> None (caller uses the default).
WHEN evidence: "parked" intervals. Interval opens when the object is seen on the workspace and the resident is (or
becomes) not detected at the workspace zone; it closes as
  return   : the object is next seen WITH_RESIDENT / put down again on the workspace by a non-robot agent,
  put_back : the object is next seen relocated by a non-robot agent to a storage placement,
  censored : the robot moved it, or the episode ended (no_return_by_end recorded separately).
The gap (seconds since the resident left) is stored. P(return after elapsed e) = #returns with gap > e /
(#returns with gap > e + #put_backs + #no_return_by_end).
"""

from __future__ import annotations

import copy
from collections import Counter, defaultdict


class HouseholdBelief:
    def __init__(self, household_id: str, workspace: str = "WORKTOP", workspace_zone: str = "DESK") -> None:
        self.hid = household_id
        self.ws, self.wz = workspace, workspace_zone
        self.where: dict[str, Counter] = defaultdict(Counter)
        self.when: dict[str, dict] = defaultdict(lambda: {"returns": [], "put_back": 0, "no_return_by_end": 0,
                                                          "censored_robot": 0})
        self.open: dict[str, float] = {}          # obj -> time the resident left while obj parked (per episode)
        self.pending: dict[str, tuple] = {}       # obj -> (t resident back, gap) awaiting use / put-back evidence
        self.censored: list[dict] = []
        self.last_seen_at: dict[str, str | None] = {}
        self.resident_at_ws = False
        self.updates: list[dict] = []             # provenance trail: event -> belief change
        self.episodes_seen: list[int] = []

    # ------------------------------------------------------------------ ingestion (robot-side, public events only)
    def begin_episode(self, episode_id: int) -> None:
        self.open, self.pending, self.last_seen_at, self.resident_at_ws = {}, {}, {}, False
        self.episodes_seen.append(int(episode_id))

    def ingest(self, events: list[dict], obs: dict) -> None:
        """Parked interval for object o: opens when o is seen on the workspace while the resident is not seen at the
        workspace zone; when the resident is seen there again the gap is held pending; it resolves as
          return    o is next seen WITH_RESIDENT or put down on the workspace by a non-robot agent (used again),
          put_back  o is next relocated by a non-robot agent to a storage placement,
        or is censored by a robot MOVE of o (censored_robot, with the elapsed time) or the episode end."""
        t = obs["t"]
        at_ws = obs["human"].get(self.wz) == "detected"
        for e in events:
            ty, o = e["type"], e.get("obj")
            if ty in ("relocated", "put_down_inferred") and e.get("actor") == "not_robot":
                to = e["to"]
                if to != self.ws:
                    self.where[o][to] += 1
                    self._u(t, e, f"where[{o}][{to}] += 1")
                if o in self.pending:
                    self._resolve(o, t, "return" if to == self.ws else "put_back", e)
                elif o in self.open and to != self.ws:
                    self._resolve_open(o, t, "put_back", e)
            elif ty == "held_inferred":
                if o in self.pending:
                    self._resolve(o, t, "return", e)
            elif ty == "robot_move" and e.get("completion") in ("abstract_success", "plan_completed"):
                for d in (self.open, self.pending):
                    if o in d:
                        t0 = d.pop(o)
                        t0 = t0[0] if isinstance(t0, tuple) else t0
                        self.when[o]["censored_robot"] += 1
                        self.censored.append({"obj": o, "elapsed": round(t - t0, 1)})
                        self._u(t, e, f"when[{o}].censored_robot (elapsed {t - t0:.0f}s)")
        if at_ws:
            for o in list(self.open):
                gap = t - self.open.pop(o)
                self.pending[o] = (t, gap)
                self._u(t, {"type": "resident_back_at_workspace", "obj": o}, f"pending[{o}] gap={gap:.0f}s")
        self.resident_at_ws = at_ws
        for o, at in obs["objects"].items():
            self.last_seen_at[o] = at
            if at == self.ws and not at_ws and o not in self.open and o not in self.pending:
                self.open[o] = t
                self._u(t, {"type": "parked_interval_open", "obj": o}, f"open[{o}] = {t}")
            if o in self.pending and not at_ws and at == self.ws:
                # resident left again without using o: the earlier visit was not a use of o; reopen from now
                self.pending.pop(o)
                self.open[o] = t

    def end_episode(self, t_end: float) -> None:
        for o in list(self.open) + list(self.pending):
            self.when[o]["no_return_by_end"] += 1
            self._u(t_end, {"type": "episode_end", "obj": o}, f"when[{o}].no_return_by_end += 1")
        self.open, self.pending = {}, {}

    def _resolve(self, o, t, kind, ev) -> None:
        _, gap = self.pending.pop(o)
        if kind == "return":
            self.when[o]["returns"].append(round(gap, 1))
        else:
            self.when[o][kind] += 1
        self._u(t, ev, f"when[{o}].{kind}" + (f" gap={gap:.0f}s" if kind == "return" else " += 1"))

    def _resolve_open(self, o, t, kind, ev) -> None:
        self.open.pop(o)
        self.when[o][kind] += 1
        self._u(t, ev, f"when[{o}].{kind} += 1")

    def _u(self, t, ev, change) -> None:
        self.updates.append({"t": t, "episode": self.episodes_seen[-1] if self.episodes_seen else None,
                             "event": {k: ev.get(k) for k in ("type", "obj", "from", "to", "actor", "basis")},
                             "change": change})

    # ------------------------------------------------------------------ queries
    def where_estimate(self, obj: str, allowed: list[str]) -> tuple[str | None, int]:
        c = {k: v for k, v in self.where[obj].items() if k in allowed}
        if not c:
            return None, 0
        best = max(sorted(c), key=lambda k: c[k])
        return best, int(sum(self.where[obj].values()))

    def p_return(self, obj: str | None, elapsed: float) -> tuple[float | None, int]:
        """obj None = pooled over all objects (household-level timing habit)."""
        ws = [self.when[obj]] if obj else list(self.when.values())
        rets = [g for w in ws for g in w["returns"]]
        neg = sum(w["put_back"] + w["no_return_by_end"] for w in ws)
        n = len(rets) + neg
        if n == 0:
            return None, 0
        later = sum(1 for g in rets if g > elapsed)
        denom = later + neg
        return (later / denom if denom else 0.0), n

    def summary(self) -> dict:
        return {"household_id": self.hid, "episodes": list(self.episodes_seen), "censored": list(self.censored),
                "where": {o: dict(c) for o, c in self.where.items()},
                "when": {o: copy.deepcopy(v) for o, v in self.when.items()}, "n_updates": len(self.updates)}


class BeliefStore:
    """Persistent robot memory keyed by household id (cross-household isolation by construction)."""

    def __init__(self, workspace: str = "WORKTOP", workspace_zone: str = "DESK") -> None:
        self._b: dict[str, HouseholdBelief] = {}
        self.ws, self.wz = workspace, workspace_zone

    def get(self, household_id: str) -> HouseholdBelief:
        if household_id not in self._b:
            self._b[household_id] = HouseholdBelief(household_id, self.ws, self.wz)
        return self._b[household_id]

    def households(self) -> list[str]:
        return sorted(self._b)
