"""Observer (symbolic tier), PublicHistory v2 and typed public events (components 8-9).

SymbolicObserver (T1): coverage-gated truth. Object coverage comes from the binding's [observation] slot_coverage
(Ruby decision P2 §6b, 2026-12-03): a calibration file (default for Shelf3D+: slot-level coverage measured from the
embodied observer, an object is reported iff its slot is covered) or "declared" (v1: reported iff its placement is in
object_placements; Shelf3D+ WORKTOP, L3, L4, not L2). A binding must state one or the other (no silent default).
The resident's zone is reported iff the zone is covered
(DESK, SHELF_SIDE; not AWAY); an object held by a visible resident is reported WITH_RESIDENT. Identity = simulator
identity (privileged correspondence, as the G1 visibility_filtered tier). Embodied tiers produce the same schema.

PublicHistory keeps only whitelisted keys. Typed events are derived ROBOT-SIDE from consecutive observations and the
robot's own MOVE reports. `basis`: observed (direct consequence of two observations), inferred (adds a declared
assumption, e.g. single-resident household => a non-robot relocation was done by the resident), robot_self.
If an object moved while unobserved, the event says `unknown` rather than inventing an actor.
"""

from __future__ import annotations

import copy
import json

WITH_RESIDENT = "WITH_RESIDENT"
FORBIDDEN_TOKENS = ("theta", "intention", "commit", "durations", "pause_s", "cleanup", "variant", "future_",
                    "memory", "habitual", "evaluator", "household_consequence", "released", "needed", "profile",
                    "timing", "acceptable", "category", "find", "retrieve", "recover", "\"g\"", "context")
OBS_KEYS = {"t", "tag", "tier", "human", "objects", "object_state"}   # object_state: sensor tier only (P3 WP3)


class SymbolicObserver:
    tier = "T1-symbolic(coverage-gated truth; identity privileged)"

    def __init__(self, binding, slot_coverage: dict | str | None = None) -> None:
        """slot_coverage: None -> the binding's [observation] slot_coverage; "declared" -> placement-level v1 coverage;
        a file name (relative to configs/) or a loaded calibration dict -> slot-level calibrated coverage."""
        self.b = binding
        self.h_cov = set(binding.observation["human_zones"])
        self.o_cov = set(binding.observation["object_placements"])
        self.slot_cov = None
        if slot_coverage is None:
            slot_coverage = binding.observation.get("slot_coverage")
            if slot_coverage is None:
                raise ValueError("binding [observation] must state slot_coverage ('declared' or a calibration file)")
        if isinstance(slot_coverage, str) and slot_coverage != "declared":
            from .binding import CONFIG_DIR
            slot_coverage = json.loads((CONFIG_DIR / slot_coverage).read_text())
        if isinstance(slot_coverage, dict):  # v2: slot-level coverage calibrated from embodied renders
            want = {f"{pl}:{s}" for pl, p in binding.placements.items() for s in p.slots}
            if set(slot_coverage["slots"]) != want:
                raise ValueError(f"coverage calibration does not match binding slots: "
                                 f"{sorted(set(slot_coverage['slots']) ^ want)}")
            self.slot_cov = {k for k, v in slot_coverage["slots"].items() if v["covered"]}
            self.tier = "T1-symbolic(slot coverage calibrated from T2 renders; identity privileged)"
        elif slot_coverage != "declared":
            raise ValueError(f"unknown slot_coverage {slot_coverage!r}")

    def _visible(self, world, o: str, pl: str) -> bool:
        if self.slot_cov is None:
            return pl in self.o_cov
        sl = (world.slot.get(o) or (None, None))[1]
        if sl is None and pl in self.b.placements:       # e.g. robot-placed: nearest declared slot
            x, y = world.pose(o)[:2]
            sl = min(self.b.placements[pl].slots, key=lambda k: (self.b.placements[pl].slots[k][0] - x) ** 2 +
                     (self.b.placements[pl].slots[k][1] - y) ** 2)
        return f"{pl}:{sl}" in self.slot_cov

    def observe(self, t: float, world, resident_zone: str, tag: str = "obs") -> dict:
        human = {z: ("detected" if (z == resident_zone and z in self.h_cov) else
                     "not_detected_covered" if z in self.h_cov else "unobserved") for z in self.b.zones}
        objs = {}
        for o in world.objects:
            pl = world.placement_of(o)
            if pl == "HELD":
                objs[o] = WITH_RESIDENT if resident_zone in self.h_cov else None
            else:
                objs[o] = pl if self._visible(world, o, pl) else None
        return {"t": round(float(t), 3), "tag": tag, "tier": self.tier, "human": human, "objects": objs}


class PublicHistory:
    def __init__(self, binding, household_id: str, episode_id: int, prev_obs: dict | None = None) -> None:
        """prev_obs (P4 WP5, continuous deployment): the robot's own last observation of the previous session; the
        first observation of this session is differenced against it (default None = legacy first-observation events)."""
        self.b = binding
        self._carry_prev = prev_obs
        self.ids = {"household_id": household_id, "episode_id": int(episode_id)}   # bookkeeping ids, not labels
        self.entries: list[dict] = []
        self.events: list[dict] = []
        self.cov = set(binding.observation["object_placements"])
        self._pending_moves: list[dict] = []

    # ------------------------------------------------------------------ appends
    def append_observation(self, obs: dict) -> list[dict]:
        o = {k: copy.deepcopy(v) for k, v in obs.items() if k in OBS_KEYS}
        prev = self.entries[-1]["obs"] if self.entries else self._carry_prev
        self.entries.append({"t": o["t"], "obs": o, "robot": {"action": None}})
        new = self._derive(prev, o)
        self.events.extend(new)
        return new

    def attach_robot(self, action: dict, report: dict | None = None) -> None:
        r = {"action": action["action"]}
        if action["action"] == "MOVE":
            rep = {k: report.get(k) for k in ("target", "dest", "source", "completion", "placed", "robot_time_s")}
            r.update(target=action["target"], dest=action["dest"], report=rep)
            ev = {"t": self.entries[-1]["t"], "type": "robot_move", "obj": action["target"], "from": rep["source"],
                  "to": rep["dest"], "actor": "robot_self", "basis": "robot_self", "completion": rep["completion"]}
            self.events.append(ev)
            if rep.get("placed"):
                self._pending_moves.append(ev)
        self.entries[-1]["robot"] = r

    def append_feedback(self, msg: dict) -> dict:
        """P4 WP4: explicit resident-initiated feedback as a typed public event (whitelisted keys only). It is evidence
        of what the resident SAID (basis explicit), not of their private state; it is kept apart from implicit
        observation-derived events (basis observed / inferred)."""
        ev = {"t": msg["t_delivered"], "type": "resident_feedback", "obj": msg["obj"], "says": msg["says"],
              "placement": msg.get("placement"), "about_move_t": msg.get("about_move_t"), "t_said": msg["t_said"],
              "source": "resident_initiated", "basis": "explicit", "delivery": "delivered", "protocol": msg["protocol"]}
        self.events.append(ev)
        return ev

    # ------------------------------------------------------------------ typed events
    def _derive(self, prev: dict | None, cur: dict) -> list[dict]:
        t, ev = cur["t"], []
        hz = [z for z, v in cur["human"].items() if v == "detected"]
        if prev is None:
            for o, at in cur["objects"].items():
                if at is not None:
                    ev.append({"t": t, "type": "object_seen", "obj": o, "at": at, "basis": "observed"})
            for z in hz:
                ev.append({"t": t, "type": "resident_seen", "zone": z, "basis": "observed"})
            return ev
        phz = [z for z, v in prev["human"].items() if v == "detected"]
        for z in set(hz) - set(phz):
            ev.append({"t": t, "type": "resident_arrived", "zone": z, "basis": "observed"})
        for z in set(phz) - set(hz):
            ev.append({"t": t, "type": "resident_left", "zone": z, "basis": "observed"})
        robot_moved = {e["obj"]: e for e in self._pending_moves}
        self._pending_moves = []
        for o, at in cur["objects"].items():
            was = prev["objects"].get(o)
            if at == was:
                continue
            if at == WITH_RESIDENT:
                ev.append({"t": t, "type": "held_inferred", "obj": o, "from": was, "zone": hz[0] if hz else None,
                           "basis": "inferred", "assumption": "object off-support next to the visible resident"})
                continue
            if was is not None and was != WITH_RESIDENT and at is not None:
                rm = robot_moved.get(o)
                actor = "robot_self" if (rm and rm["to"] == at) else "not_robot"
                ev.append({"t": t, "type": "relocated", "obj": o, "from": was, "to": at, "actor": actor,
                           "basis": "robot_self" if actor == "robot_self" else "inferred",
                           **({} if actor == "robot_self" else {"assumption": "single-resident household"})})
            elif was == WITH_RESIDENT and at is not None:
                ev.append({"t": t, "type": "put_down_inferred", "obj": o, "to": at, "actor": "not_robot",
                           "basis": "inferred", "assumption": "single-resident household"})
            elif at is not None:
                ev.append({"t": t, "type": "appeared", "obj": o, "at": at, "basis": "observed", "actor": "unknown"})
            elif was is not None:
                ev.append({"t": t, "type": "disappeared", "obj": o, "from": was, "basis": "observed",
                           "actor": "robot_self" if o in robot_moved else "unknown"})
        return ev

    # ------------------------------------------------------------------ checks / io
    def validate(self) -> list[str]:
        bad = []
        blob = json.dumps({"entries": self.entries, "events": self.events})
        for tok in FORBIDDEN_TOKENS:
            if tok in blob:
                bad.append(f"forbidden token {tok!r}")
        for e in self.entries:
            if set(e["obs"]) - OBS_KEYS:
                bad.append(f"t={e['t']}: unexpected keys {sorted(set(e['obs']) - OBS_KEYS)}")
        return bad

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e) for e in self.entries) + "\n"
