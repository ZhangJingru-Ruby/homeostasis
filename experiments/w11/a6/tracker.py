"""A6 minimal persistent world tracker + pre-execution verification (glance) under a budgeted observation schedule.

Mechanism (one sentence): the robot keeps, per object, where it last saw it and how long ago; when it is about to move an
object whose believed place it has not seen this tick, it first takes one local look at that place and cancels the MOVE
if the object is no longer there.

Information: the tracker reads ONLY PublicHistory entries (the robot's own observations). Object identity is the
observer's per-object key, which in the vf tier comes from simulator segmentation ids (= PRIVILEGED correspondence,
labelled); A4 instance correspondence (sensor-derived identity) is a separate module.
Belief status per object: fresh (seen this tick) / stale (believed place not observed this tick) / unknown (believed
place observed empty and the object not seen elsewhere). `confidence` = 1 / (1 + staleness) is a declared heuristic,
not a calibrated probability.
"""

from __future__ import annotations

import copy

PLACEMENTS = ("L2", "L3", "L4", "DESK_FLOOR")


class WorldTracker:
    def __init__(self) -> None:
        self.b: dict[str, dict] = {}
        self.log: list[dict] = []

    def update(self, e: dict) -> None:
        t = e["tick"]
        for o, ob in e["objects"].items():
            cur = self.b.get(o, {"placement": None, "last_seen": None, "since": None, "status": "unknown"})
            det = ob.get("detected")
            if det is not None:
                since = cur["since"] if cur["placement"] == det and cur["since"] is not None else t
                new = {"placement": det, "last_seen": t, "since": since, "status": "fresh"}
            elif cur["placement"] is not None and ob["placements"].get(cur["placement"]) == "not_detected_covered":
                new = {"placement": None, "last_seen": cur["last_seen"], "since": None, "status": "unknown",
                       "contradicted_at": t, "was": cur["placement"]}
            elif cur["placement"] is not None:
                new = dict(cur, status="stale")
            else:
                new = dict(cur, status="unknown")
            new["staleness"] = None if new["last_seen"] is None else t - new["last_seen"]
            new["confidence"] = None if new["staleness"] is None or new["placement"] is None else round(
                1.0 / (1 + new["staleness"]), 3)
            if new["status"] != cur.get("status") or new["placement"] != cur.get("placement"):
                self.log.append({"tick": t, "obj": o, **{k: new.get(k) for k in ("placement", "status", "staleness")}})
            self.b[o] = new

    def belief(self, o: str) -> dict:
        return dict(self.b.get(o, {"placement": None, "status": "unknown"}))


class BeliefDwell:
    """MOVE(cube1 -> WHERE) iff the BELIEF says cube1 at DESK_FLOOR for >= k ticks (since first seen there), whether or
    not DESK_FLOOR was observed this tick. Reads only PublicHistory (through the tracker)."""
    tier = "public_belief"

    def __init__(self, where: str, k: int, obj: str = "cube1") -> None:
        self.where, self.k, self.obj = where, int(k), obj
        self.tracker = WorldTracker()
        self._seen = 0
        self.name = f"BeliefDwell{k}"

    def _sync(self, history) -> None:
        for e in history.entries[self._seen:]:
            self.tracker.update(e)
        self._seen = len(history.entries)

    def act(self, history) -> dict:
        self._sync(history)
        b = self.tracker.belief(self.obj)
        t = history.entries[-1]["tick"]
        if b["placement"] == "DESK_FLOOR" and b["status"] in ("fresh", "stale") and t - b["since"] + 1 >= self.k:
            return {"action": "MOVE", "target": self.obj, "dest": self.where, "belief": {k: b.get(k) for k in
                                                                                       ("status", "staleness")}}
        return {"action": "WAIT"}

    def refresh(self, history) -> None:
        """Re-read the current tick's (merged) entry after a glance."""
        self._seen = max(0, len(history.entries) - 1)
        self._sync(history)


def merge_obs(base: dict, extra: dict) -> dict:
    """Union of two observations of the same tick: detected > not_detected_covered > unobserved, per value."""
    rank = {"detected": 2, "not_detected_covered": 1, "unobserved": 0}
    out = copy.deepcopy(base)
    out["poses"] = base["poses"] + [p for p in extra["poses"] if p not in base["poses"]]
    for z, v in extra["human"].items():
        if rank.get(v, 0) > rank.get(out["human"].get(z), 0):
            out["human"][z] = v
    for o, ob in extra["objects"].items():
        for p, v in ob["placements"].items():
            if rank.get(v, 0) > rank.get(out["objects"][o]["placements"].get(p), 0):
                out["objects"][o]["placements"][p] = v
        if ob.get("detected") is not None:
            out["objects"][o]["detected"] = ob["detected"]
    return out


def make_glance_hook(glance_pose, enabled: bool = True):
    """Pre-execution verification. Called by the runner with the policy's MOVE; returns (action, glance_entry, record).
    Uses only a fresh robot observation from `glance_pose` (declared: the pose whose camera covers DESK_FLOOR)."""

    def hook(t: int, action: dict, observer, history, policy) -> tuple[dict, dict | None, dict]:
        bel = action.get("belief", {})
        rec = {"tick": t, "belief_status": bel.get("status"), "staleness": bel.get("staleness"), "glance": False}
        if bel.get("status") == "fresh" or not enabled:
            rec["decision"] = "execute" + ("" if bel.get("status") == "fresh" else "_unverified_stale")
            return action, None, rec
        g = observer.glance(t, glance_pose)
        rec["glance"] = True
        cur = history.entries[-1]
        merged = merge_obs(cur, g)
        for k in ("poses", "human", "objects"):
            cur[k] = merged[k]
        policy.refresh(history)
        b = policy.tracker.belief(action["target"])
        dest_busy = any(ob["placements"].get(action["dest"]) == "detected" for o, ob in cur["objects"].items()
                        if o != action["target"])
        if b["placement"] == "DESK_FLOOR" and b["status"] == "fresh" and not dest_busy:
            rec["decision"] = "execute_verified"
            return action, g, rec
        rec["decision"] = "cancel"
        rec["reason"] = "target_moved" if b["placement"] != "DESK_FLOOR" else "dest_occupied"
        rec["belief_after"] = {k: b.get(k) for k in ("placement", "status")}
        return {"action": "WAIT"}, g, rec

    return hook
