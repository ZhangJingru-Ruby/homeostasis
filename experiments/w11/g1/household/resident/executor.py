"""ResidentExecutor: feasibility and ACTUAL outcome of resident actions; the sole object-pose writer.

A take succeeds iff ResidentObservation finds the object physically at the inspected placement. Puts write the
declared resting pose of the placement. Holding is drawn by writing the held object's pose next to the proxy each
tick. All writes go through StateWriteGuard(caller="resident_executor"), which asserts the robot is untouched.
"""

from __future__ import annotations


class ResidentExecutor:
    CALLER = "resident_executor"

    def __init__(self, guard, binding, observation, embodiment, refresh) -> None:
        self.guard, self.binding, self.obs, self.emb = guard, binding, observation, embodiment
        self.refresh = refresh            # callback: env observation vector refresh after a write
        self.holding: str | None = None

    def _write(self, t: int, poses: dict) -> None:
        self.guard.set_cube_poses(self.CALLER, poses, tick=t)
        self.refresh()

    def perform(self, t: int, intent: dict) -> dict:
        zone, kind, obj = intent["zone"], intent["kind"], intent["obj"]
        out = {"tick": t, "zone": zone, "kind": kind, "purpose": intent["purpose"], "inspected": [], "seen": {},
               "not_found_at": {}}
        out["proxy"] = self.emb.set_zone(zone)
        if kind == "take":
            for p in intent["targets"]:
                if p is None or p not in self.obs.visible_placements(zone):
                    continue
                present = self.obs.inspect(zone, p, obj)
                out["inspected"].append((p, present))
                if present:
                    self.holding = obj
                    out.update(took=obj, took_from=p)
                    break
            if "took" not in out:
                out["not_found_at"] = {obj: [p for p, _ in out["inspected"]]}
        elif kind == "put":
            p = intent["targets"][0]
            assert self.holding == obj and p in self.obs.visible_placements(zone), (self.holding, p, zone)
            self._write(t, {obj: self.binding.resting_pose(p)})
            self.holding = None
            out["put"] = (obj, p)
            out["seen"] = {obj: p}
        elif kind == "check_then_relocate":
            theta = intent["theta"]
            for p in intent["targets"]:
                present = self.obs.inspect(zone, p, obj)
                out["inspected"].append((p, present))
                if not present:
                    continue
                out["seen"] = {obj: p}
                if p == theta:
                    out["found_at_theta"] = True
                elif theta in self.obs.visible_placements(zone):       # same zone: take + put back to theta
                    self._write(t, {obj: self.binding.resting_pose(theta)})
                    out.update(relocated=(p, theta), put=(obj, theta), seen={obj: theta})
                else:
                    self.holding = obj
                    out.update(took=obj, took_from=p)
                break
            if not out["seen"] and "took" not in out:
                out["not_found_at"] = {obj: [p for p, _ in out["inspected"]]}
        # kinds "use" / "idle": no manipulation
        if self.holding is not None:          # draw the held object at the proxy's hand (visual attachment)
            self._write(t, {self.holding: self.emb.held_pose()})
        out["holding"] = self.holding
        out["inspected"] = [[p, bool(v)] for p, v in out["inspected"]]
        return out
