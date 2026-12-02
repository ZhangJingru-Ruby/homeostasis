"""Resident awareness conditions (DESIGN §6): how a robot MOVE may reach the resident's memory.

  unaware    nothing (G1; A4 v1)
  witnessed  resident zone != AWAY at the MOVE tick (declared same-room visibility: DESK and SHELF_SIDE are mutually
             visible, AWAY is another room) -> memory[o] := the placement the resident SEES after the MOVE
             (ResidentSight, tier `resident_sight_same_room`); not a resident placement -> unknown (None)
  informed   idealized diagnostic: the robot's own report {object, dest, completion} reaches the resident anywhere;
             memory[o] := dest iff completion == plan_completed, else unchanged (a failed placement leaves a wrong
             memory: legitimate)
Inputs: the robot-side report (household.robot.robot_side_report: target, dest, completion, plan_found) and resident
sight. Never: theta match, placement_success, full_move_strict, ledger classes or any evaluator field.
"""

from __future__ import annotations

from .behavior import RESIDENT_PLACEMENTS

CONDITIONS = ("unaware", "witnessed", "informed")
REPORT_KEYS = ("target", "dest", "completion", "plan_found")


class ResidentSight:
    """What a resident standing in the same room sees: the execution-world placement of one object."""
    tier = "resident_sight_same_room"

    def __init__(self, binding) -> None:
        self._b = binding

    def placement(self, obj: str) -> str | None:
        p = self._b.placement_of(obj)
        return p if p in RESIDENT_PLACEMENTS else None


class ResidentAwareness:
    def __init__(self, condition: str, memory, behavior, sight: ResidentSight) -> None:
        assert condition in CONDITIONS, condition
        self.condition, self.memory, self.behavior, self.sight = condition, memory, behavior, sight
        self.log: list[dict] = []

    def on_robot_move(self, t: int, report: dict, resident_zone: str) -> dict:
        assert set(report) <= set(REPORT_KEYS), sorted(report)
        o = report["target"]
        rec = {"tick": t, "condition": self.condition, "obj": o, "resident_zone": resident_zone, "learned": None}
        if self.condition == "witnessed" and resident_zone != "AWAY":
            p = self.sight.placement(o)
            self.memory.learn(o, p, "witnessed", t)
            rec.update(learned=p, source="witnessed", tier=ResidentSight.tier)
        elif self.condition == "informed" and report.get("completion") == "plan_completed":
            p = report["dest"]
            self.memory.learn(o, p, "informed", t)
            rec.update(learned=p, source="informed", tier="robot_report")
        if rec["learned"] is not None:
            self.behavior.notice(o, rec["learned"], rec["source"], t)
        self.log.append(rec)
        return rec
