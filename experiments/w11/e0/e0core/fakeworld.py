"""Simulator-free E0 harness (tests and hand traces only; never an evaluation result).

Placements are a dict; the 'robot' relocates the object between resident turns according to an explicit schedule
{tick: (actual_dest, completion)} and only if the object is at DESK_FLOOR (the MoveAt(k) probe semantics). The real
G1 ResidentExecutor / ResidentObservation and the E0 behavior, memory, awareness and evaluator run unchanged.
"""

from __future__ import annotations

from household.resident import Resident, ResidentExecutor, ResidentObservation

from .awareness import ResidentAwareness, ResidentSight
from .behavior import ResidentBehaviorE0, ResidentMemoryE0
from .config import household_cfg, load_e0
from .evaluator import EvaluatorE0

HELD_LABEL = "OTHER"


class FakeBinding:
    def __init__(self, placements: dict, zone_placements: dict) -> None:
        self.pl = placements
        self.zone_placements = zone_placements

    def placement_of(self, obj: str) -> str:
        return self.pl[obj]

    def resting_pose(self, p: str):
        return ("REST", p)


class FakeGuard:
    def __init__(self, b: FakeBinding) -> None:
        self.b = b

    def set_cube_poses(self, caller, poses, tick=None):
        assert caller == "resident_executor", caller
        for o, pose in poses.items():
            self.b.pl[o] = pose[1] if pose[0] == "REST" else HELD_LABEL


class FakeEmb:
    def __init__(self, zone: str = "SHELF_SIDE") -> None:
        self.zone = zone

    def set_zone(self, z):
        self.zone = z
        return {"zone": z}

    def held_pose(self):
        return ("HELD",)


def run_fake(case: dict, awareness: str = "unaware", robot: dict | None = None, T: int | None = None,
             G_ticks=(1, 2, 4), cfg: dict | None = None) -> dict:
    """robot: {tick: (actual_dest, completion)}; MOVE happens iff cube1 is at DESK_FLOOR after the resident turn."""
    e0 = load_e0()
    cfg = cfg or household_cfg(e0, case["household"])
    case = dict(case, initial=dict(cfg["initial"]))
    b = FakeBinding(dict(cfg["initial"]), cfg["placements"]["zone_placements"])
    emb = FakeEmb("SHELF_SIDE")
    obs = ResidentObservation(b)
    ex = ResidentExecutor(FakeGuard(b), b, obs, emb, lambda: None)
    beh = ResidentBehaviorE0(case["activities"], cfg["resident"], case["object"])
    mem = ResidentMemoryE0(cfg["resident"]["theta"], dict(cfg["initial"]))
    res = Resident(beh, mem, obs, ex, emb)
    aware = ResidentAwareness(awareness, mem, beh, ResidentSight(b))
    objects = sorted(cfg["initial"])
    ev = EvaluatorE0(beh, mem, lambda: dict(b.pl), objects, case, awareness)
    robot = robot or {}
    T = int(T or case["T"])
    for t in range(T):
        ev.before_resident()
        rr = res.step(t)
        pre = dict(b.pl)
        action, mrec = {"action": "WAIT"}, None
        if t in robot and t >= case["intervention_start"] and b.pl[case["object"]] == "DESK_FLOOR":
            dest, completion = robot[t]
            action = {"action": "MOVE", "target": case["object"], "dest": "L4"}
            b.pl[case["object"]] = dest
            mrec = {"target": case["object"], "dest": "L4", "completion": completion,
                    "placement_success": dest == "L4", "full_move_strict": dest == "L4", "plan_length": 0}
            aware.on_robot_move(t, {"target": case["object"], "dest": "L4", "completion": completion,
                                    "plan_found": True}, emb.zone)
        ev.record(t, rr, emb.zone, pre, action, t < case["intervention_start"], mrec, ex.holding)
    out = ev.finalize(list(G_ticks))
    out.update(rows=ev.rows, behavior_log=beh.log, memory_changes=mem.changes, awareness_log=aware.log,
               intention_sha=beh.intention_sha(), case=case)
    return out
