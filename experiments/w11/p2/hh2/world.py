"""Shared physical world port (component 6). One interface, several implementations:

  SymbolicWorld   T1-symbolic: poses in a dict, declared slots, abstract robot MOVE (capability-checked). Tests, series,
                  measurement matrices. Never presented as embodied evidence.
  ShelfWorld      T2-embodied (hh2/shelf_env.py): KinDER Shelf3D+, guarded resident pose writes, real robot MOVEs.

Truth access (`pose`, `placement_of`, `change_log`) is for the HumanExecutor (local feasibility at the resident's own
zone), the evaluator and privileged diagnostics only; the robot policy never holds a WorldPort reference.
"""

from __future__ import annotations

from .binding import SceneBinding, footprint, rect_overlap

HELD = "HELD"


class WorldPort:
    tier = "abstract"

    def __init__(self, binding: SceneBinding, objects: list[str]) -> None:
        self.b = binding
        self.objects = list(objects)
        self.held: set[str] = set()
        self.slot: dict[str, tuple[str, str] | None] = {o: None for o in objects}
        self.change_log: list[dict] = []   # truth: {t, obj, placement, slot, actor}

    # -------------------------------------------------- truth
    def pose(self, obj: str) -> list[float]:
        raise NotImplementedError

    def placement_of(self, obj: str) -> str:
        return HELD if obj in self.held else self.b.classify(self.pose(obj))

    def footprint(self, obj: str):
        return footprint(self.pose(obj)[:2], self.b.half)

    def resting_footprints(self, placement: str, exclude=()) -> dict:
        return {o: self.footprint(o) for o in self.objects
                if o not in exclude and o not in self.held and self.placement_of(o) == placement}

    def free_slot(self, placement: str, prefer: str | None = None, avoid_region: str | None = None) -> str | None:
        """First slot of `placement` whose object footprint would not overlap any resting object (and, if given, does
        not lie in the clear region `avoid_region`)."""
        p = self.b.placements[placement]
        occ = self.resting_footprints(placement)
        names = ([prefer] if prefer in p.slots else []) + [s for s in p.slots if s != prefer]
        for s in names:
            fp = footprint(p.slots[s], self.b.half)
            if any(rect_overlap(fp, f) > 0 for f in occ.values()):
                continue
            if avoid_region and rect_overlap(fp, self.b.clear_regions[avoid_region]["rect"]) > 0:
                continue
            return s
        return None

    def snapshot(self) -> dict:
        return {o: self.placement_of(o) for o in self.objects}

    # -------------------------------------------------- writes (resident executor / setup / robot)
    def _log(self, t, obj, actor):
        pl = self.placement_of(obj)
        self.change_log.append({"t": round(float(t), 3), "obj": obj, "placement": pl,
                                "slot": (self.slot[obj] or (None, None))[1], "actor": actor})

    def setup(self, arrangement: dict, t: float = 0.0) -> None:
        raise NotImplementedError

    def resident_take(self, obj: str, t: float) -> None:
        raise NotImplementedError

    def resident_put(self, obj: str, placement: str, slot: str, t: float) -> None:
        raise NotImplementedError

    def resident_carry(self, obj: str, zone: str, t: float) -> None:
        """Held object follows the resident (visual attachment in embodied worlds)."""

    def set_resident_zone(self, zone: str, t: float = 0.0) -> None:
        """Embodiment hook: visible proxy at the resident's zone (no-op in the symbolic world)."""

    def robot_move(self, obj: str, dest: str, t: float) -> dict:
        raise NotImplementedError

    def capability_check(self, obj: str, dest: str) -> str | None:
        src = self.placement_of(obj)
        if obj in self.held:
            return "refused_object_held_by_resident"
        if src not in self.b.robot["sources"]:
            return f"unsupported_source:{src}"
        if dest not in self.b.robot["destinations"]:
            return f"unsupported_destination:{dest}"
        if self.free_slot(dest) is None:
            return "no_free_slot"
        return None


class SymbolicWorld(WorldPort):
    tier = "T1-symbolic"

    def __init__(self, binding: SceneBinding, objects: list[str]) -> None:
        super().__init__(binding, objects)
        self._pose: dict[str, list[float]] = {}

    def pose(self, obj: str) -> list[float]:
        return self._pose[obj]

    def setup(self, arrangement: dict, t: float = 0.0) -> None:
        """arrangement {obj: (placement, slot)}: episode reset (caller = scenario setup)."""
        self.held.clear()
        for o, (pl, s) in arrangement.items():
            self._pose[o] = self.b.resting_pose(pl, s)
            self.slot[o] = (pl, s)
            self._log(t, o, "setup")

    def resident_take(self, obj: str, t: float) -> None:
        assert obj not in self.held
        self.held.add(obj)
        self.slot[obj] = None
        self._log(t, obj, "resident")

    def resident_put(self, obj: str, placement: str, slot: str, t: float) -> None:
        assert obj in self.held, obj
        self.held.discard(obj)
        self._pose[obj] = self.b.resting_pose(placement, slot)
        self.slot[obj] = (placement, slot)
        self._log(t, obj, "resident")

    def robot_move(self, obj: str, dest: str, t: float, frame=None) -> dict:
        why = self.capability_check(obj, dest)
        rep = {"target": obj, "dest": dest, "source": self.placement_of(obj), "t": t, "tier": self.tier,
               "robot_time_s": 0.0}
        if why:
            rep.update(completion=why, placed=False)
            return rep
        s = self.free_slot(dest)
        self._pose[obj] = self.b.resting_pose(dest, s)
        self.slot[obj] = (dest, s)
        self._log(t, obj, "robot")
        rep.update(completion="abstract_success", placed=True, robot_time_s=float(self.b.robot["symbolic_move_s"]))
        return rep
