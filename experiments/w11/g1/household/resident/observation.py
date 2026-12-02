"""ResidentObservation: the resident's own local perception.

The resident can inspect only the placements served by the zone it is standing in (DESK -> DESK_FLOOR;
SHELF_SIDE -> L2..L4). An inspection returns whether the object is physically at that placement in the execution
world (geometry), nothing else: no global object locations, no robot labels."""

from __future__ import annotations


class ResidentObservation:
    def __init__(self, binding) -> None:
        self._binding = binding
        self.calls: list[dict] = []

    def visible_placements(self, zone: str) -> list[str]:
        return list(self._binding.zone_placements.get(zone, []))

    def inspect(self, zone: str, placement: str, obj: str) -> bool:
        if placement not in self.visible_placements(zone):
            raise PermissionError(f"resident at {zone} cannot inspect {placement}")
        present = self._binding.placement_of(obj) == placement
        self.calls.append({"zone": zone, "placement": placement, "obj": obj, "present": present})
        return present
