"""ResidentMemory: what the resident believes about object locations. Updated only by the resident's own actions
and inspections (robot_awareness = off): no global knowledge, no robot-action labels."""

from __future__ import annotations


class ResidentMemory:
    def __init__(self, theta: dict, initial: dict) -> None:
        self.habitual = dict(theta)        # own preference = habitual location (private)
        self.last_known = dict(initial)    # resident knows where things were at the start of the day
        self.holding: str | None = None
        self.log: list[dict] = []

    def remembered(self, obj: str) -> str | None:
        return self.last_known.get(obj)

    def update(self, outcome: dict) -> None:
        for obj, placement in outcome.get("seen", {}).items():
            if placement is not None:
                self.last_known[obj] = placement
        for obj in outcome.get("not_found_at", {}):
            if self.last_known.get(obj) in outcome["not_found_at"][obj]:
                self.last_known[obj] = None   # known not to be where it was believed
        if "took" in outcome:
            self.holding, self.last_known[outcome["took"]] = outcome["took"], "HELD"
        if "put" in outcome:
            obj, placement = outcome["put"]
            self.holding, self.last_known[obj] = None, placement
        self.log.append({"last_known": dict(self.last_known), "holding": self.holding})
