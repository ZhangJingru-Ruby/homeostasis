"""Household WAIT/MOVE policies. Input: PublicHistory ONLY. WHERE is the declared robot convention (config), never
theta. At most one MOVE per tick. No per-event tidy command exists anywhere in the loop: the policy decides from the
robot's own observation history whether to MOVE."""

from __future__ import annotations

from .history import PublicHistory


class Policy:
    name = "base"

    def __init__(self, where: str, m: int = 2) -> None:
        self.where, self.m = where, m

    def act(self, history: PublicHistory) -> dict:
        raise NotImplementedError

    @staticmethod
    def _candidates(entry: dict) -> list[str]:
        return [o for o, v in sorted(entry["objects"].items()) if v["placements"].get("DESK_FLOOR") == "detected"]

    def _move(self, obj: str) -> dict:
        return {"action": "MOVE", "target": obj, "dest": self.where}


class Never(Policy):
    name = "Never"

    def act(self, history: PublicHistory) -> dict:
        return {"action": "WAIT"}


class Immediate(Policy):
    name = "Immediate"

    def act(self, history: PublicHistory) -> dict:
        c = self._candidates(history.entries[-1])
        return self._move(c[0]) if c else {"action": "WAIT"}


class HistoryV0(Policy):
    """MOVE(o, WHERE) iff o is detected at DESK_FLOOR now AND the human was not detected at DESK in each of the
    last m ticks (includes the current tick)."""
    name = "History-v0"

    def act(self, history: PublicHistory) -> dict:
        es = history.entries
        c = self._candidates(es[-1])
        if not c or len(es) < self.m:
            return {"action": "WAIT"}
        if any(e["human"].get("DESK") == "detected" for e in es[-self.m:]):
            return {"action": "WAIT"}
        return self._move(c[0])


POLICIES = {p.name: p for p in (Never, Immediate, HistoryV0)}
