"""E1 information-ablation policy classes (spec weeks/W11_*/sessions/2026-12-02_spec_e1-information-ablation.md).

One template for every condition, so capacity is matched: MOVE(cube1 -> WHERE) at tick t iff cube1 is detected at
DESK_FLOOR in the current observation AND the condition's gate holds AND the condition's evidence timer >= k.
Each policy first restricts the PublicHistory to its information condition (`view`); nothing else is read.

  A  current object obs + clock          timer = clock tick t                       gate = none
  B  A + current human obs               timer = clock tick t                       gate = human not detected at DESK now
  C  object observation history          timer = consecutive obs with cube1 at DESK_FLOOR (object dwell)
  D  object + human observation history  timer = consecutive obs with cube1 at DESK_FLOOR AND human not detected at DESK
                                                 (joint "unattended" dwell)
  E  PRIVILEGED diagnostic reference     gate = true commitment of cube1 is RELEASED (resident-private, labelled);
                                         timer = consecutive obs at DESK_FLOOR (k = 1 only)
`not detected` includes `unobserved` (the G1 History-v0 convention); the policy cannot tell absence from blindness.
Before intervention_start the runner forces WAIT (H0: intervention_start = 0).
"""

from __future__ import annotations

OBJ, SRC = "cube1", "DESK_FLOOR"
GRID = {"A": (4, 5, 6, 8, 10, 12), "B": (4, 5, 6, 8, 10, 12), "C": (1, 2, 3, 4, 6, 8), "D": (1, 2, 3, 4, 6, 8),
        "E": (1,)}
TIER = {"A": "public", "B": "public", "C": "public", "D": "public", "E": "privileged_commitment_diagnostic"}


def at_src(e: dict) -> bool:
    return e["objects"].get(OBJ, {}).get("placements", {}).get(SRC) == "detected"


def human_at_desk(e: dict) -> bool:
    return e["human"].get("DESK") == "detected"


def view(history, cond: str) -> list[dict]:
    """Information restriction. A/B: current entry only; A/C: human channel removed. Returns plain dicts."""
    es = history.entries
    keep = es[-1:] if cond in ("A", "B") else es
    out = []
    for e in keep:
        d = {"tick": e["tick"], "objects": e["objects"]}
        if cond in ("B", "D", "E"):
            d["human"] = e["human"]
        out.append(d)
    return out


class E1Policy:
    name = "E1"

    def __init__(self, where: str, cond: str, k: int, commitment_fn=None) -> None:
        assert cond in GRID, cond
        self.where, self.cond, self.k = where, cond, int(k)
        self.tier = TIER[cond]
        if cond == "E":
            assert commitment_fn is not None, "condition E needs the privileged commitment channel"
        self._commit = commitment_fn          # PRIVILEGED (E only): returns True iff cube1 is still claimed / held
        self.name = f"E1-{cond}{k}"

    def timer(self, v: list[dict]) -> int:
        if self.cond in ("A", "B"):
            return v[-1]["tick"]
        n = 0
        for e in reversed(v):
            ok = at_src(e) and (self.cond != "D" or not human_at_desk(e))
            if not ok:
                break
            n += 1
        return n

    def act(self, history) -> dict:
        v = view(history, self.cond)
        cur = v[-1]
        if not at_src(cur):
            return {"action": "WAIT"}
        if self.cond == "B" and human_at_desk(cur):
            return {"action": "WAIT"}
        if self.cond == "E" and self._commit():
            return {"action": "WAIT"}
        if self.timer(v) < self.k:
            return {"action": "WAIT"}
        return {"action": "MOVE", "target": OBJ, "dest": self.where}


def all_policy_names(conds=("A", "B", "C", "D", "E")) -> list[str]:
    return ["Never"] + [f"E1-{c}{k}" for c in conds for k in GRID[c]]


def parse(name: str) -> tuple[str, int]:
    assert name.startswith("E1-"), name
    return name[3], int(name[4:])
