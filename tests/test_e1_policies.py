"""E1 information-restriction tests (offline, synthetic PublicHistory-like objects; no simulator).
Perturbing information a condition is NOT allowed to read must never change its action."""

import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "w11" / "e1"))

from e1_policies import GRID, E1Policy, all_policy_names, view  # noqa: E402


class H:
    def __init__(self, entries):
        self.entries = entries


def ent(t, cube_at_floor, human_desk):
    pl = {p: "not_detected_covered" for p in ("L2", "L3", "L4", "DESK_FLOOR")}
    if cube_at_floor:
        pl["DESK_FLOOR"] = "detected"
    return {"tick": t, "clock_min": 15 * t, "mode": "visibility_filtered", "poses": [],
            "objects": {"cube1": {"detected": "DESK_FLOOR" if cube_at_floor else None, "placements": pl}},
            "human": {"DESK": "detected" if human_desk else "not_detected_covered", "SHELF_SIDE": "not_detected_covered",
                      "AWAY": "unobserved"}, "sensor_grounded": "not_implemented", "robot": {"action": "WAIT"}}


def hist(pattern):
    return H([ent(t, c, h) for t, (c, h) in enumerate(pattern)])


BASE = [(False, False)] * 3 + [(True, True)] * 2 + [(True, False)] * 5   # put at 3, human at desk 3-4, leaves at 5


def act(name, h, commit=False):
    c, k = name[3], int(name[4:])
    return E1Policy("L4", c, k, (lambda: commit) if c == "E" else None).act(h)["action"]


def test_grid_sizes_matched_for_public_conditions():
    assert len({len(GRID[c]) for c in "ABCD"}) == 1
    assert len(all_policy_names()) == 1 + 4 * 6 + 1


def test_A_and_C_ignore_human_channel():
    for t in range(1, len(BASE) + 1):
        h = hist(BASE[:t])
        flipped = copy.deepcopy(h)
        for e in flipped.entries:
            e["human"]["DESK"] = "detected" if e["human"]["DESK"] != "detected" else "unobserved"
        for c in "AC":
            for k in GRID[c]:
                assert act(f"E1-{c}{k}", h) == act(f"E1-{c}{k}", flipped)


def test_A_and_B_ignore_the_past():
    for t in range(2, len(BASE) + 1):
        h = hist(BASE[:t])
        past = copy.deepcopy(h)
        for e in past.entries[:-1]:
            e["objects"]["cube1"]["placements"]["DESK_FLOOR"] = "unobserved"
            e["human"]["DESK"] = "detected"
        for c in "AB":
            for k in GRID[c]:
                assert act(f"E1-{c}{k}", h) == act(f"E1-{c}{k}", past)


def test_view_strips_fields():
    h = hist(BASE)
    assert len(view(h, "A")) == 1 and "human" not in view(h, "A")[0]
    assert len(view(h, "B")) == 1 and "human" in view(h, "B")[0]
    assert len(view(h, "C")) == len(BASE) and all("human" not in e for e in view(h, "C"))
    assert all(set(e) <= {"tick", "objects", "human"} for e in view(h, "D"))


def test_D_waits_while_human_at_desk_and_C_does_not():
    h = hist(BASE[:5])          # cube at floor ticks 3-4, human at desk
    assert act("E1-C2", h) == "MOVE" and act("E1-D1", h) == "WAIT"
    h = hist(BASE[:7])          # human gone at 5, 6 -> joint dwell 2
    assert act("E1-D2", h) == "MOVE" and act("E1-D3", h) == "WAIT"


def test_E_uses_only_the_labelled_privileged_channel():
    h = hist(BASE[:4])
    assert act("E1-E1", h, commit=True) == "WAIT" and act("E1-E1", h, commit=False) == "MOVE"
    assert E1Policy("L4", "E", 1, lambda: False).tier == "privileged_commitment_diagnostic"
    assert E1Policy("L4", "D", 1).tier == "public"
