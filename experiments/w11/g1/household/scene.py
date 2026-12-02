"""SceneBinding: semantic zones (resident) and placements (objects) <-> Shelf3D geometry; capability declaration.

Declared geometry priors only (config). Placement classification uses the G0 evaluator geometry (`shelfplus.Geometry`,
pure geometry of the execution world). Callers decide who may use it: the resident only for the placement it is
inspecting (ResidentObservation), the evaluator for everything, the robot policy never.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
LAYERS = ("L2", "L3", "L4")
BOARD_OF = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}


def load_config(name: str = "g1_v1") -> dict:
    return tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())


def capabilities() -> dict:
    """Frozen from G0 REPORT (privileged feasibility diagnostics, dev seeds 0-2)."""
    return {
        "env": "kinder/KinematicShelf3D-o2-v0",
        "destinations": {
            "L4": {"status": "primary", "evidence": "G0.4 placement 3/3, full-MOVE 3/3"},
            "L3": {"status": "secondary_flagged", "evidence": "G0.3 placement 9/9, full-MOVE 0/9 (post-release retreat collision)"},
            "L2": {"status": "flagged_unreliable", "evidence": "G0.4 placement 2/3 (carry grazes side support)"},
            "L1": {"status": "unsupported", "evidence": "No plan (OnFixture z > 0.3)"},
            "floor": {"status": "unsupported", "evidence": "no place-on-floor operator"},
        },
        "sources": {"floor": "supported", "shelf": "unsupported (G0.5: Pick requires OnGround)"},
        "deferred": ["shelf-sourced robot Pick", "layer-to-layer manipulation", "PrplLab3D"],
        "human_proxy": "humanoid.urdf x0.25, visual-only, non-colliding",
        "cameras": ["base", "wrist"],
    }


class SceneBinding:
    def __init__(self, cfg: dict, inner) -> None:
        import shelfplus as sp
        self.cfg, self.inner = cfg, inner
        self.geom = sp.Geometry(inner)
        pl = cfg["placements"]
        self.desk_floor_xy = tuple(pl["desk_floor_candidates"][pl["desk_floor"]])
        self.desk_floor_r = float(pl["desk_floor_radius_m"])
        self.zones = {k: tuple(v) for k, v in cfg["zones"].items()}
        self.zone_placements = {k: list(v) for k, v in pl["zone_placements"].items()}
        lo, hi = self.geom.aabb(next(iter(inner._cubes)))
        self.half_z = (hi[2] - lo[2]) / 2

    def placement_zone(self, placement: str) -> str | None:
        for z, ps in self.zone_placements.items():
            if placement in ps:
                return z
        return None

    def placement_of(self, cube: str) -> str:
        """Execution-world placement label of one cube: DESK_FLOOR / FLOOR_OTHER / L1..L4 / OTHER (held, in air)."""
        r = self.geom.region(cube)
        reg = r["region"]
        if reg == "floor":
            x, y = r["center"][0], r["center"][1]
            d = math.hypot(x - self.desk_floor_xy[0], y - self.desk_floor_xy[1])
            return "DESK_FLOOR" if d <= self.desk_floor_r else "FLOOR_OTHER"
        return reg if reg in BOARD_OF else "OTHER"

    def resting_pose(self, placement: str) -> list[float]:
        """Declared resident put-down pose [x, y, z, qx, qy, qz, qw] for a placement (shelf slot = shelf centre)."""
        if placement == "DESK_FLOOR":
            x, y = self.desk_floor_xy
            return [x, y, self.half_z, 0.0, 0.0, 0.0, 1.0]
        k = BOARD_OF[placement]
        x, y = self.geom.shelf_xy
        return [x, y, self.geom.board_top[k] + self.half_z + 0.001, 0.0, 0.0, 0.0, 1.0]

    def round_trip(self) -> dict:
        """For tests: every declared placement's resting pose classifies back to itself (checked by the caller)."""
        return {p: self.resting_pose(p) for p in ("DESK_FLOOR", *LAYERS)}
