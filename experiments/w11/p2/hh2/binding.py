"""SceneBinding v2: zones (resident), placements = support regions with named slots (objects), declared routes,
clear regions (footprint geometry), robot capability declaration. Environment-specific DATA (TOML); the logic here is
environment-independent. All values are declared priors (provenance `prior`).
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
Rect = tuple[float, float, float, float]   # xmin, xmax, ymin, ymax


def rect_overlap(a: Rect, b: Rect) -> float:
    """Overlap area of two axis-aligned rectangles (0 if they only touch)."""
    w = min(a[1], b[1]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[2], b[2])
    return w * h if (w > 0 and h > 0) else 0.0


def footprint(xy, half_extents, yaw: float = 0.0) -> Rect:
    """xy AABB of a box with the given half extents rotated by yaw."""
    hx, hy = half_extents[0], half_extents[1]
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    ex, ey = hx * c + hy * s, hx * s + hy * c
    return (xy[0] - ex, xy[0] + ex, xy[1] - ey, xy[1] + ey)


@dataclass(frozen=True)
class Placement:
    name: str
    zone: str
    kind: str
    rect: Rect
    z_top: float
    slots: dict


class SceneBinding:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.version = cfg["version"]
        self.half = tuple(cfg["object_half_extents"])
        self.zones = {k: tuple(v) for k, v in cfg["zones"].items()}
        self.placements = {k: Placement(k, v["zone"], v["kind"], tuple(v["rect"]), float(v["z_top"]),
                                        {s: tuple(p) for s, p in v["slots"].items()})
                           for k, v in cfg["placements"].items()}
        self.clear_regions = {k: {"placement": v["placement"], "rect": tuple(v["rect"])}
                              for k, v in cfg.get("clear_regions", {}).items()}
        self.routes = {}
        for k, pts in cfg["routes"].items():
            a, b = k.split("|")
            self.routes[(a, b)] = [tuple(p) for p in pts]
            self.routes[(b, a)] = [tuple(p) for p in reversed(pts)]
        self.robot = dict(cfg["robot"])
        self.roles = {"workspace": "WORKTOP", "workspace_zone": "DESK", "away_zone": "AWAY", "prep_region": "PREP",
                      "slot_park": "park", "slot_prep": "prep", "slot_side": "side", **cfg.get("roles", {})}
        self.observation = dict(cfg.get("observation", {}))

    @classmethod
    def load(cls, name: str = "shelf3d_plus_p2") -> "SceneBinding":
        return cls(tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text()))

    # ------------------------------------------------------------------ resident geometry
    def zone_placements(self, zone: str) -> list[str]:
        return [p.name for p in self.placements.values() if p.zone == zone]

    def placement_zone(self, placement: str) -> str:
        return self.placements[placement].zone

    def route(self, a: str, b: str) -> list[tuple]:
        if a == b:
            return [self.zones[a][:2]]
        return self.routes.get((a, b)) or [self.zones[a][:2], self.zones[b][:2]]

    def route_length(self, a: str, b: str) -> float:
        pts = self.route(a, b)
        return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))

    def point_on_route(self, a: str, b: str, frac: float) -> tuple[float, float]:
        """Visual interpolation along the declared polyline (not collision-checked)."""
        pts = self.route(a, b)
        total = self.route_length(a, b)
        if total <= 0:
            return pts[0]
        d = max(0.0, min(1.0, frac)) * total
        for p, q in zip(pts, pts[1:]):
            seg = math.dist(p, q)
            if d <= seg:
                f = d / seg if seg else 0.0
                return (p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]))
            d -= seg
        return pts[-1]

    # ------------------------------------------------------------------ objects
    def slot_xy(self, placement: str, slot: str) -> tuple[float, float]:
        return self.placements[placement].slots[slot]

    def resting_pose(self, placement: str, slot: str) -> list[float]:
        p = self.placements[placement]
        x, y = p.slots[slot]
        return [x, y, p.z_top + self.half[2] + (0.001 if p.kind == "shelf" else 0.0), 0.0, 0.0, 0.0, 1.0]

    def classify(self, pose) -> str:
        """Placement label of a pose (truth geometry): support region whose rect contains xy and whose top matches z."""
        x, y, z = pose[:3]
        for p in self.placements.values():
            if p.rect[0] <= x <= p.rect[1] and p.rect[2] <= y <= p.rect[3] and abs(z - (p.z_top + self.half[2])) < 0.03:
                return p.name
        return "OTHER"

    def obstructions(self, region: str, fps: dict) -> dict:
        """Objects whose xy footprint overlaps the clear region: {obj: overlap_m2}. fps = {obj: Rect} of resting objects
        on the region's support placement only."""
        r = self.clear_regions[region]["rect"]
        out = {}
        for o, fp in fps.items():
            a = rect_overlap(r, fp)
            if a > 0:
                out[o] = round(a, 6)
        return out
