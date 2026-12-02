"""HumanEmbodiment: visible proxy body (G0 humanoid x0.25, visual-only, non-colliding) at a zone, plus the pose a held
object is drawn at. No collision model: the proxy is not in KinDER's collision set (G0.7), so no safety claim."""

from __future__ import annotations

import math


class HumanEmbodiment:
    def __init__(self, cid: int, zones: dict, held_offset_m: float, held_z_m: float) -> None:
        import g07_proxy as gp
        self.zones = zones
        for z, v in zones.items():          # G0 HumanProxy reads its zone table; add declared G1 zones (AWAY)
            gp.ZONES[z] = tuple(v)
        self.proxy = gp.HumanProxy(cid)
        self.body = self.proxy.body
        self.zone: str | None = None
        self.held_offset_m, self.held_z_m = held_offset_m, held_z_m

    def set_zone(self, zone: str) -> dict:
        self.zone = zone
        return self.proxy.set_zone(zone)

    def held_pose(self) -> list[float]:
        """Held object drawn in front of the proxy, offset towards the robot's home base (0, 0)."""
        x, y, _ = self.zones[self.zone]
        d = math.hypot(x, y) or 1.0
        return [x - self.held_offset_m * x / d, y - self.held_offset_m * y / d, self.held_z_m, 0.0, 0.0, 0.0, 1.0]
