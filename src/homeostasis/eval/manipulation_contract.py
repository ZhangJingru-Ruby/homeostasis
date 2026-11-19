"""Shelf3D Manipulation Contract MC-v1 (W09 final sprint, spec sessions/2026-11-19_spec_final-sprint.md, Phase A).

EVALUATOR-ONLY. Reads simulator truth (pybullet AABBs, closest points, the true Shelf3DEnvConfig); nothing here may
feed a planner or controller. Planner-agnostic: the same tracker scores the KinDER bilevel planner and the hybrid
cuTAMP executor, through the KinderProbe hooks (start_plan_exec / after_step / finalize).

Target surface: Shelf3D board link 2 (links 0-3 = boards bottom-up, 4-5 = side supports; pybullet_helpers
create_pybullet_shelf). This is the layer KinDER's own place skill targets.

Per-episode fields (never collapsed into one score):
  grasp_success        cube0 grasp_active 0 -> 1 after a close (KinDER's grasp rule)
  carry_success        grasped, not released before the first open attempt, and at that attempt the cube center is
                       inside the board-2 footprint (shelf frame) and between the board-2 top and the board-3 bottom
  release_success      KinDER accepted a release (grasp_active 1 -> 0)
  on_target_layer      final cube AABB bottom - board-2 top in GAP_WINDOW_MM and the cube center inside the board-2
                       footprint: a GEOMETRIC SUPPORT PROXY (center of mass over the support region). KinDER has no
                       gravity or contact dynamics, so this is not a stability proof.
  penetration_ok       final max penetration cube <-> any shelf link <= PENETRATION_TOL_MM (pybullet closest points)
  floor_ok             min over executed steps of ARM/GRIPPER link AABB min z >= FLOOR_TOL_MM (the mobile base sits
                       on the floor by construction and is excluded). KinDER has no floor body,
                       so floor contact is never reverted; AABBs over-approximate links, so this is a conservative proxy.
  n_reverts_manip      collision-reverted env steps after the scan (the probe's plan_exec reverts; any planner/phase)
  strict_clean         release_success & on_target_layer & penetration_ok & floor_ok & n_reverts_manip == 0
                       & within_step_budget
  official_env_success KinDER goal_reached at termination (kept for compatibility; it accepts releases near any
                       shelf face and only checks cube z > shelf z + spacing - 0.05)
Tolerances are frozen in the spec before any comparison: the -0.5 mm gap bound and 0.5 mm penetration tolerance
absorb AABB / float error (E1 no-collision residual <= 0.012 mm); +5.0 mm = KinDER's min_placement_dist.
"""

from __future__ import annotations

import math

CONTRACT_VERSION = "MC-v1"
TARGET_LINK, ABOVE_LINK = 2, 3
GAP_WINDOW_MM = (-0.5, 5.0)
PENETRATION_TOL_MM = 0.5
FLOOR_TOL_MM = -10.0


def _yaw_from_quat(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def footprint_local(xy_world, shelf_xy, shelf_yaw: float) -> tuple[float, float]:
    """World xy -> shelf frame xy (the board footprint is axis-aligned in the shelf frame)."""
    dx, dy = xy_world[0] - shelf_xy[0], xy_world[1] - shelf_xy[1]
    c, s = math.cos(shelf_yaw), math.sin(shelf_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def support_margin_mm(local_xy, width: float, depth: float) -> float:
    """Distance (mm) from the cube center to the nearest board edge; negative = outside the footprint."""
    return min(width / 2 - abs(local_xy[0]), depth / 2 - abs(local_xy[1])) * 1000.0


class ContractTracker:
    """Geometry bookkeeping for one episode; all reads are side-effect free (getAABB / getClosestPoints)."""

    def __init__(self, inner) -> None:
        import pybullet as p
        self.p, self.inner, self.cid = p, inner, inner.physics_client_id
        self.shelf, self.cube = inner._shelf_id, inner._cubes["cube0"]
        cfg = inner.config
        self.width, self.depth = float(cfg.shelf_width), float(cfg.shelf_depth)
        pos, quat = p.getBasePositionAndOrientation(self.shelf, physicsClientId=self.cid)
        self.shelf_xy, self.shelf_yaw = (pos[0], pos[1]), _yaw_from_quat(quat)
        self.board_top = float(p.getAABB(self.shelf, TARGET_LINK, physicsClientId=self.cid)[1][2])
        self.above_bottom = float(p.getAABB(self.shelf, ABOVE_LINK, physicsClientId=self.cid)[0][2])
        self.arm_body = inner.robot.arm.robot_id
        self.min_robot_z = math.inf
        self.at_first_open = None

    def cube_geom(self) -> dict:
        p = self.p
        lo, hi = p.getAABB(self.cube, physicsClientId=self.cid)
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        loc = footprint_local(c, self.shelf_xy, self.shelf_yaw)
        return {"bottom_minus_board2_top_mm": round((lo[2] - self.board_top) * 1000, 3),
                "top_minus_board3_bottom_mm": round((hi[2] - self.above_bottom) * 1000, 3),
                "center_shelf_frame_mm": [round(loc[0] * 1000, 2), round(loc[1] * 1000, 2)],
                "center_z_m": round(c[2], 5),
                "support_margin_mm": round(support_margin_mm(loc, self.width, self.depth), 2)}

    def penetration(self) -> dict:
        pts = self.p.getClosestPoints(self.cube, self.shelf, 0.005, physicsClientId=self.cid)
        if not pts:
            return {"max_penetration_mm": 0.0, "link": None}
        d = min(pts, key=lambda r: r[8])
        return {"max_penetration_mm": round(max(0.0, -d[8]) * 1000, 3), "link": int(d[4])}

    def on_step(self, open_attempt_while_grasped: bool) -> None:
        p = self.p
        # a reverted step leaves the broadphase AABBs at the rejected pose; refresh (no effect on KinDER's checks,
        # which use getClosestPoints or call performCollisionDetection themselves)
        p.performCollisionDetection(physicsClientId=self.cid)
        b = self.arm_body
        for link in range(-1, p.getNumJoints(b, physicsClientId=self.cid)):
            z = p.getAABB(b, link, physicsClientId=self.cid)[0][2]
            if z < self.min_robot_z:
                self.min_robot_z = z
        if open_attempt_while_grasped and self.at_first_open is None:
            self.at_first_open = self.cube_geom()

    def finalize(self, events: dict, n_reverts_manip: int, success: bool | None, steps: int | None,
                 step_budget: int | None) -> dict:
        final = self.cube_geom()
        rec = {"final": final, "penetration": self.penetration(), "at_first_open": self.at_first_open,
               "min_arm_aabb_z_mm": None if self.min_robot_z == math.inf else round(self.min_robot_z * 1000, 2),
               "grasped": events.get("grasp_step") is not None,
               "released": events.get("release_step") is not None,
               "released_before_first_open": bool(events.get("release_step") is not None and (
                   not events.get("open_attempts_while_grasped")
                   or events["release_step"] < events["open_attempts_while_grasped"][0])),
               "n_reverts_manip": int(n_reverts_manip), "official_env_success": bool(success),
               "steps": steps, "step_budget": step_budget}
        return {"version": CONTRACT_VERSION, **rec, **classify(rec)}


def classify(rec: dict) -> dict:
    """Pure function of the recorded geometry (unit-tested). Returns the MC-v1 booleans + one failure category."""
    fin, fo = rec["final"], rec.get("at_first_open")
    grasp = bool(rec["grasped"])
    carry = bool(grasp and not rec["released_before_first_open"] and fo is not None
                 and fo["support_margin_mm"] >= 0 and fo["bottom_minus_board2_top_mm"] >= GAP_WINDOW_MM[0]
                 and fo["top_minus_board3_bottom_mm"] <= 0)
    release = bool(rec["released"])
    gap = fin["bottom_minus_board2_top_mm"]
    on_layer = bool(release and GAP_WINDOW_MM[0] <= gap <= GAP_WINDOW_MM[1] and fin["support_margin_mm"] >= 0)
    pen_ok = rec["penetration"]["max_penetration_mm"] <= PENETRATION_TOL_MM
    floor_ok = rec["min_arm_aabb_z_mm"] is None or rec["min_arm_aabb_z_mm"] >= FLOOR_TOL_MM
    no_revert = rec["n_reverts_manip"] == 0
    in_budget = rec.get("step_budget") is None or rec.get("steps") is None or rec["steps"] <= rec["step_budget"]
    strict = bool(release and on_layer and pen_ok and floor_ok and no_revert and in_budget)
    if strict:
        cat = "strict_clean"
    elif not grasp:
        cat = "no_grasp"
    elif not release:
        cat = "release_refused" if fo is not None else "never_attempted_release"
    elif not on_layer:
        cat = "released_off_target" if fin["support_margin_mm"] < 0 or gap > GAP_WINDOW_MM[1] else "released_below_top"
    elif not no_revert:
        cat = "collision_reverted"
    elif not pen_ok:
        cat = "penetration"
    elif not floor_ok:
        cat = "floor_penetration_proxy"
    else:
        cat = "step_budget"
    return {"grasp_success": grasp, "carry_success": carry, "release_success": release,
            "on_target_layer": on_layer, "penetration_ok": bool(pen_ok), "floor_ok": bool(floor_ok),
            "strict_clean": strict, "failure_category": cat}
