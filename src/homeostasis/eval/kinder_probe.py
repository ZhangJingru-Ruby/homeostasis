"""Evaluator-only instrumentation of the REAL KinDER Shelf3D env (W09 S1; logic lifted from E1 e1_tolerance.py).

Reads simulator truth (pybullet AABBs, the env's collision check); nothing here is fed to the agent or planner.
  reverts      motion steps the env reverted because the robot or held cube collided (wraps the env's own check,
               returning the same value; per phase: "scan" replay vs "plan_exec")
  events       grasp / open attempts while grasped / release steps; cube geometry at release and at the end
  release gap  cube AABB bottom - true layer-2 AABB top (mm) at the release step
  on_top       released with -0.5 <= gap <= 5 mm and the final cube center inside the true board footprint
  clean        official success and 0 reverted plan_exec steps (pre-registered for E2/E3, DECISIONS 2026-11-18)
  contract     MC-v1 strict manipulation contract (eval/manipulation_contract.py; W09 final sprint), in its own
               top-level key so the E1-E3 fields above stay byte-identical
"""

from __future__ import annotations

ON_TOP_GAP_MM = (-0.5, 5.0)
LAYER = 2  # the KinDER place skill targets layer index 2


class KinderProbe:
    def __init__(self, env) -> None:
        self.inner = env.unwrapped._object_centric_env
        self.phase, self.step, self.reverts = "scan", 0, []
        self.events = {"grasp_step": None, "open_attempts_while_grasped": [], "release_step": None}
        orig = self.inner._robot_or_held_object_collision_exists

        def counted() -> bool:  # same return value; only records reverted steps
            r = orig()
            if r:
                self.reverts.append([self.phase, self.step])
            return r

        self.inner._robot_or_held_object_collision_exists = counted
        self._gi = None
        self.layer_top_z = None
        self.contract = None      # MC-v1 tracker, created at start_plan_exec
        self.step_budget = None   # set by the runner (informational for MC-v1 within_step_budget)

    def start_plan_exec(self, space) -> None:
        import pybullet as p
        from homeostasis.perception.perceived_state import field_index
        self.phase = "plan_exec"
        self._gi = field_index(space)[("cube0", "grasp_active")]
        self.layer_top_z = float(p.getAABB(self.inner._shelf_id, LAYER, physicsClientId=self.inner.physics_client_id)[1][2])
        from homeostasis.eval.manipulation_contract import ContractTracker
        self.contract = ContractTracker(self.inner)

    def cube_geom(self) -> dict:
        import pybullet as p
        lo, hi = p.getAABB(self.inner._cubes["cube0"], physicsClientId=self.inner.physics_client_id)
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        sp = self.inner.config.shelf_pose.position
        return {"bottom_minus_layer2_top_mm": round((lo[2] - self.layer_top_z) * 1000, 3),
                "center_minus_shelf_xy_mm": [round((c[0] - sp[0]) * 1000, 2), round((c[1] - sp[1]) * 1000, 2)]}

    def after_step(self, n: int, action, obs_before, obs_after) -> None:
        ev = self.events
        before, after = obs_before[self._gi] > 0.5, obs_after[self._gi] > 0.5
        if after and not before and ev["grasp_step"] is None:
            ev["grasp_step"] = n
        if before and action[-1] > 0.5:
            ev["open_attempts_while_grasped"].append(n)
        if self.contract is not None:
            self.contract.on_step(bool(before and action[-1] > 0.5))
        if before and not after and ev["release_step"] is None:
            ev["release_step"] = n
            ev["at_release"] = self.cube_geom()

    def set_step(self, n: int) -> None:
        self.step = n

    def finalize(self, success: bool | None) -> dict:
        """Returns events, reverts and derived metrics; call after execution (or after a planning failure)."""
        out = {"reverts": {"scan": sum(1 for ph, _ in self.reverts if ph == "scan"),
                           "plan_exec": [s for ph, s in self.reverts if ph == "plan_exec"]}}
        if self.layer_top_z is None or success is None:  # never executed (planning failure / error)
            return out
        self.events["final"] = self.cube_geom()
        out["events"] = self.events
        rel = self.events.get("at_release") or {}
        gap = rel.get("bottom_minus_layer2_top_mm")
        xy = self.events["final"]["center_minus_shelf_xy_mm"]
        hw, hd = self.inner.config.shelf_width / 2 * 1000, self.inner.config.shelf_depth / 2 * 1000
        on_top = bool(gap is not None and ON_TOP_GAP_MM[0] <= gap <= ON_TOP_GAP_MM[1]
                      and abs(xy[0]) <= hw and abs(xy[1]) <= hd)
        clean = bool(success) and not out["reverts"]["plan_exec"]
        out["metrics"] = {"release_gap_mm": gap, "on_top": on_top, "clean": clean, "supported": clean and on_top,
                          "n_reverts_plan_exec": len(out["reverts"]["plan_exec"])}
        out["contract"] = self.contract.finalize(self.events, len(out["reverts"]["plan_exec"]), bool(success),
                                                 self.step, self.step_budget)
        if success:
            out["outcome_detail"] = "success"
        elif self.events["release_step"] is None and self.events["open_attempts_while_grasped"]:
            out["outcome_detail"] = "exec_release_refused"
        elif out["reverts"]["plan_exec"]:
            out["outcome_detail"] = "exec_collision"
        else:
            out["outcome_detail"] = "exec_other"
        return out


def camera_strip(env):
    """Visualization only: overview | base | wrist renders (same as p0_privileged_baseline.camera_strip)."""
    import numpy as np
    inner = env.unwrapped._object_centric_env
    return np.concatenate([inner.render(), inner.render_base_camera(), inner.render_ee_camera()], axis=1)
