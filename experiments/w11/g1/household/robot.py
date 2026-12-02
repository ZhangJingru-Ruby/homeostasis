"""Robot side: go-to-configuration controller (env.step only, no teleport) and the targeted MOVE executor.

MOVE = G0 `shelfplus.execute_move` (P1 layer place + P2 per-object goal + GDR as W09, new planner per MOVE), PRIVILEGED
planning (true observation vector). This wrapper adds explicit completion semantics and keeps the two MC-v1 windows
separate; it does not change `execute_move`, `classify()` or either strict window.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .scene import BOARD_OF

ARM_HOME = (0.0, -0.35, -3.142, -2.5, 0.0, -0.87, 1.571)  # Shelf3D reset arm joints (probe, seeds 0-2)
WRIST_JOINT = 5                                          # scan.ScanProtocol.wrist_joint_index
STEP = 0.38                                              # < max_action_mag 0.4
COMPLETIONS = ("plan_completed", "plan_exhausted_early", "planning_failed", "truncated", "step_budget", "exception")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def robot_config(inner) -> dict:
    b = inner.robot.get_base()
    return {"base": [float(b.x), float(b.y), float(b.rot)],
            "arm": [float(v) for v in inner._robot_arm.get_joint_positions()[:7]]}


class StepCounter:
    """Global env-step counter shared by observation motions and MOVEs (MOVE records number steps from step0)."""

    def __init__(self) -> None:
        self.n = 0
        self.terminated_seen: list[int] = []
        self.truncated_seen: list[int] = []

    def note(self, terminated: bool, truncated: bool) -> None:
        if terminated:
            self.terminated_seen.append(self.n)
        if truncated:
            self.truncated_seen.append(self.n)


def goto(env, counter: StepCounter, base, arm, mon=None, max_steps: int = 120, tol: float = 2e-3, stall: int = 6):
    """Drive base (x, y, yaw) and arm (7 joints) to a target with clipped deltas through env.step.

    Order: arm to target first (in place), then base. Returns (obs, report). A step whose motion is reverted
    (collision) makes no progress; `stall` consecutive no-progress steps mark the target unreachable."""
    inner = env.unwrapped._object_centric_env
    obs, rep = None, {"reached": False, "steps": 0, "no_progress": 0, "segments": []}
    t0 = time.time()
    for seg in ("arm", "base"):
        k_stall, n_seg = 0, 0
        while n_seg < max_steps:
            c = robot_config(inner)
            if seg == "arm":
                d_arm = np.array([_wrap(t - v) for t, v in zip(arm, c["arm"])])
                d_base = np.zeros(3)
                err = float(np.max(np.abs(d_arm)))
            else:
                d_base = np.array([base[0] - c["base"][0], base[1] - c["base"][1], _wrap(base[2] - c["base"][2])])
                d_arm = np.zeros(7)
                err = float(np.max(np.abs(d_base)))
            if err <= tol:
                break
            a = np.zeros(env.action_space.shape, dtype=np.float32)
            a[:3] = np.clip(d_base, -STEP, STEP)
            a[-8:-1] = np.clip(d_arm, -STEP, STEP)
            counter.n += 1
            if mon is not None:
                mon.set_step(counter.n)
            obs, _, term, trunc, _ = env.step(a)
            counter.note(term, trunc)
            n_seg += 1
            moved = max(abs(x - y) for x, y in zip(robot_config(inner)["base"] + robot_config(inner)["arm"],
                                                    c["base"] + c["arm"]))
            k_stall = k_stall + 1 if moved < 1e-6 else 0
            if k_stall >= stall:
                rep["no_progress"] += k_stall
                break
        rep["segments"].append({"segment": seg, "steps": n_seg, "final_err": round(err, 5)})
        rep["steps"] += n_seg
        if k_stall >= stall:
            break
    c = robot_config(inner)
    e_arm = max(abs(_wrap(t - v)) for t, v in zip(arm, c["arm"]))
    e_base = max(abs(base[0] - c["base"][0]), abs(base[1] - c["base"][1]), abs(_wrap(base[2] - c["base"][2])))
    rep.update(reached=bool(max(e_arm, e_base) <= 5 * tol), err_arm=round(e_arm, 5), err_base=round(e_base, 5),
               wall_s=round(time.time() - t0, 3))
    if obs is None:
        from .guard import refresh_obs
        obs = refresh_obs(env)
    return obs, rep


def pose_target(phase_level: str, checkpoint: int) -> dict:
    """Robot config of a D6r2 view: base at the reset origin, yaw = checkpoint * pi/8, wrist raised per phase.
    (Commanded open-loop values; T3 compares them with the configurations logged during an actual D6r2 scan.)"""
    raise_rad = {"S1": 0.0, "S1b": 0.45, "S2": 1.2}[phase_level]
    arm = list(ARM_HOME)
    arm[WRIST_JOINT] += raise_rad
    return {"base": [0.0, 0.0, _wrap(checkpoint * math.pi / 8)], "arm": arm}


# ------------------------------------------------------------------ MOVE + completion semantics
def classify_completion(rec: dict, step0: int) -> str:
    """Per-MOVE completion. `plan_exhausted: Ran out of planning steps, failure!` is raised by
    kinder_bilevel_planning.agent._get_action when the plan list is EMPTY, i.e. after the last planned action
    was executed. It is normal completion iff the number of executed actions equals the plan length."""
    if not rec.get("plan_found"):
        return "planning_failed"
    raw = str(rec.get("loop_exit") or "")
    executed = int(rec.get("last_step", step0)) - int(step0)
    if raw.startswith("plan_exhausted"):
        return "plan_completed" if executed == int(rec.get("plan_length", -1)) else "plan_exhausted_early"
    if raw == "truncated":
        return "truncated"
    if raw == "max_steps":
        return "step_budget"
    if raw.startswith("gdr_"):
        return raw
    return "exception"


def move(env, obs, info, mon, counter: StepCounter, target: str, dest: str, seed: int, gdr=True, frame=None):
    import shelfplus as sp
    from homeostasis.planning.place_refinement import GDRParams, GDR_DEFAULTS
    step0 = counter.n
    g = GDRParams.from_dict(GDR_DEFAULTS) if gdr else None
    t0, crashed = time.time(), False
    try:
        rec, obs, info = sp.execute_move(env, obs, info, mon, target, BOARD_OF[dest], seed, gdr=g, frame=frame,
                                         step0=step0)
    except BaseException as e:  # noqa: BLE001  (crash inside execution, not a planning failure)
        rec, crashed = {"plan_found": None, "wrapper_exception": f"{type(e).__name__}: {e}"[:400]}, True
        mon.move = None
    rec["step0"] = step0
    rec["loop_exit_raw"] = rec.get("loop_exit")
    rec["completion"] = "exception" if crashed else classify_completion(rec, step0)
    if rec.get("last_step"):
        counter.n = int(rec["last_step"])
    if rec.get("env_terminated"):
        counter.terminated_seen.append(counter.n)
    ev = rec.get("eval") or {}
    rec["placement_success"] = bool(ev.get("selective_strict", False))            # W09 MC window
    rec["full_move_strict"] = bool(ev.get("selective_strict_full_move", False))   # incl. post-release retreat
    rec["dest"] = dest
    rec["wall_s"] = round(time.time() - t0, 3)
    return rec, obs, info


def robot_side_report(rec: dict) -> dict:
    """What the robot itself knows about its MOVE (own planner/executor), for PublicHistory. No evaluator fields."""
    return {"target": rec.get("target"), "dest": rec.get("dest"), "completion": rec.get("completion"),
            "plan_found": bool(rec.get("plan_found"))}
