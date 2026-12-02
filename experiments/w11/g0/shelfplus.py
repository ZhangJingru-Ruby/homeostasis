"""W11 G0 Shelf3D+ feasibility library (spec 2026-12-01_spec_g0-feasibility + addendum v1.1).

PRIVILEGED FEASIBILITY DIAGNOSTIC: the planner is given the true simulator observation vector. Nothing here is a
perception claim. Upstream repos (kindergarden, kinder-baselines) are NOT modified; the two runtime patches below are
scoped to the calling process and documented in weeks/W11_*/experiments/G0/PATCHES.md.

  P1  layer_place_patch   GroundPlaceController.step: W09 D1 (follow shelf z) + the hard-coded board index 2 in the
                          place height becomes GroundPlaceController._g0_place_board (default 2 == upstream numerics)
  P2  targeted_models     SesameModels.goal_deriver -> {OnFixture(target, shelf), HandEmpty(robot)} for ONE named cube
                          (upstream goal: every cube OnFixture). OnFixture stays layer-agnostic: the requested layer is
                          enforced by P1 and verified by the evaluator, not by the symbolic goal.
Evaluator-only (reads pybullet truth, never fed to planner/controller): MultiObjectMonitor, DestContractTracker.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import textwrap
import time

import numpy as np

ENV_FMT = "kinder/KinematicShelf3D-o{n}-v0"
AGENT_KWARGS = dict(max_abstract_plans=10, samples_per_step=3, max_skill_horizon=1000,
                    heuristic_name="hff", planning_timeout=60.0)  # == W09 P0 / P3 / E1
MOVE_STEP_BUDGET = 500  # == W09 MAX_EVAL_STEPS, per MOVE
BOARDS = {0: "L1", 1: "L2", 2: "L3", 3: "L4"}  # create_pybullet_shelf links 0-3 = boards bottom-up
NONTARGET_TOL = {"translation_mm": 5.0, "rotation_deg": 2.0}  # addendum A1c (proposal; raw values reported)
CONTINUITY_TOL_M = 1e-6  # addendum A1d


# ------------------------------------------------------------------ env
def make_env(num_cubes: int, allow_state_access: bool = False):
    """allow_state_access (public KinDER kwarg) only for experimenter/resident-side pose overrides (G0.5, G0.7)."""
    import kinder
    kinder.register_all_environments()
    extra = {"allow_state_access": True} if allow_state_access else {}
    return kinder.make(ENV_FMT.format(n=num_cubes), render_mode="rgb_array", **extra)


def inner_env(env):
    return env.unwrapped._object_centric_env


def cube_names(env) -> list[str]:
    return sorted(inner_env(env)._cubes.keys(), key=lambda s: int(s[4:]))


# ------------------------------------------------------------------ P1: layer-parameterised place (+ W09 D1)
_ORIG_D1 = "                + self._sim.config.block_half_extents[0]\n            )\n"
_NEW_D1 = ("                + self._sim.config.block_half_extents[0]\n"
           "                + (target_surface_pose.position[2] - 0.02)  # W09 P3 patch: follow the target shelf z\n"
           "            )\n")
_ORIG_BOARD = "(self._sim.config.shelf_spacing + self._sim.config.shelf_height) * 2\n"
_NEW_BOARD = ("(self._sim.config.shelf_spacing + self._sim.config.shelf_height)"
              " * GroundPlaceController._g0_place_board  # W11 G0 P1: board index\n")


def apply_layer_place_patch() -> dict:
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    from homeostasis.planning import kinder_patch
    assert abs(Shelf3DEnvConfig().shelf_pose.position[2] - kinder_patch.DEFAULT_SHELF_Z) < 1e-12
    cls = m.GroundPlaceController
    if getattr(cls, "_g0_patch", None):
        return cls._g0_patch
    if getattr(cls, "_w09_p3_patch", None):
        raise RuntimeError("W09 D1 patch already applied in this process; P1 must be applied instead of it")
    raw = inspect.getsource(cls.step)
    if raw.count(_ORIG_D1) != 1 or raw.count(_ORIG_BOARD) != 1:
        raise RuntimeError("place-height code not found exactly once; KinDER skill changed")
    src = textwrap.dedent(raw.replace(_ORIG_D1, _NEW_D1).replace(_ORIG_BOARD, _NEW_BOARD))
    ns: dict = {}
    exec(compile(src, f"<w11_g0_p1:{m.__file__}>", "exec"), m.__dict__, ns)  # noqa: S102
    cls.step = ns["step"]
    cls._g0_place_board = 2
    cls._g0_patch = {"id": "P1", "patched": f"{m.__name__}.GroundPlaceController.step (D1 + board index)",
                     "original_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                     "patched_sha256": hashlib.sha256(src.encode()).hexdigest()}
    return cls._g0_patch


def set_place_board(board: int) -> None:
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    assert getattr(m.GroundPlaceController, "_g0_patch", None), "apply_layer_place_patch() first"
    m.GroundPlaceController._g0_place_board = int(board)


# ------------------------------------------------------------------ P2: per-object goal
def targeted_models(models, target: str):
    from relational_structs import GroundAtom
    from bilevel_planning.structs import RelationalAbstractGoal
    preds = {p.name: p for p in models.predicates}
    on_fixture, hand_empty = preds["OnFixture"], preds["HandEmpty"]
    abstractor = models.state_abstractor

    def goal_deriver(x):
        robot = x.get_object_from_name("robot")
        cube = x.get_object_from_name(target)
        shelf = x.get_object_from_name("shelf")
        return RelationalAbstractGoal({GroundAtom(on_fixture, [cube, shelf]), GroundAtom(hand_empty, [robot])},
                                      abstractor)

    return dataclasses.replace(models, goal_deriver=goal_deriver)


def build_agent(env, target: str | None, seed: int):
    """target None = upstream goal (all cubes OnFixture)."""
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    n = len(inner_env(env)._cubes)
    models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space, num_objects=n,
                                            config=Shelf3DEnvConfig())
    if target is not None:
        models = targeted_models(models, target)
    return BilevelPlanningAgent(models, seed=seed, **AGENT_KWARGS)


# ------------------------------------------------------------------ evaluator-only geometry
def _yaw(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rot_deg(q0, q1) -> float:
    d = abs(float(np.dot(np.asarray(q0), np.asarray(q1))))
    return math.degrees(2 * math.acos(min(1.0, d)))


class Geometry:
    """Evaluator-only region classifier: floor / board k (gap window + footprint) / none."""

    def __init__(self, inner) -> None:
        import pybullet as p
        from homeostasis.eval.manipulation_contract import GAP_WINDOW_MM
        self.p, self.inner, self.cid = p, inner, inner.physics_client_id
        cfg = inner.config
        self.width, self.depth, self.n_layers = float(cfg.shelf_width), float(cfg.shelf_depth), cfg.shelf_num_layers
        pos, quat = p.getBasePositionAndOrientation(inner._shelf_id, physicsClientId=self.cid)
        self.shelf_xy, self.shelf_yaw = (pos[0], pos[1]), _yaw(quat)
        self.board_top = [float(p.getAABB(inner._shelf_id, k, physicsClientId=self.cid)[1][2]) for k in range(self.n_layers)]
        self.board_bottom = [float(p.getAABB(inner._shelf_id, k, physicsClientId=self.cid)[0][2]) for k in range(self.n_layers)]
        self.gap = GAP_WINDOW_MM

    def aabb(self, name):
        return self.p.getAABB(self.inner._cubes[name], physicsClientId=self.cid)

    def local_xy(self, c):
        from homeostasis.eval.manipulation_contract import footprint_local
        return footprint_local(c, self.shelf_xy, self.shelf_yaw)

    def region(self, name) -> dict:
        from homeostasis.eval.manipulation_contract import support_margin_mm
        lo, hi = self.aabb(name)
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        loc = self.local_xy(c)
        margin = support_margin_mm(loc, self.width, self.depth)
        gaps = [(lo[2] - t) * 1000 for t in self.board_top]
        out = {"center": [round(v, 5) for v in c], "support_margin_mm": round(margin, 2),
               "bottom_minus_board_top_mm": [round(g, 3) for g in gaps], "region": "none"}
        if abs(lo[2]) * 1000 <= 1.0 and margin < 0:
            out["region"] = "floor"
        for k, g in enumerate(gaps):
            if self.gap[0] <= g <= self.gap[1] and margin >= 0:
                out["region"] = BOARDS[k]
        return out


class DestContractTracker:
    """MC-v1-dest(cube, board): MC-v1 (eval/manipulation_contract.py) with TARGET_LINK = board, ABOVE_LINK = board + 1
    and cube = the requested cube. classify() is reused unchanged; its input keys named *board2* / *board3* are
    measured against the TARGET board / the board above it (documented in G0/ledger.md, addendum A1e).
    Extension for multi-object scenes: penetration of the target against every other cube is reported separately
    (cube_cube_penetration_mm) and is part of selective strict success, not of classify()."""

    def __init__(self, inner, cube: str, board: int) -> None:
        import pybullet as p
        from homeostasis.eval.manipulation_contract import ContractTracker
        self._ct = ContractTracker.__new__(ContractTracker)  # reuse its methods with our own fields
        ct = self._ct
        ct.p, ct.inner, ct.cid = p, inner, inner.physics_client_id
        ct.shelf, ct.cube = inner._shelf_id, inner._cubes[cube]
        cfg = inner.config
        ct.width, ct.depth = float(cfg.shelf_width), float(cfg.shelf_depth)
        pos, quat = p.getBasePositionAndOrientation(ct.shelf, physicsClientId=ct.cid)
        ct.shelf_xy, ct.shelf_yaw = (pos[0], pos[1]), _yaw(quat)
        ct.board_top = float(p.getAABB(ct.shelf, board, physicsClientId=ct.cid)[1][2])
        ct.above_bottom = (float(p.getAABB(ct.shelf, board + 1, physicsClientId=ct.cid)[0][2])
                           if board + 1 < cfg.shelf_num_layers else math.inf)
        ct.arm_body = inner.robot.arm.robot_id
        ct.min_robot_z = math.inf
        ct.at_first_open = None
        self.board, self.cube_name, self.inner = board, cube, inner
        self.others = {n: i for n, i in inner._cubes.items() if n != cube}

    def on_step(self, open_attempt_while_grasped: bool) -> None:
        self._ct.on_step(open_attempt_while_grasped)

    def cube_cube_penetration_mm(self) -> dict:
        p, ct = self._ct.p, self._ct
        out = {}
        for n, i in self.others.items():
            pts = p.getClosestPoints(ct.cube, i, 0.005, physicsClientId=ct.cid)
            out[n] = 0.0 if not pts else round(max(0.0, -min(r[8] for r in pts)) * 1000, 3)
        return out

    def finalize(self, events, n_reverts, steps, budget) -> dict:
        rec = self._ct.finalize(events, n_reverts, None, steps, budget)
        rec["version"] = f"MC-v1-dest(cube={self.cube_name}, board={self.board}={BOARDS[self.board]})"
        rec["official_env_success"] = None  # env goal_reached is all-cubes; not a per-MOVE criterion
        rec["cube_cube_penetration_mm"] = self.cube_cube_penetration_mm()
        return rec


class MultiObjectMonitor:
    """Evaluator-only, per env step: every cube pose, held object (sim grasp state), collision reverts.
    Same probe interface as W09 KinderProbe (set_step / after_step) so W09 guarded_descent_release can drive it."""

    def __init__(self, env) -> None:
        import pybullet as p
        self.p, self.env, self.inner = p, env, inner_env(env)
        self.cid = self.inner.physics_client_id
        self.names = cube_names(env)
        from homeostasis.perception.perceived_state import field_index
        idx = field_index(env.observation_space)
        self.gi = {n: idx[(n, "grasp_active")] for n in self.names}
        self.geom = Geometry(self.inner)
        self.step, self.reverts, self.rows = 0, [], []
        orig = self.inner._robot_or_held_object_collision_exists

        def counted() -> bool:
            r = orig()
            if r:
                self.reverts.append(self.step)
            return r
        self.inner._robot_or_held_object_collision_exists = counted
        self.move = None
        self.moves = []
        self.record(0, None, None)

    def poses(self) -> dict:
        out = {}
        for n in self.names:
            pos, q = self.p.getBasePositionAndOrientation(self.inner._cubes[n], physicsClientId=self.cid)
            out[n] = (tuple(map(float, pos)), tuple(map(float, q)))
        return out

    def held(self) -> str | None:
        return self.inner._grasped_object

    def record(self, n, action, obs) -> None:
        ee = self.inner.robot.arm.get_end_effector_pose().position if hasattr(self.inner.robot.arm, "get_end_effector_pose") else None
        self.rows.append({"n": n, "poses": self.poses(), "held": self.held(),
                          "grasp_active": None if obs is None else {c: bool(obs[i] > 0.5) for c, i in self.gi.items()},
                          "open_cmd": None if action is None else bool(action[-1] > 0.5),
                          "ee": None if ee is None else tuple(map(float, ee))})

    # --- W09 probe interface
    def set_step(self, n: int) -> None:
        self.step = n

    def after_step(self, n: int, action, before, obs) -> None:
        self.record(n, action, obs)
        mv = self.move
        if mv is None:
            return
        t = mv["target"]
        b, a = before[self.gi[t]] > 0.5, obs[self.gi[t]] > 0.5
        ev = mv["events"]
        if a and not b and ev["grasp_step"] is None:
            ev["grasp_step"] = n
        if b and action[-1] > 0.5:
            ev["open_attempts_while_grasped"].append(n)
        mv["contract"].on_step(bool(b and action[-1] > 0.5))
        if b and not a and ev["release_step"] is None:
            ev["release_step"] = n
        for c in self.names:  # any non-target grasp is a selectivity failure (A1a)
            if c != t and obs[self.gi[c]] > 0.5:
                mv["nontarget_grasped"].add(c)

    # --- MOVE segments
    def begin_move(self, target: str, board: int) -> None:
        self.move = {"target": target, "board": board, "row0": len(self.rows) - 1, "rev0": len(self.reverts),
                     "events": {"grasp_step": None, "open_attempts_while_grasped": [], "release_step": None},
                     "contract": DestContractTracker(self.inner, target, board), "nontarget_grasped": set()}

    def end_move(self, steps: int) -> dict:
        mv, self.move = self.move, None
        t, board = mv["target"], mv["board"]
        seg = self.rows[mv["row0"]:]
        n_rev = len(self.reverts) - mv["rev0"]
        held = sorted({r["held"] for r in seg if r["held"] is not None})
        # A1a grasp identity: sim grasp state + which cube rose with the EE
        z0 = {c: seg[0]["poses"][c][0][2] for c in self.names}
        rise = {c: round(max(r["poses"][c][0][2] for r in seg) - z0[c], 4) for c in self.names}
        a1a = {"held_objects": held, "nontarget_grasp_active": sorted(mv["nontarget_grasped"]), "max_rise_m": rise,
               "pass": held == [t] and not mv["nontarget_grasped"]}
        # A1b destination specificity
        reg = {c: self.geom.region(c) for c in self.names}
        a1b = {"requested": BOARDS[board], "target_region": reg[t]["region"], "regions": reg,
               "pass": reg[t]["region"] == BOARDS[board]}
        # A1c non-target trajectory monitoring
        nt = {}
        for c in self.names:
            if c == t:
                continue
            p0, q0 = seg[0]["poses"][c]
            dx = max(float(np.linalg.norm(np.subtract(r["poses"][c][0], p0))) for r in seg) * 1000
            dr = max(_rot_deg(q0, r["poses"][c][1]) for r in seg)
            nt[c] = {"max_translation_mm": round(dx, 4), "max_rotation_deg": round(dr, 4), "n_samples": len(seg)}
        a1c = {"nontargets": nt, "tol": NONTARGET_TOL,
               "pass": all(v["max_translation_mm"] <= NONTARGET_TOL["translation_mm"]
                           and v["max_rotation_deg"] <= NONTARGET_TOL["rotation_deg"] for v in nt.values())}
        # A1e MC-v1-dest, two reporting windows (both kept; neither replaces the other):
        #   full_move  : every reverted step of the MOVE, incl. the post-release retreat
        #   w09_window : reverts up to and incl. the release step (+ GDR) -- the window W09 MC-v1 observed, because
        #                single-cube W09 episodes terminated at release (goal_reached) and never executed the retreat
        from homeostasis.eval.manipulation_contract import classify
        rev_steps = self.reverts[mv["rev0"]:]
        rel = mv["events"]["release_step"]
        pre = [s for s in rev_steps if rel is None or s <= rel]
        post = [s for s in rev_steps if rel is not None and s > rel]
        mc = mv["contract"].finalize(mv["events"], n_rev, steps, MOVE_STEP_BUDGET)
        mc_w09 = {**{k: mc[k] for k in ("final", "penetration", "at_first_open", "min_arm_aabb_z_mm", "grasped",
                                         "released", "released_before_first_open", "steps", "step_budget")},
                  "n_reverts_manip": len(pre)}
        mc_w09.update(classify(mc_w09))
        cc_ok = all(v <= 0.5 for v in mc["cube_cube_penetration_mm"].values())
        base = bool(a1a["pass"] and a1b["pass"] and a1c["pass"] and cc_ok)
        return {"target": t, "board": board, "destination": BOARDS[board], "steps": steps, "n_reverts": n_rev,
                "revert_steps": rev_steps, "revert_steps_post_release": post,
                "rows": [mv["row0"], len(self.rows) - 1], "events": mv["events"],
                "A1a_grasp_identity": a1a, "A1b_destination": a1b, "A1c_nontarget": a1c, "A1e_mc_v1_dest": mc,
                "A1e_mc_v1_dest_w09_window": {k: mc_w09[k] for k in ("n_reverts_manip", "strict_clean", "failure_category")},
                "cube_cube_ok": cc_ok,
                "selective_strict": bool(base and mc_w09["strict_clean"]),          # primary (W09-comparable window)
                "selective_strict_full_move": bool(base and mc["strict_clean"])}    # incl. retreat reverts

    def trajectory_array(self) -> dict:
        """(T, n_cubes, 7) poses + step index, for npz export (V-G0d)."""
        P = np.array([[list(r["poses"][c][0]) + list(r["poses"][c][1]) for c in self.names] for r in self.rows])
        return {"n": np.array([r["n"] for r in self.rows]), "poses": P, "names": np.array(self.names),
                "held": np.array([r["held"] or "" for r in self.rows])}


def snapshot(env) -> dict:
    """Pose snapshot for A1d continuity checks (evaluator-only)."""
    import pybullet as p
    inn = inner_env(env)
    return {n: list(p.getBasePositionAndOrientation(inn._cubes[n], physicsClientId=inn.physics_client_id)[0])
            + list(p.getBasePositionAndOrientation(inn._cubes[n], physicsClientId=inn.physics_client_id)[1])
            for n in cube_names(env)}


def continuity(a: dict, b: dict) -> dict:
    d = max(float(np.max(np.abs(np.subtract(a[n], b[n])))) for n in a)
    return {"max_abs_diff": d, "pass": d <= CONTINUITY_TOL_M}


# ------------------------------------------------------------------ one embodied MOVE
def execute_move(env, obs, info, monitor: MultiObjectMonitor, target: str | None, board: int, seed: int,
                 gdr=None, frame=None, agent=None, step0: int = 0) -> tuple[dict, np.ndarray, dict]:
    """Plan (privileged obs) + execute open loop in the same env. target None = upstream all-cubes goal.
    Returns (record, obs, info). Never resets the env."""
    from kinder_bilevel_planning.agent import AgentFailure
    from homeostasis.pipeline.episode import _grasping, guarded_descent_release
    set_place_board(board)
    rec = {"target": target, "board": board, "seed": seed, "provenance": "privileged feasibility diagnostic"}
    t0 = time.time()
    if agent is None:
        agent = build_agent(env, target, seed)
        rec["agent"] = "new"
    else:
        rec["agent"] = "reused"
    pre_plan = snapshot(env)
    try:
        agent.reset(obs, info)
        rec["plan_found"] = True
        rec["planning_vs_real_env"] = continuity(pre_plan, snapshot(env))  # A1d: planning must not touch the env
    except BaseException as e:  # noqa: BLE001
        rec.update(plan_found=False, outcome="planning", exception=f"{type(e).__name__}: {e}"[:400],
                   planning_time_s=round(time.time() - t0, 3))
        return rec, obs, info
    rec["planning_time_s"] = round(time.time() - t0, 3)
    rec["plan_length"] = len(agent._current_plan)
    rec["plan_actions_sha256"] = hashlib.sha256(np.stack(agent._planned_actions).tobytes()).hexdigest()
    monitor.begin_move(target or "cube0", board)
    t1, reason, n, terminated, truncated = time.time(), "max_steps", 0, False, False
    for k in range(1, MOVE_STEP_BUDGET + 1):
        try:
            action = agent.step()
        except AgentFailure as e:
            reason = f"plan_exhausted: {e}"
            break
        n = step0 + k
        monitor.set_step(n)
        before = obs
        obs, _, terminated, truncated, info = env.step(action)
        agent.update(obs, 0.0, terminated or truncated, info)
        monitor.after_step(n, action, before, obs)
        if frame is not None:
            frame()
        if truncated:
            reason = "truncated"
            break
        if gdr is not None and action[-1] > 0.5 and _grasping(before, env) and _grasping(obs, env):
            n, obs, terminated, truncated, rec["gdr"] = guarded_descent_release(
                env, obs, n, monitor, gdr, frame, max_steps=step0 + MOVE_STEP_BUDGET)
            reason = f"gdr_{rec['gdr']['end']}"
            break
    rec.update(exec_time_s=round(time.time() - t1, 3), loop_exit=reason, env_terminated=bool(terminated),
               env_truncated=bool(truncated), last_step=n)
    rec["eval"] = monitor.end_move(n - step0)
    rec["outcome"] = "selective_strict" if rec["eval"]["selective_strict"] else rec["eval"]["A1e_mc_v1_dest"]["failure_category"]
    return rec, obs, info
