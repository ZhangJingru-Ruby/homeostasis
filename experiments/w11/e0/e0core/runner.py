"""E0 runner: the G1 turn-based household loop with E0 components (DESIGN §11). No G1 file is edited.

Per tick: resident.step -> observer.observe -> history.append -> policy.act (forced WAIT before intervention_start)
-> [MOVE (resident paused) -> post-MOVE observation -> resident awareness] -> EvaluatorLite.record ->
EvaluatorE0.record. Identical to household.scheduler.run_rollout for compat cases (T-compat proves it).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from household.evaluator import EvaluatorLite
from household.guard import StateWriteGuard, refresh_obs
from household.history import PublicHistory
from household.observer import Observer, TruthAccess
from household.policy import POLICIES, Policy
from household.resident import HumanEmbodiment, Resident, ResidentBehavior, ResidentExecutor, ResidentObservation
from household.resident.behavior import rng_streams
from household.robot import StepCounter, move, robot_side_report
from household.scene import SceneBinding

from .awareness import ResidentAwareness, ResidentSight
from .behavior import ResidentBehaviorE0, ResidentMemoryE0
from .cases import G1_SCENARIOS, make_compat_case
from .config import household_cfg, load_e0
from .evaluator import EvaluatorE0

PROBE_TIER = "probe_privileged_schedule"


class MoveAt(Policy):
    """Design diagnostic, NOT a contender: MOVE(obj detected at DESK_FLOOR at tick k, WHERE) at tick k, else WAIT.
    Its schedule k is chosen by the experimenter from the matched Never run (privileged)."""
    name = "MoveAt"
    tier = PROBE_TIER

    def __init__(self, where: str, k: int, obj: str = "cube1") -> None:
        super().__init__(where)
        self.k, self.obj = int(k), obj

    def act(self, history) -> dict:
        e = history.entries[-1]
        if e["tick"] == self.k and self.obj in self._candidates(e):
            return self._move(self.obj)
        return {"action": "WAIT"}


def compat_cases(e0: dict, seeds=(0, 1, 2)) -> list[dict]:
    cfg = household_cfg(e0, "H0")
    out = []
    for sc in G1_SCENARIOS:
        for s in seeds:
            g1b = ResidentBehavior(sc, cfg["resident"], rng_streams(s)["intentions"])
            out.append(make_compat_case(e0, sc, s, g1b.d))
    return out


def make_behavior(case: dict, cfg: dict):
    if case["kind"] == "compat":
        g1b = ResidentBehavior(case["family"], cfg["resident"], rng_streams(case["g1_seed"])["intentions"])
        return ResidentBehaviorE0.compat(g1b, cfg["resident"])
    return ResidentBehaviorE0(case["activities"], cfg["resident"], case["object"])


def run_id(case: dict, policy: str, awareness: str, probe_k: int | None = None, mode: str = "visibility_filtered") -> str:
    pol = f"MoveAt{probe_k}" if probe_k is not None else policy
    rid = f"{case['case_id']}|{pol}|{awareness}"
    return rid + ("" if mode == "visibility_filtered" else f"|{mode}")


def _sg_observer_cls():
    """A5 Stage 3: human channel from the frozen A5 detector on robot RGB-D (experiments/w11/a5/sg_observer.py)."""
    import sys
    a5 = Path(__file__).resolve().parents[2] / "a5"
    if str(a5) not in sys.path:
        sys.path.insert(0, str(a5))
    from sg_observer import SGHumanObserver
    return SGHumanObserver


def obs_mode_label(observer) -> str:
    return "sg_full" if str(getattr(observer, "mode", "")).startswith("human:sensor_grounded|objects:sensor_grounded") else ""


def _loop_recon():
    """W11 sg-loop: reconstructed planning for every MOVE (experiments/w11/recon/loop_recon.py)."""
    import sys
    r = Path(__file__).resolve().parents[2] / "recon"
    if str(r) not in sys.path:
        sys.path.insert(0, str(r))
    import loop_recon
    return loop_recon


def _a6_observer_cls():
    """A6: budgeted one-pose-per-tick observer with glance (experiments/w11/a6/sched_observer.py)."""
    import sys
    a6 = Path(__file__).resolve().parents[2] / "a6"
    if str(a6) not in sys.path:
        sys.path.insert(0, str(a6))
    from sched_observer import ScheduledObserver
    return ScheduledObserver


SCENE_CONDITIONS = ("decoy_shelfside", "occluder_desk")


def add_scene_condition(inner, binding, cond: str) -> dict:
    """Static VISUAL-ONLY stress bodies (no collision shape, mass 0), declared geometry from a5_v1.toml [frames]:
    decoy_shelfside = white human-sized capsule (r 0.2, len 1.2, z 0.8) at the SHELF_SIDE zone pose (the A5 FP case);
    occluder_desk   = brown panel (half 0.05 x 0.35 x 0.95) at 0.15 of the way from the DESK zone pose toward the
                      S2-6 wrist camera position (fixed, from the A5 calibration render), facing the camera."""
    import math
    import tomllib
    import pybullet as p
    assert cond in SCENE_CONDITIONS, cond
    f = tomllib.loads((Path(__file__).resolve().parents[2] / "a5" / "configs" / "a5_v1.toml").read_text())["frames"]
    cid = inner.physics_client_id
    zx, zy = (float(v) for v in binding.zones[("SHELF_SIDE" if cond == "decoy_shelfside" else "DESK")][:2])
    if cond == "decoy_shelfside":
        vis = p.createVisualShape(p.GEOM_CAPSULE, radius=0.2, length=1.2, rgbaColor=f["white_rgba"], physicsClientId=cid)
        bid = p.createMultiBody(0, -1, vis, [zx, zy, 0.8], [0, 0, 0, 1], physicsClientId=cid)
        return {"condition": cond, "body": "visual_capsule", "xyz": [zx, zy, 0.8]}
    cam = list(OCCLUDER_CAM_XY)
    dx, dy = cam[0] - zx, cam[1] - zy
    d = math.hypot(dx, dy)
    ux, uy = dx / d, dy / d
    fr = f["occluder_frac_to_camera"]
    cx, cy = zx + ux * d * fr, zy + uy * d * fr
    he = f["occluder_half_extents"]
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=f["occluder_rgba"], physicsClientId=cid)
    bid = p.createMultiBody(0, -1, vis, [cx, cy, he[2]], p.getQuaternionFromEuler([0, 0, math.atan2(uy, ux)]),
                            physicsClientId=cid)
    return {"condition": cond, "body": "visual_panel", "xyz": [round(cx, 3), round(cy, 3), he[2]], "cam_xy": cam}


# S2-6 wrist camera xy from FK at the fixed pose (A5 calibration frame data/seed200/s200_c00_nominal_S2-6_wrist.npz,
# T[:2, 3]; identical across seeds). Declared constant so the robot does not move before tick 0.
OCCLUDER_CAM_XY = (-0.3006, 0.2985)


def run_case(case: dict, policy_name: str, awareness: str, out: Path, mode: str = "visibility_filtered",
             probe_k: int | None = None, save_frames: bool = False, policy_factory=None, pre_move_hook=None) -> dict:
    """policy_factory (additive, W11 E1): callable(where, privileged_commitment_fn) -> policy; None = E0 behaviour."""
    import shelfplus as sp
    e0 = load_e0()
    cfg = household_cfg(e0, case["household"])
    case = dict(case, initial=dict(cfg["initial"]))
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.time()
    T, seed = int(case["T"]), int(case["env_seed"])
    rid = run_id(case, policy_name, awareness, probe_k, mode)
    res = {"run_id": rid, "case_id": case["case_id"], "case_kind": case["kind"], "household": case["household"],
           "family": case["family"], "params": case["params"], "policy": policy_name if probe_k is None else "MoveAt",
           "probe_k": probe_k, "policy_tier": PROBE_TIER if probe_k is not None else "contender",
           "awareness": awareness, "observer_mode": mode, "T": T, "env_seed": seed,
           "intervention_start": case["intervention_start"], "config_version": e0["version"],
           "tier": "T2-embodied, decision=" + (mode.replace("sg_human", "sg_human(human:sensor_grounded|objects:visibility_filtered)")) + ", planning=privileged", "turn_based": True}
    res["patch"] = sp.apply_layer_place_patch()
    env = sp.make_env(2, allow_state_access=True)
    obs, info = env.reset(seed=seed)
    inner = sp.inner_env(env)
    guard = StateWriteGuard(inner)
    binding = SceneBinding(cfg, inner)
    behavior = make_behavior(case, cfg)
    res["intention_sha"] = behavior.intention_sha()
    guard.set_cube_poses("scenario_setup", {o: binding.resting_pose(p) for o, p in cfg["initial"].items()}, tick=-1)
    rc = cfg["resident"]
    emb = HumanEmbodiment(inner.physics_client_id, binding.zones, rc["held_offset_m"], rc["held_z_m"])
    emb.set_zone("SHELF_SIDE")
    mon = sp.MultiObjectMonitor(env)
    counter = StepCounter()
    recon_bgs, recon_log = None, []
    if "recon" in mode.split("+")[1:]:          # W11 sg-loop (additive): reconstructed planning for every MOVE
        lr = _loop_recon()
        emb.set_zone("AWAY")
        recon_bgs = lr.calibrate_background(env, inner, guard, counter, mon)   # declared calibration, before tick 0
        guard.set_cube_poses("scenario_setup", {o: binding.resting_pose(p) for o, p in cfg["initial"].items()}, tick=-1)
        emb.set_zone("SHELF_SIDE")
    state = {"obs": refresh_obs(env)}

    def refresh():
        state["obs"] = refresh_obs(env)

    robs = ResidentObservation(binding)
    executor = ResidentExecutor(guard, binding, robs, emb, refresh)
    memory = ResidentMemoryE0(rc["theta"], dict(cfg["initial"]))
    resident = Resident(behavior, memory, robs, executor, emb)
    aware = ResidentAwareness(awareness, memory, behavior, ResidentSight(binding))
    truth = TruthAccess(binding, emb)
    oc = cfg["observation"]
    obs_mode, *mflags = mode.split("+")                  # W11 (additive): "<observer>[+<scene>][+recon]"
    scene_cond = next((f for f in mflags if f in SCENE_CONDITIONS), "")
    stress = add_scene_condition(inner, binding, scene_cond) if scene_cond else None
    res["scene_condition"] = stress
    obs_cls = Observer
    if obs_mode == "sg_human":
        obs_cls = _sg_observer_cls()
        obs_mode = "visibility_filtered"                    # parent path for the object channel; label replaced
    elif obs_mode == "vf_sched":                            # W11 A6 (additive): one pose per tick + glance
        obs_cls = _a6_observer_cls()
        obs_mode = "visibility_filtered"
    extra_kw = {}
    if obs_mode == "sg_full":                               # W11 sg-loop: human + objects from robot sensors
        assert recon_bgs is not None, "sg_full requires +recon (no sim identity can reach the planner)"
        import numpy as _np
        _loop_recon()
        from sg_objects import SGFullObserver
        obs_cls, obs_mode = SGFullObserver, "visibility_filtered"
        extra_kw = {"binding": binding, "bgs": {k: v.astype(_np.float16).astype(float) for k, v in recon_bgs.items()}}
    observer = obs_cls(env, counter, mon, [tuple(p) for p in oc["poses"]], obs_mode, truth,
                       {"proxy": emb.body, **inner._cubes}, list(binding.zones),
                       oc["coverage_human"], oc["coverage_objects"], int(oc["tau_px"]),
                       frame_dir=(out / "frames") if save_frames else None, **extra_kw)
    where = cfg["robot"]["where"]
    if policy_factory is not None:   # PRIVILEGED channel: only E1 condition E may use it (labelled in its tier)
        policy = policy_factory(where, lambda: bool(behavior.committed or executor.holding == case["object"]))
        res["policy_tier"] = getattr(policy, "tier", "contender")
    else:
        policy = MoveAt(where, probe_k, case["object"]) if probe_k is not None else \
            POLICIES[policy_name](where, int(cfg["policy"]["history_v0_m"]))
    history = PublicHistory(int(cfg["time"]["tick_household_min"]))
    objects = sorted(inner._cubes)
    placements = lambda: {o: binding.placement_of(o) for o in objects}  # noqa: E731
    ev_lite = EvaluatorLite(binding, behavior, emb)
    ev = EvaluatorE0(behavior, memory, placements, objects, case, awareness)
    moves, obs_log, a6_log = [], [], []
    for t in range(T):
        ev.before_resident()
        rr = resident.step(t)
        pre = placements()
        oe = observer.observe(t, "obs")
        obs_log.append(oe)
        history.append_observation(oe)
        forced = t < int(case["intervention_start"])
        action = {"action": "WAIT"} if forced else policy.act(history)
        if pre_move_hook is not None and action["action"] == "MOVE":     # W11 A6 (additive; None = E0 behaviour)
            action, glance, a6rec = pre_move_hook(t, action, observer, history, policy)
            if glance is not None:
                obs_log.append(glance)
            if action["action"] == "MOVE" and placements()[action["target"]] != "DESK_FLOOR":
                # PRIVILEGED harness guard (evaluator-side): never execute a MOVE whose object is not where the stale
                # belief says; physically this would be a failed grasp. Counted, labelled, not visible to the policy
                # beyond its own action being WAIT.
                a6rec["harness_prevented_stale_execution"] = True
                a6rec["true_placement"] = placements()[action["target"]]
                action = {"action": "WAIT"}
            a6_log.append(a6rec)
        mrec = None
        plan_from = observer.obs
        if recon_bgs is not None and action["action"] == "MOVE":
            pobs, rrec = _loop_recon().plan_obs(env, inner, binding, counter, mon, recon_bgs)
            recon_log.append({"tick": t, **rrec})
            if pobs is None:
                action = {"action": "WAIT"}          # perception failed: no MOVE on an unreconstructed world
            else:
                plan_from = pobs
        ev_action = action
        if action["action"] == "MOVE" and obs_mode_label(observer) == "sg_full":
            # robot-side: its target is a tracker label; the planner slot is the role slot "cube1" (loop_recon).
            # evaluator-side (truth): which object is physically on DESK_FLOOR; must match the role slot.
            true_obj = next((o for o, pl in placements().items() if pl == "DESK_FLOOR"), None)
            recon_log.append({"tick": t, "robot_label": action["target"], "true_object_on_desk_floor": true_obj,
                              "role_slot": "cube1", "match": true_obj == "cube1"})
            ev_action = dict(action, target=true_obj or "cube1")
        if action["action"] == "MOVE":
            mrec, o2, info = move(env, plan_from, info, mon, counter, "cube1" if ev_action is not action else
                                  action["target"], action["dest"], seed, gdr=bool(cfg["robot"]["gdr"]))
            mrec["tick"] = t
            moves.append(mrec)
            post = observer.observe(t, "post")
            obs_log.append(post)
            report = robot_side_report(mrec)
            history.attach_robot(action, report, post)
            aware.on_robot_move(t, report, emb.zone)
        else:
            history.attach_robot(action)
        ev_lite.record(t, rr, ev_action if action["action"] == "MOVE" else action, mrec, executor.holding)
        ev.record(t, rr, emb.zone, pre, ev_action if action["action"] == "MOVE" else action, forced, mrec,
                  executor.holding)
    for mv, c in zip(moves, ev_lite.consequences(moves)):
        mv["household_consequence"] = c
    lite = ev_lite.summary(moves, T)
    lite["script_unfinished"] = lite.pop("censored")       # EvaluatorLite `censored` != A4 CENSORED
    res["metrics_lite"] = lite
    fin = ev.finalize([int(g) for g in e0["metrics"]["G_ticks"]])
    res["e0"] = {k: fin[k] for k in ("a4", "effort", "robot", "translation")}
    res["moves"] = [{k: mv.get(k) for k in ("tick", "target", "dest", "completion", "loop_exit_raw", "plan_found",
                                            "plan_length", "step0", "last_step", "placement_success",
                                            "full_move_strict", "household_consequence", "outcome", "exception",
                                            "planning_time_s", "exec_time_s", "wall_s")} for mv in moves]
    res["history_problems"] = history.validate()
    res["state_writes"] = guard.summary()
    res["env_flags"] = {"n_terminated_steps": len(counter.terminated_seen), "env_steps_total": counter.n}
    res["unreached_poses"] = sum(len(o["_diag"]["unreached"]) for o in obs_log)
    res["memory_changes"] = memory.changes
    res["awareness_log"] = aware.log
    if recon_bgs is not None:
        res["recon_log"] = recon_log
        res["tier"] = res["tier"].replace("planning=privileged", "planning=reconstructed(perceived cube poses + declared priors)")
    if pre_move_hook is not None:
        res["a6_log"] = a6_log
        res["tracker_log"] = getattr(getattr(policy, "tracker", None), "log", None)
    res["behavior_log"] = behavior.log
    res["intentions"] = behavior.intentions
    res["wall_clock_s"] = round(time.time() - t_wall, 2)
    (out / "history.jsonl").write_text(history.to_jsonl())
    (out / "trace.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in ev.rows) + "\n")
    (out / "a4_log.json").write_text(json.dumps({"intentions": fin["intentions"], "events": fin["events"]},
                                                default=str))
    (out / "observations.jsonl").write_text("\n".join(json.dumps(o, default=str) for o in obs_log) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    env.close()
    return res
