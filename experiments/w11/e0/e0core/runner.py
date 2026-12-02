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


def run_case(case: dict, policy_name: str, awareness: str, out: Path, mode: str = "visibility_filtered",
             probe_k: int | None = None, save_frames: bool = False) -> dict:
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
           "tier": "T2-embodied, decision=" + mode + ", planning=privileged", "turn_based": True}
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
    observer = Observer(env, counter, mon, [tuple(p) for p in oc["poses"]], mode, truth,
                        {"proxy": emb.body, **inner._cubes}, list(binding.zones),
                        oc["coverage_human"], oc["coverage_objects"], int(oc["tau_px"]),
                        frame_dir=(out / "frames") if save_frames else None)
    where = cfg["robot"]["where"]
    policy = MoveAt(where, probe_k, case["object"]) if probe_k is not None else \
        POLICIES[policy_name](where, int(cfg["policy"]["history_v0_m"]))
    history = PublicHistory(int(cfg["time"]["tick_household_min"]))
    objects = sorted(inner._cubes)
    placements = lambda: {o: binding.placement_of(o) for o in objects}  # noqa: E731
    ev_lite = EvaluatorLite(binding, behavior, emb)
    ev = EvaluatorE0(behavior, memory, placements, objects, case, awareness)
    moves, obs_log = [], []
    for t in range(T):
        ev.before_resident()
        rr = resident.step(t)
        pre = placements()
        oe = observer.observe(t, "obs")
        obs_log.append(oe)
        history.append_observation(oe)
        forced = t < int(case["intervention_start"])
        action = {"action": "WAIT"} if forced else policy.act(history)
        mrec = None
        if action["action"] == "MOVE":
            mrec, o2, info = move(env, observer.obs, info, mon, counter, action["target"], action["dest"], seed,
                                  gdr=bool(cfg["robot"]["gdr"]))
            mrec["tick"] = t
            moves.append(mrec)
            post = observer.observe(t, "post")
            obs_log.append(post)
            report = robot_side_report(mrec)
            history.attach_robot(action, report, post)
            aware.on_robot_move(t, report, emb.zone)
        else:
            history.attach_robot(action)
        ev_lite.record(t, rr, action, mrec, executor.holding)
        ev.record(t, rr, emb.zone, pre, action, forced, mrec, executor.holding)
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
