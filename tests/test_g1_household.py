"""W11 G1 household loop: unit / boundary / integration tests (spec 2026-12-01_spec_g1-vertical-slice)."""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
G1 = ROOT / "experiments" / "w11" / "g1"
sys.path.insert(0, str(G1))
import household  # noqa: E402,F401
from household.history import FORBIDDEN_TOKENS, PublicHistory  # noqa: E402
from household.observer import VALUES  # noqa: E402
from household.policy import POLICIES, HistoryV0, Immediate, Never, Policy  # noqa: E402
from household.resident import (Resident, ResidentBehavior, ResidentExecutor, ResidentMemory,  # noqa: E402
                                ResidentObservation)
from household.resident.behavior import SCENARIOS, rng_streams  # noqa: E402
from household.robot import classify_completion  # noqa: E402
from household.scene import capabilities, load_config  # noqa: E402

CFG = load_config()


# ------------------------------------------------------------------ fakes (no env): placements as a dict
class FakeBinding:
    def __init__(self, placements):
        self.pl = placements
        self.zone_placements = CFG["placements"]["zone_placements"]

    def placement_of(self, obj):
        return self.pl[obj]

    def resting_pose(self, p):
        return ("REST", p)


class FakeGuard:
    def __init__(self, b):
        self.b = b

    def set_cube_poses(self, caller, poses, tick=None):
        assert caller == "resident_executor"
        for o, pose in poses.items():
            self.b.pl[o] = pose[1] if pose[0] == "REST" else "OTHER"


class FakeEmb:
    zone = None

    def set_zone(self, z):
        self.zone = z
        return {"zone": z}

    def held_pose(self):
        return ("HELD",)


def make_resident(scenario, seed, placements):
    b = FakeBinding(placements)
    beh = ResidentBehavior(scenario, CFG["resident"], rng_streams(seed)["intentions"])
    obs = ResidentObservation(b)
    ex = ResidentExecutor(FakeGuard(b), b, obs, FakeEmb(), lambda: None)
    return Resident(beh, ResidentMemory(CFG["resident"]["theta"], dict(CFG["initial"])), obs, ex, ex.emb), b


def run_fake(scenario, seed, robot_move_at=None, label=None, T=16):
    """Robot 'MOVE' = the object is relocated DESK_FLOOR -> L4 between resident turns (physical effect only).
    `label` is a robot-correctness label held by the harness; the resident has no way to receive it."""
    res, b = make_resident(scenario, seed, {"cube0": "L3", "cube1": "L4"})
    moved = None
    for t in range(T):
        res.step(t)
        if robot_move_at is not None and moved is None and t >= robot_move_at and b.pl["cube1"] == "DESK_FLOOR":
            b.pl["cube1"], moved = "L4", t
    return res, moved


# ------------------------------------------------------------------ T1 binding / capabilities
def test_capabilities_snapshot():
    c = capabilities()
    assert c["destinations"]["L4"]["status"] == "primary"
    assert c["destinations"]["L3"]["status"] == "secondary_flagged"
    assert c["destinations"]["L1"]["status"] == "unsupported" and c["sources"]["floor"] == "supported"
    assert c["sources"]["shelf"].startswith("unsupported")


def test_binding_round_trip_in_env():
    import shelfplus as sp
    from household.guard import StateWriteGuard
    from household.scene import SceneBinding
    env = sp.make_env(2, allow_state_access=True)
    env.reset(seed=0)
    inner = sp.inner_env(env)
    g, b = StateWriteGuard(inner), SceneBinding(CFG, inner)
    for p in ("DESK_FLOOR", "L2", "L3", "L4"):
        g.set_cube_poses("scenario_setup", {"cube1": b.resting_pose(p)})
        assert b.placement_of("cube1") == p
    env.close()


# ------------------------------------------------------------------ B1 intentions / streams
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_intentions_deterministic_and_policy_independent(scenario):
    a = ResidentBehavior(scenario, CFG["resident"], rng_streams(3)["intentions"])
    b = ResidentBehavior(scenario, CFG["resident"], rng_streams(3)["intentions"])
    assert a.intention_sha() == b.intention_sha()
    d = a.intentions["durations"]
    assert 1 <= d["u1"] <= 3 and 2 <= d["p"] <= 4 and 1 <= d["u2"] <= 3 and 2 <= d["c"] <= 4
    # policy / observation streams are separate: drawing from them does not change intentions
    s = rng_streams(3)
    s["policy"].random(100)
    s["observations"].random(100)
    assert ResidentBehavior(scenario, CFG["resident"], s["intentions"]).intention_sha() == a.intention_sha()


# ------------------------------------------------------------------ C3 history / policy boundaries
def _obs_entry(t, desk="detected", floor="detected"):
    return {"tick": t, "tag": "obs", "mode": "visibility_filtered", "poses": [["S2", 6]],
            "human": {"DESK": desk, "SHELF_SIDE": "not_detected_covered", "AWAY": "unobserved"},
            "objects": {"cube1": {"detected": "DESK_FLOOR" if floor == "detected" else None,
                                  "placements": {"DESK_FLOOR": floor, "L2": "unobserved", "L3": "not_detected_covered",
                                                 "L4": "not_detected_covered"}}},
            "sensor_grounded": "not_implemented", "_diag": {"max_px": {"proxy": 1}, "body": 3}}


def test_history_token_and_schema():
    h = PublicHistory(15)
    h.append_observation(_obs_entry(0))
    h.attach_robot({"action": "MOVE", "target": "cube1", "dest": "L4"},
                   {"target": "cube1", "dest": "L4", "completion": "plan_completed", "plan_found": True}, _obs_entry(0))
    assert h.validate() == []
    assert "_diag" not in json.dumps(h.entries)
    h.entries[-1]["theta"] = "L4"
    assert h.validate()


def test_policy_reads_history_only():
    for P in (Policy, Never, Immediate, HistoryV0):
        assert list(inspect.signature(P.act).parameters) == ["self", "history"]
    src = inspect.getsource(sys.modules["household.policy"])
    for bad in ("resident", "evaluator", "truth", "theta", "shelfplus", "pybullet"):
        assert bad not in src.split('"""', 2)[-1], bad


def test_policy_decisions_on_synthetic_history():
    h = PublicHistory(15)
    h.append_observation(_obs_entry(0, desk="detected"))
    assert Never("L4").act(h)["action"] == "WAIT"
    assert Immediate("L4").act(h) == {"action": "MOVE", "target": "cube1", "dest": "L4"}
    assert HistoryV0("L4", 2).act(h)["action"] == "WAIT"
    h.append_observation(_obs_entry(1, desk="not_detected_covered"))
    assert HistoryV0("L4", 2).act(h)["action"] == "WAIT"      # DESK detected at t=0 (within last 2)
    h.append_observation(_obs_entry(2, desk="unobserved"))
    assert HistoryV0("L4", 2).act(h)["action"] == "MOVE"
    h.append_observation(_obs_entry(3, desk="unobserved", floor="not_detected_covered"))
    assert Immediate("L4").act(h)["action"] == "WAIT"
    assert set(POLICIES) == {"Never", "Immediate", "History-v0"}


# ------------------------------------------------------------------ B resident boundaries
def test_resident_import_graph():
    forbidden = {"policy", "observer", "history", "evaluator", "scheduler", "robot"}
    for f in (G1 / "household" / "resident").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            for n in names:
                assert not (set(n.replace(".", " ").split()) & forbidden), (f.name, n)


def test_resident_query_limited_to_current_zone():
    b = FakeBinding({"cube1": "L4"})
    o = ResidentObservation(b)
    assert o.inspect("SHELF_SIDE", "L4", "cube1") is True
    with pytest.raises(PermissionError):
        o.inspect("DESK", "L4", "cube1")
    with pytest.raises(PermissionError):
        o.inspect("AWAY", "DESK_FLOOR", "cube1")


def test_reactions_invariant_to_robot_labels():
    a, _ = run_fake("S-Pause-away", 0, robot_move_at=0, label="correct")
    b, _ = run_fake("S-Pause-away", 0, robot_move_at=0, label="incorrect")
    assert json.dumps(a.events, default=str) == json.dumps(b.events, default=str)
    assert "label" not in inspect.signature(Resident.step).parameters


def test_causal_mechanism_fake_world():
    """T0 sanity: same intentions; MOVE while parked -> access failure + search + retrieval; MOVE after release
    -> cleanup unneeded. WAIT -> neither."""
    purp = lambda r: [(e["intent"]["purpose"], bool(e["outcome"].get("took")), bool(e["outcome"].get("found_at_theta")))  # noqa: E731
                      for e in r.events]
    wait, _ = run_fake("S-Pause-away", 0)
    mv, tm = run_fake("S-Pause-away", 0, robot_move_at=0)
    assert ("access", True, False) in purp(wait) and ("access", False, False) not in purp(wait)
    assert ("access", False, False) in purp(mv) and ("retrieve", True, False) in purp(mv)
    fw, _ = run_fake("S-Finish", 0)
    fm, _ = run_fake("S-Finish", 0, robot_move_at=0)
    assert ("cleanup_put", False, False) in purp(fw)
    assert any(p == "cleanup_search" and f for p, _, f in purp(fm))


# ------------------------------------------------------------------ T2 completion semantics
def test_completion_semantics_synthetic():
    from kinder_bilevel_planning.agent import AgentFailure  # noqa: F401  (the exception the loop catches)
    base = {"plan_found": True, "plan_length": 300}
    assert classify_completion({**base, "loop_exit": "plan_exhausted: Ran out of planning steps, failure!",
                                "last_step": 350}, 50) == "plan_completed"
    assert classify_completion({**base, "loop_exit": "plan_exhausted: x", "last_step": 349}, 50) == "plan_exhausted_early"
    assert classify_completion({"plan_found": False, "outcome": "planning"}, 0) == "planning_failed"
    assert classify_completion({**base, "loop_exit": "truncated", "last_step": 10}, 0) == "truncated"
    assert classify_completion({**base, "loop_exit": "max_steps", "last_step": 500}, 0) == "step_budget"
    assert classify_completion({**base, "loop_exit": "gdr_released", "last_step": 200}, 0) == "gdr_released"


def test_completion_matches_real_agent_exhaustion():
    """The real BilevelPlanningAgent raises AgentFailure exactly when its plan list is empty."""
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    a = BilevelPlanningAgent.__new__(BilevelPlanningAgent)
    a._current_plan = [1, 2]
    assert a._get_action() == 1 and a._get_action() == 2
    with pytest.raises(AgentFailure, match="Ran out of planning steps"):
        a._get_action()


# ------------------------------------------------------------------ guard / observer values (env)
def test_state_write_guard_blocks_other_writers_and_env_step_is_clean():
    import numpy as np
    import shelfplus as sp
    from household.guard import StateWriteGuard, StateWriteViolation
    env = sp.make_env(2, allow_state_access=True)
    env.reset(seed=0)
    inner = sp.inner_env(env)
    g = StateWriteGuard(inner)
    with pytest.raises(StateWriteViolation):
        inner.set_state(inner._get_obs())
    with pytest.raises(StateWriteViolation):
        g.set_cube_poses("robot", {"cube1": [0, 0, 0.025, 0, 0, 0, 1]})
    for _ in range(5):
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    g.set_cube_poses("resident_executor", {"cube1": [-0.9, 0.6, 0.025, 0, 0, 0, 1]})
    s = g.summary()
    assert s["robot_side_writes"] == 0 and s["all_writes_robot_unchanged"] and s["all_writes_others_unchanged"]
    assert len(g.violations) == 2
    env.close()


def test_observer_never_emits_absent():
    assert "absent" not in VALUES
    src = (G1 / "household" / "observer.py").read_text()
    assert '"absent"' not in src and "'absent'" not in src


def test_persistence_after_termination():
    """Runs in a subprocess: the G0 P1 place patch is process-global and must not leak into other tests."""
    import subprocess
    code = ("import sys, json; sys.path.insert(0, %r); import persistence; "
            "print('@@JSON@@' + json.dumps(persistence.job({'seed': 0}), default=str))" % str(G1))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    r = json.loads(out.stdout.rsplit("@@JSON@@", 1)[1].strip())
    assert r["pass"] and r["terminated_seen_before_first_relocation"]
    assert r["state_writes"]["robot_side_writes"] == 0
