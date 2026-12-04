"""W11 Phase IV: human-side mechanisms (WP3 search contexts + memory provenance, WP4 sparse feedback fb-v1, WP5
deployment dep-v1) and WP1 observation-schedule invariants. Symbolic tier (fast, deterministic); dev seeds only."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "w11" / "p2"))
sys.path.insert(0, str(ROOT / "experiments" / "w11" / "p4"))

from hh2 import feedback as fbmod  # noqa: E402
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.deployment import Deployment, day_seed  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.feedback import FeedbackEvidence, FeedbackModel  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.resident import Action, Resident, TimeModel  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

B = SceneBinding.load("prpl_kitchen_p4")
CFG = load_households("households_kitchen_p4")
SOURCES = {"own_action", "inspection", "inspection(absent)", "witnessed", "informed", "assumption(trust)"}


def prof(hid="K_AA"):
    return HouseholdProfile.from_config(CFG, hid)


def pol(name="Never", k=3, dest=None):
    return POLICIES[name](B.robot["destinations"], dest or B.robot["default_where"], k=k,
                          workspace=B.roles["workspace"], workspace_zone=B.roles["workspace_zone"])


def episode(hid="K_AA", seed=140, program="cooking", policy="Never", **kw):
    p = prof(hid)
    it = draw_intentions(p, rng_streams(hid, seed)["intentions"], program=program)
    w = SymbolicWorld(B, p.objects)
    return run_episode(p, B, w, kw.pop("policy_obj", None) or pol(policy, dest=kw.pop("dest", None)), None, seed=seed,
                       intentions=it, **kw)


# ------------------------------------------------------------------ WP3 search contexts
def test_memory_first_default_is_legacy():
    a = episode()
    b = episode(resident_kw={"search_model": "memory_first"})
    assert a["effort"] == b["effort"] and a["burden"] == b["burden"]
    ra, rb = a["_objects"]["resident"].records, b["_objects"]["resident"].records
    assert ra == rb and all("meta" not in r for r in ra)


def test_expected_order_by_context():
    p = prof("K_AA")                                          # theta(spice) = [SIDE_COUNTER]
    r = Resident(p, {"activities": []}, SymbolicWorld(B, p.objects), B, TimeModel(), search_model="context_v1",
                 memory={"spice": "COUNTER_RIGHT", "bowl": "SIDE_COUNTER", "mug": "SIDE_COUNTER", "tin": "DRAWER"})
    assert r.expected_order("spice", "START") == ["SIDE_COUNTER", "COUNTER_RIGHT"]
    assert r.expected_order("spice", "RESUME") == ["COUNTER_RIGHT", "SIDE_COUNTER"]
    r2 = Resident(p, {"activities": []}, SymbolicWorld(B, p.objects), B, TimeModel(), search_model="context_v1",
                  search_cfg={"recent_s": 600})
    r2._mem("spice", "COUNTER_RIGHT", "own_action")            # recent own memory -> remembered first even at START
    assert r2.expected_order("spice", "START")[0] == "COUNTER_RIGHT"


def test_fallback_independent_of_true_state_and_seeded():
    import numpy as np
    p = prof()
    w = SymbolicWorld(B, p.objects)
    w.setup({o: v for o, v in p.reset.items()})
    r = Resident(p, {"activities": []}, w, B, TimeModel(), search_model="context_v1")
    before = r.fallback_order(exclude=["SIDE_COUNTER"])
    w.setup({"spice": ("DRAWER", "a"), "bowl": ("COUNTER_LEFT", "park"), "mug": ("COUNTER_RIGHT", "a"),
             "tin": ("SIDE_COUNTER", "a")})
    assert r.fallback_order(exclude=["SIDE_COUNTER"]) == before and "SIDE_COUNTER" not in before
    orders = []
    for _ in range(2):
        rr = Resident(p, {"activities": []}, w, B, TimeModel(), search_model="context_v1",
                      search_cfg={"fallback": "random"}, search_rng=np.random.default_rng(5))
        orders.append(rr.fallback_order())
    assert orders[0] == orders[1] and sorted(orders[0]) == sorted(B.placements)


@pytest.mark.parametrize("model", ["memory_first", "context_v1"])
def test_access_chains_no_repeated_inspection(model):
    r = episode("K_BB", seed=141, program="cooking", policy="WaitK", dest="SIDE_COUNTER",
                resident_kw={"search_model": model, "trace_chains": True})
    res = r["_objects"]["resident"]
    assert res.chains, "chains traced"
    for c in res.chains:
        pls = [i["placement"] for i in c["inspections"]]
        assert len(pls) == len(set(pls)), c
        if c["outcome"] == "searched":
            assert c["expected_failed"] and c["found_at"] != c["expected"]


def test_memory_provenance_sources_and_unaware():
    r = episode("K_BB", seed=142, policy="WaitK", resident_kw={"search_model": "context_v1"})
    res = r["_objects"]["resident"]
    assert {m["source"] for m in res.mem_log} <= SOURCES
    assert not any(m["source"] in ("witnessed", "informed") for m in res.mem_log)   # default awareness unaware


def test_witness_rule_mid_walk():
    p = prof()
    rep = {"placed": True, "target": "spice", "source": "COUNTER_LEFT", "dest": "COUNTER_RIGHT"}
    out = {}
    for rule in ("colocated", "colocated_idle"):
        r = Resident(p, {"activities": []}, SymbolicWorld(B, p.objects), B, TimeModel(), awareness="witnessed",
                     witness_rule=rule)
        r.zone = "COUNTER_FRONT"
        r.pending = Action("navigate", "activity", 30.0, "x", zone_from="COUNTER_FRONT", zone_to="AWAY")
        r.on_robot_move(rep, 100.0)
        out[rule] = (r.memory["spice"], r.witness_log[-1])
    assert out["colocated"][0] == "COUNTER_RIGHT" and out["colocated"][1]["mid_walk"]
    assert out["colocated_idle"][0] != "COUNTER_RIGHT" and not out["colocated_idle"][1]["memory_updated"]


def test_tea_activity_extension_runs_and_resumes():
    r = episode("K_AA", seed=143, program="tea", resident_kw={"search_model": "context_v1", "trace_chains": True})
    res = r["_objects"]["resident"]
    assert list(r["completion"].values())[0]["status"] in ("completed", "abandoned")
    assert {c["ctx"] for c in res.chains} <= {"START", "RESUME"}
    if list(r["completion"].values())[0]["status"] == "completed":
        assert any(c["ctx"] == "RESUME" and c["obj"] == "mug" for c in res.chains)


# ------------------------------------------------------------------ WP4 feedback
def test_feedback_module_does_not_import_evaluator_or_robot_internals():
    src = inspect.getsource(fbmod)
    for bad in ("import meter", "from .meter", "from .policy", "from .belief", "OracleRelease", "evaluator_label"):
        assert bad not in src


def test_no_robot_no_feedback_about_robot():
    for hid in ("K_AA", "K_BB"):
        for s in (140, 141, 142):
            fb = FeedbackModel("occasional")
            r = episode(hid, seed=s, feedback=fb, resident_kw={"search_model": "memory_first"})
            assert r["moves"] == [] and fb.opportunities == [], (hid, s, fb.opportunities)


def _fb_run(mode, seed=144, hid="K_AA", awareness="unaware"):
    fb, ev = FeedbackModel(mode), FeedbackEvidence(hid)
    r = episode(hid, seed=seed, policy="Immediate", feedback=fb, fb_evidence=ev, awareness=awareness,
                resident_kw={"search_model": "context_v1"})
    return r, fb, ev


def test_feedback_sparsity_budget_delivery_and_history():
    for s in range(140, 150):
        r, fb, ev = _fb_run("budget1", seed=s)
        assert fb.n_sent <= 1
        hist = r["_objects"]["history"]
        assert hist.validate() == []
        fe = [e for e in hist.events if e["type"] == "resident_feedback"]
        assert len(fe) == len(fb.delivered) <= 1
        for e in fe:
            assert e["basis"] == "explicit" and e["source"] == "resident_initiated" and e["t"] >= e["t_said"]
            assert e["t"] - e["t_said"] < 60.0 + 1e-9                       # next robot epoch
        assert ev.summary()["n"] == len(fe)


def test_no_feedback_is_not_consent():
    for s in range(140, 146):
        r, fb, ev = _fb_run("none", seed=s)
        assert fb.n_sent == 0 and ev.records == [] and not ev.where_pos and not ev.thanks
        assert len(r["moves"]) >= 0


def test_feedback_reproducible():
    a = _fb_run("occasional", seed=147)[1].summary()
    b = _fb_run("occasional", seed=147)[1].summary()
    assert a == b


# ------------------------------------------------------------------ WP5 deployment
def _deploy(hid="K_BB", seed=160, policy="WaitK", obs_days=2, exe_days=2, **kw):
    p = prof(hid)
    w = SymbolicWorld(B, p.objects)
    d = Deployment(p, B, w, lambda: pol(policy, k=5), lambda: SymbolicObserver(B), observation_days=obs_days,
                   execution_days=exe_days, belief=HouseholdBelief(hid, B.roles["workspace"], B.roles["workspace_zone"]),
                   resident_kw={"search_model": "context_v1"}, **kw)
    return d.run(seed), d


def test_observation_phase_prohibits_moves_and_execution_allows():
    rows, _ = _deploy("K_BB", obs_days=3, exe_days=3)
    for r in rows:
        if r["phase"] == "observation":
            assert r["moves_attempted"] == 0
        assert r["history_problems"] == []
    assert sum(r["blocked_moves"] for r in rows if r["phase"] == "observation") > 0
    assert sum(r["moves_attempted"] for r in rows if r["phase"] == "execution") > 0


def test_world_and_memory_continuity_no_held_carry():
    rows, _ = _deploy("K_BB", obs_days=3, exe_days=3)
    for a, b in zip(rows, rows[1:]):
        assert b["arrangement_start"] == a["arrangement_end"]
        assert "HELD" not in a["arrangement_end"].values() and a["holding_at_end"] == []
    assert rows[0]["arrangement_start"] == {o: v[0] for o, v in prof("K_BB").reset.items()}


def test_robot_actions_change_later_sessions():
    never, _ = _deploy("K_AA", policy="Never", obs_days=1, exe_days=3)
    act, _ = _deploy("K_AA", policy="WaitK", obs_days=1, exe_days=3)
    assert [r["intentions_sha"] for r in never] == [r["intentions_sha"] for r in act]          # matched exogenous
    assert any(a["arrangement_end"] != n["arrangement_end"] or a["C_H_s"] != n["C_H_s"]
               for a, n in zip(act[1:], never[1:]))


def test_household_isolation():
    a1, _ = _deploy("K_AA", obs_days=1, exe_days=2)
    _deploy("K_BB", obs_days=1, exe_days=2)
    a2, _ = _deploy("K_AA", obs_days=1, exe_days=2)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "episode"} for r in rows]  # noqa: E731
    assert strip(a1) == strip(a2)


def test_day_seed_avoids_reserved_partition():
    assert all(not (1000 <= day_seed(s, d) < 1100) for s in range(100, 200) for d in range(30))


# ------------------------------------------------------------------ WP1 observation schedule invariants
def test_obs_schedule_timestamps_and_o2_trigger_public_only():
    import obs_configs as oc
    from obs_study import schedule
    caps = schedule(oc.CONFIGS["O1"], 300.0, "P_left")
    by = {}
    for c in caps:
        by.setdefault(c["epoch"], []).append(c["t"])
    for ts in by.values():
        assert len(ts) == 2 and ts[1] > ts[0]                        # views of one routine are NOT simultaneous
    sig = inspect.signature(oc.o2_trigger)
    assert list(sig.parameters) == ["obs", "last_known", "age_s", "stale_s", "workspace_zone"]
    obs = {"human": {"COUNTER_FRONT": "not_detected_covered"}, "object_state": {"spice": "detected"}}
    assert oc.o2_trigger(obs, {"spice": "COUNTER_LEFT"}, {"spice": 0.0}, 300.0, "COUNTER_FRONT") is None
    obs2 = {"human": {"COUNTER_FRONT": "detected"}, "object_state": {"spice": "unobserved"}}
    assert oc.o2_trigger(obs2, {"spice": "COUNTER_LEFT"}, {"spice": 30.0}, 300.0, "COUNTER_FRONT") == ("spice", "COUNTER_LEFT")
    assert math.isclose(oc.travel_cost("P_back", "P_back")["t_s"], 0.0)


def test_timed_tracker_continuity_bookkeeping():
    from hh2.perception_core import TimedTracker
    tt = TimedTracker({"spice": [0.16, 1.6, 0.85]}, cont_s=90.0)
    seen = []

    def fake_step(views, bgs, gap=False):
        tt.tr.t += 1
        cont = [k for k, v in tt.tr.tracks.items() if v["last_seen"] == tt.tr.t - 1]
        seen.append(cont)
        return []
    tt.step = fake_step
    tt.step_at([], {}, 60.0)          # within 90 s of the S0 seed -> continuous
    tt.step_at([], {}, 200.0)         # last positive at t=0 -> 200 s > 90 s -> not continuous
    assert seen[0] == ["spice"] and seen[1] == []
    # N1 regression: a track seen at the PREVIOUS tick but > cont_s ago must not be continuous
    tt2 = TimedTracker({"spice": [0.16, 1.6, 0.85]}, cont_s=90.0)
    seen2 = []

    def fake2(views, bgs, gap=False):
        tt2.tr.t += 1
        seen2.append([k for k, v in tt2.tr.tracks.items() if v["last_seen"] == tt2.tr.t - 1])
        for v in tt2.tr.tracks.values():
            v["last_seen"] = tt2.tr.t                                          # seen at this tick
        return [{"label": "spice", "how": "position", "xyz": [0.16, 1.6, 0.85], "_dets": []}]
    tt2.step = fake2
    tt2.step_at([], {}, 10.0)
    tt2.step_at([], {}, 400.0)        # previous tick was 390 s ago
    assert seen2 == [["spice"], []]


def test_continuity_v2_consistency_relabel_and_ambiguity():
    import numpy as np
    from hh2.perception_core import TimedTracker
    A, Bp = [0.16, 1.6, 0.85], [0.55, 1.6, 0.85]
    orange, blue = np.array([0.6, 0.3, 0.1]), np.array([0.15, 0.3, 0.55])
    tt = TimedTracker({"spice": A, "bowl": Bp}, version="v2")
    tt.tr.tracks["spice"]["app"], tt.tr.tracks["bowl"]["app"] = orange.copy(), blue.copy()
    snap = {k: {kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in v.items()} for k, v in tt.tr.tracks.items()}
    # the BOWL (blue) was put into the spice's slot between captures; A4 matched it to the spice by position
    out = [{"label": "spice", "how": "position", "xyz": A, "_dets": [{"app": blue, "n_px": 100}]}]
    res = tt._consistency(out, snap)
    assert res[0]["label"] == "bowl" and res[0]["how"] == "appearance"
    # lookalikes: an appearance match while another unaccounted lookalike track exists -> ambiguous
    tt2 = TimedTracker({"spice": A, "bowl": Bp}, version="v2")
    tt2.tr.tracks["spice"]["app"], tt2.tr.tracks["bowl"]["app"] = orange.copy(), orange.copy()
    snap2 = {k: {kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in v.items()} for k, v in tt2.tr.tracks.items()}
    out2 = [{"label": "bowl", "how": "appearance", "xyz": [0.41, 1.6, 0.85], "_dets": [{"app": orange, "n_px": 100}]}]
    res2 = tt2._consistency(out2, snap2)
    assert res2[0]["how"] == "ambiguous" and set(res2[0]["label"].split("|")) == {"spice", "bowl"}
