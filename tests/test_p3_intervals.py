"""W11 Phase III WP4: temporal-evidence contract (IntervalLedger v1), post-MOVE observation mode, horizon audit.
Hand-computable public-observation sequences fed through the real PublicHistory event derivation, in the live loop's
order (observation -> events -> ledger; robot MOVE events attached after the observation they follow). The reference
accumulator (HouseholdBelief) is exercised on the same sequences to document its frozen p2-v1 behaviour (L1-L4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

P2 = Path(__file__).resolve().parents[1] / "experiments" / "w11" / "p2"
sys.path.insert(0, str(P2))

from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.history import PublicHistory  # noqa: E402
from hh2.intervals import IntervalLedger, ledger_from_history  # noqa: E402
from hh2.meter import effort, horizon_in_progress  # noqa: E402
from hh2.resident import Action  # noqa: E402

B = SceneBinding.load()
W = "WORKTOP"


def O(t, desk, **objs):
    """Observation: resident at DESK detected / not_detected_covered; AWAY unobserved; objects as given."""
    return {"t": t, "tag": "obs", "tier": "test", "human": {"DESK": "detected" if desk else "not_detected_covered",
                                                             "SHELF_SIDE": "not_detected_covered", "AWAY": "unobserved"},
            "objects": objs}


def feed(steps, t_end=4800):
    """steps: list of (obs, move) where move = None or (obj, dest, completion, placed), executed AFTER the obs."""
    h = PublicHistory(B, "H_T", 0)
    led, ref = IntervalLedger("H_T"), HouseholdBelief("H_T")
    led.begin_episode(0)
    ref.begin_episode(0)
    n = 0
    for obs, move in steps:
        h.append_observation(obs)
        new = h.events[n:]
        n = len(h.events)
        led.ingest(new, obs)
        ref.ingest(new, obs)
        if move:
            o, dest, comp, placed = move
            h.attach_robot({"action": "MOVE", "target": o, "dest": dest},
                           {"target": o, "dest": dest, "source": obs["objects"].get(o), "completion": comp,
                            "placed": placed, "robot_time_s": 40.0})
        else:
            h.attach_robot({"action": "WAIT"})
    led.end_episode(t_end)
    ref.end_episode(t_end)
    return led, ref, h


def only(led, obj="spice"):
    r = [x for x in led.records() if x["obj"] == obj]
    return r


# 1 ordinary observed return
def test_observed_return():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(600, 1, spice=W), None),
                        (O(660, 1, spice="WITH_RESIDENT"), None)])
    (r,) = only(led)
    assert r["kind"] == "observed_return" and r["start_obs"] == 60 and r["t_resolved"] == 660
    assert r["elapsed_s"] == 600 and r["elapsed_lb_s"] == 540
    assert r["presence"] == [{"arrive": 600, "leave": None}]
    assert ref.when["spice"]["returns"] == [540.0]          # L4: reference gap ends at the resident's arrival


# 2 put-back
def test_put_back():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(300, 0, spice="L3"), None)])
    (r,) = only(led)
    assert r["kind"] == "observed_put_back" and r["elapsed_s"] == 240 and r["to"] == "L3"
    assert ref.when["spice"]["put_back"] == 1


# 3 resident arrival without object use does not restart the interval
def test_presence_without_use_keeps_start():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(300, 1, spice=W), None),
                        (O(360, 0, spice=W), None), (O(900, 1, spice=W), None),
                        (O(960, 1, spice="WITH_RESIDENT"), None)])
    (r,) = only(led)
    assert r["kind"] == "observed_return" and r["start_obs"] == 60 and r["elapsed_s"] == 900
    assert r["presence"] == [{"arrive": 300, "leave": 360}, {"arrive": 900, "leave": None}]
    assert ref.when["spice"]["returns"] == [540.0]          # L2: reference restarted at 360 (gap 900-360)


# 4 robot censor before any return (confirmed under declared coverage)
def test_robot_censor_before_return():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None),
                        (O(300, 0, spice=W), ("spice", "L4", "abstract_success", True)), (O(360, 0, spice="L4"), None)])
    (r,) = only(led)
    assert r["kind"] == "robot_censored" and r["t_resolved"] == 300 and r["elapsed_s"] == 240
    assert r["confirmed"] is True and r["resident_present"] is False and r["t_observed_away"] == 360
    assert ref.censored == [{"obj": "spice", "elapsed": 300.0}]   # reference: measured at the next observation


# 5 robot censor during the pending state keeps the original start (reference bug L1)
def test_robot_censor_during_pending():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(600, 1, spice=W), None),
                        (O(660, 1, spice=W), ("spice", "L4", "abstract_success", True)), (O(720, 1, spice="L4"), None)])
    (r,) = only(led)
    assert r["kind"] == "robot_censored" and r["elapsed_s"] == 600 and r["resident_present"] is True
    assert ref.censored == [{"obj": "spice", "elapsed": 120.0}]   # L1: relative to the resident's return (600)


# 6 unobserved interaction is NOT a no-return; 6b a later sighting elsewhere is a possible event
def test_unobserved_is_unresolved_not_negative():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(300, 0, spice=None), None)])
    (r,) = only(led)
    assert r["kind"] == "unresolved_unobserved" and r["last_seen_on_ws"] == 60
    assert ref.when["spice"]["no_return_by_end"] == 1         # L3: reference converts unobserved into a negative


def test_unobserved_then_seen_elsewhere_is_possible_event():
    led, _, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(300, 0, spice=None), None),
                      (O(600, 0, spice="L3"), None)])
    (r,) = only(led)
    assert r["kind"] == "possible_event" and r["t_resolved"] == 600 and r["at"] == "L3"


# 7 end-of-episode administrative censoring, measured to the last confirming observation
def test_admin_censor_at_end():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(4740, 0, spice=W), None)], t_end=4800)
    (r,) = only(led)
    assert r["kind"] == "admin_censored_T" and r["elapsed_s"] == 4680 and r["T"] == 4800 and r["confirmed"]


# 8 repeated absences -> distinct interval identities
def test_repeated_absences():
    led, _, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None), (O(300, 1, spice="WITH_RESIDENT"), None),
                      (O(400, 1, spice=W), None), (O(460, 0, spice=W), None), (O(1000, 0, spice="L3"), None)])
    r1, r2 = only(led)
    assert r1["kind"] == "observed_return" and r1["start_obs"] == 60 and r1["elapsed_s"] == 240
    assert r2["kind"] == "observed_put_back" and r2["start_obs"] == 460 and r2["elapsed_s"] == 540
    assert r1["id"] != r2["id"]


# 9 multiple simultaneous object intervals are independent
def test_multiple_objects():
    led, _, _ = feed([(O(0, 1, spice=W, bowl=W), None), (O(60, 0, spice=W, bowl=W), None),
                      (O(300, 0, spice=W, bowl="L2"), None), (O(600, 1, spice="WITH_RESIDENT", bowl="L2"), None)])
    (s,), (b,) = only(led, "spice"), only(led, "bowl")
    assert b["kind"] == "observed_put_back" and b["elapsed_s"] == 240
    assert s["kind"] == "observed_return" and s["elapsed_s"] == 540 and s["id"] != b["id"]


# 10 horizon-crossing action: elapsed part reported, eq. 1 unchanged (p2-v1 convention)
def test_horizon_crossing_action():
    class Res:
        pending = Action(prim="inspect", category="find", duration=10.0, formula="t_inspect", obj="spice",
                         t_start=4795.0, t_end=4805.0)
    done = [{"category": "find", "t_start": 100.0, "t_end": 104.0, "duration_s": 4.0, "distance_m": 0.0},
            {"category": "find", "t_start": 4795.0, "t_end": 4805.0, "duration_s": 10.0, "distance_m": 0.0}]
    assert effort(done, 4800)["C_H_s"] == 4.0               # p2-v1: incomplete action not charged
    h = horizon_in_progress(Res(), 4800)
    assert h["elapsed_effort_uncharged_s"] == 5.0 and h["in_progress"]["category"] == "find"
    Res.pending = Action(prim="wait", category="activity", duration=100.0, formula="x", t_start=4790.0, t_end=4890.0)
    assert horizon_in_progress(Res(), 4800)["elapsed_effort_uncharged_s"] == 0.0


# 11 failed MOVE that leaves the object on the workspace does not censor
def test_failed_move_does_not_censor():
    led, ref, _ = feed([(O(0, 1, spice=W), None), (O(60, 0, spice=W), None),
                        (O(300, 0, spice=W), ("spice", "L4", "plan_completed", False)), (O(360, 0, spice=W), None),
                        (O(600, 1, spice="WITH_RESIDENT"), None)])
    (r,) = only(led)
    assert r["kind"] == "observed_return" and r["elapsed_s"] == 540
    assert r["failed_move_attempts"] == [{"t": 300, "completion": "plan_completed"}]
    assert ref.when["spice"]["censored_robot"] == 1          # reference censors on the completion flag alone


def test_replay_matches_live():
    steps = [(O(0, 1, spice=W, bowl=W), None), (O(60, 0, spice=W, bowl=W), None),
             (O(300, 0, spice=W, bowl=W), ("spice", "L4", "abstract_success", True)),
             (O(360, 1, spice="L4", bowl=W), None), (O(420, 1, spice="L4", bowl="WITH_RESIDENT"), None)]
    led, _, h = feed(steps)
    rep = ledger_from_history(h, t_end=4800)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "id"} for r in rs]  # noqa: E731
    assert strip(rep.records()) == strip(led.records())


# ---------------------------------------------------------------- episode-loop modes (symbolic, fast)
from hh2.episode import run_episode  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

CFG = load_households()


def _run(policy="WaitK", **kw):
    p = HouseholdProfile.from_config(CFG, "H_AA")
    it = draw_intentions(p, rng_streams("H_AA", 101)["intentions"], program="cooking",
                         forced={"params": {"variant": "future_A"}})
    w = SymbolicWorld(B, list(p.reset))
    pol = POLICIES[policy](B.robot["destinations"], B.robot["default_where"], k=5)
    return run_episode(p, B, w, pol, HouseholdBelief("H_AA"), 101, intentions=it, **kw)


def _strip(d):
    return json.dumps({k: v for k, v in d.items() if k not in ("_objects", "wall_s")}, sort_keys=True, default=str)


def test_default_outputs_unchanged_by_ledger_and_audit():
    a = _run()
    b = _run(ledger=IntervalLedger("H_AA"), horizon_audit=True)
    extra = set(b) - set(a)
    assert extra == {"intervals", "horizon"}
    assert _strip(a) == _strip({k: v for k, v in b.items() if k not in extra})


def test_post_move_observation_is_versioned_mode():
    a = _run()
    b = _run(post_move_observation=True, ledger=IntervalLedger("H_AA"))
    assert a["protocol"] == "p2-v1" and b["protocol"] == "p2-v1+pmo"
    tags = [e["obs"]["tag"] for e in b["_objects"]["history"].entries]
    assert tags.count("post_move") == len(b["moves"]) and len(b["moves"]) >= 1
    assert not b["history_problems"]
    rc = [r for r in b["intervals"]["records"] if r["kind"] == "robot_censored"]
    assert rc and all(r["t_observed_away"] == r["t_resolved"] for r in rc)   # MOVE seen away at the MOVE time


# L5 (found by the G3_v2 replay): a pick-up observed in the SAME observation as the resident's arrival
def test_return_at_arrival_observation():
    led, ref, _ = feed([(O(0, 1, book=W), None), (O(60, 0, book=W), None), (O(600, 1, book="WITH_RESIDENT"), None)])
    (r,) = only(led, "book")
    assert r["kind"] == "observed_return" and r["elapsed_s"] == 540
    assert ref.when["book"]["returns"] == [] and ref.when["book"]["no_return_by_end"] == 1   # L5: return -> negative
