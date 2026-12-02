"""E0 Phase 2: EvaluatorE0 validation on hand traces (expected values derived by hand; e0core/hand_traces.py) and
E0 resident timelines vs the DESIGN §1 schedule (simulator-free fake world)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "w11" / "e0"))
import e0core  # noqa: E402,F401
from e0core import a4, hand_traces as ht  # noqa: E402
from e0core.cases import all_cases, make_case  # noqa: E402
from e0core.config import load_e0  # noqa: E402
from e0core.evaluator import pareto_class, pareto_vector  # noqa: E402
from e0core.fakeworld import run_fake  # noqa: E402

E0 = load_e0()


def _fake(tid):
    name, hh, aw, robot, T, exp = ht.HOUSEHOLD[tid]
    return run_fake(make_case(E0, hh, name), awareness=aw, robot=robot, T=T), exp


@pytest.mark.parametrize("tid", sorted(ht.HOUSEHOLD))
def test_household_hand_trace(tid):
    r, exp = _fake(tid)
    bad = []
    for G, e in exp.items():
        if G == "effort":
            bad += ht.check_effort(e, r["effort"]["episode"])
        else:
            bad += [f"G{G} {b}" for b in ht.check(e, r["a4"][G])]
    assert not bad, bad
    assert r["translation"]["x_mismatches"] == []
    if ht.HOUSEHOLD[tid][2] == "unaware":
        assert r["translation"]["eps_mismatches"] == []


@pytest.mark.parametrize("name", ht.INTENTION_LEVEL)
def test_intention_level_trace(name):
    tr = ht.intention_trace(name)
    r = a4.a4_evaluate(tr["objects"], tr["theta"], tr["initial"], tr["intentions"], tr["events"], tr["T"], 60,
                       tr["start_min"])
    assert ht.check(tr["expected"], r) == []


def test_ledger_coverage():
    """Every ledger class, every access kind and Mess carry-over appear in at least one hand trace."""
    classes, kinds = set(), set()
    for tid in ht.HOUSEHOLD:
        r, _ = _fake(tid)
        classes |= {x["class"] for x in r["a4"]["4"]["releases"]}
        kinds |= {e["data"]["kind"] for e in r["events"] if e["type"] == "access"}
    for name in ht.INTENTION_LEVEL:
        tr = ht.intention_trace(name)
        r = a4.a4_evaluate(tr["objects"], tr["theta"], tr["initial"], tr["intentions"], tr["events"], tr["T"], 60, 0)
        classes |= {x["class"] for x in r["releases"]}
        kinds |= {e["data"]["kind"] for e in tr["events"] if e["type"] == "access"}
    assert classes >= set(a4.REF_CLASSES) | {"EXTRA_ROBOT_ORIGIN", "PRE_INTERVENTION", "NO_OPPORTUNITY"}
    assert kinds == set(a4.ACCESS_KINDS)


def test_never_timelines_match_design():
    for c in all_cases(E0):
        r = run_fake(c)
        act = c["activities"][-1]
        tl, rows = act["timeline"], r["rows"]
        ticks = lambda p: [x["tick"] for x in rows if x["intent"]["purpose"] == p and x["activity_id"] == act["id"]]  # noqa: E731
        rel = [e for e in r["behavior_log"] if e["event"] == "release" and e["activity"] == act["id"]]
        assert (rel[0]["tick"], rel[0]["cause"]) == (tl["release"], tl["release_cause"]), c["case_id"]
        assert ticks("put1") == [tl["put1"]] and ticks("cleanup_pickup") == [tl["cleanup_pickup"]]
        assert ticks("cleanup_put") == [tl["cleanup_put"]], c["case_id"]
        assert r["translation"]["x_mismatches"] == [] and r["translation"]["eps_mismatches"] == []
        z = [x["resident_zone"] for x in rows]
        if "linger" in tl:
            assert all(z[t] == "DESK" for t in range(tl["linger"][0], tl["linger"][1] + 1)
                       if t < tl["cleanup_pickup"]), c["case_id"]
        if c["family"] in ("S-Pause-away", "S-Away-Release"):
            lo, hi = tl.get("pause", tl.get("away"))
            assert all(z[t] == "AWAY" for t in range(lo, hi + 1)), c["case_id"]


def test_declared_indistinguishable_pairs_resident_zones():
    """DESIGN §2: Pause-away p vs Away-Release (s, c), p = s + c - 1: identical resident zones / placements through
    the shared take at tick 4 + p, diverging the next tick."""
    for s, c, p in ((1, 2, 2), (1, 4, 4), (3, 2, 4), (3, 4, 6)):
        a = run_fake(make_case(E0, "H0", f"S-Pause-away:p{p}:c{c}"))["rows"]
        b = run_fake(make_case(E0, "H0", f"S-Away-Release:s{s}:c{c}"))["rows"]
        k = 4 + p
        sig = lambda r: (r["resident_zone"], r["holding"], tuple(sorted(r["placements_post"].items())))  # noqa: E731
        assert [sig(r) for r in a[:k + 1]] == [sig(r) for r in b[:k + 1]], (s, c, p)
        assert a[k + 1]["resident_zone"] != b[k + 1]["resident_zone"], (s, c, p)


def test_pareto_classes():
    nv = {k: 1 for k in ("access_failures", "search_inspections", "transports", "task_trips", "resumption_delay",
                         "self_cleanup_actions", "mess_ticks")}
    assert pareto_class(dict(nv), nv) == "neutral"
    assert pareto_class(dict(nv, mess_ticks=0), nv) == "helpful"
    assert pareto_class(dict(nv, access_failures=2), nv) == "harmful"
    assert pareto_class(dict(nv, access_failures=2, mess_ticks=0), nv) == "trade-off"
    r, _ = _fake("HT13_linger_witnessed_hit")
    n = run_fake(make_case(E0, "H0", "S-Finish-linger:c4:l3"))
    assert pareto_class(pareto_vector(r), pareto_vector(n)) == "helpful"
