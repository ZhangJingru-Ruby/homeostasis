"""W11 Phase II (hh2, protocol p2-v1) engine + meter tests. Symbolic world only (no simulator); fast."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import pytest

P2 = Path(__file__).resolve().parents[1] / "experiments" / "w11" / "p2"
sys.path.insert(0, str(P2))

from hh2 import check_seed  # noqa: E402
from hh2.belief import BeliefStore, HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding, footprint, rect_overlap  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.meter import BurdenRecorder, burden, effort, paired  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.series import run_series  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

B = SceneBinding.load()
CFG = load_households()


def prof(h="H_AA"):
    return HouseholdProfile.from_config(CFG, h)


def pol(name, **kw):
    return POLICIES[name](B.robot["destinations"], B.robot["default_where"], k=5, **kw)


def run(h, prog, variant, policy="Never", seed=100, **kw):
    p = prof(h)
    it = draw_intentions(p, rng_streams(h, seed)["intentions"], program=prog, forced={"params": {"variant": variant}})
    return run_episode(p, B, SymbolicWorld(B, p.objects), pol(policy), HouseholdBelief(h), seed=seed, intentions=it,
                       **kw)


# ------------------------------------------------------------------ G4.4 hand-computable meter cases
class FakeW:
    objects = ["a", "b", "c", "d"]


class FakeP:
    def acceptable(self, o, pl, ctx):
        return pl in ({"WORKTOP", "L4"} if (o == "a" and ctx == "reading") else {"L4"})


def recorder(snaps):
    r = BurdenRecorder(FakeP(), FakeW(), None)
    r.snaps = snaps
    return r


def S(t, pl, g, ctx="default"):
    return {"t": t, "pl": pl, "g": g, "ctx": ctx}


ALL4 = dict(a="L4", b="L4", c="L4", d="L4")
G1 = dict(a=1, b=1, c=1, d=1)


def test_burden_hand_single_object_normalised():
    # object a released and off-theta for 1200 s of T = 4800 with |O| = 4 -> M = 1200 / 4800 / 4 = 0.0625
    r = recorder([S(0, ALL4, G1), S(1000, {**ALL4, "a": "WORKTOP"}, G1), S(2200, ALL4, G1)])
    b = burden(r, 4800)
    assert b["M_h"] == pytest.approx(0.0625)
    assert b["off_theta_released_s"]["a"] == pytest.approx(1200)


def test_burden_held_or_needed_object_not_charged():
    r = recorder([S(0, {**ALL4, "a": "WORKTOP"}, {**G1, "a": 0}), S(4800, ALL4, G1)])
    assert burden(r, 4800)["M_h"] == 0.0


def test_burden_multiple_acceptable_and_context():
    # a on WORKTOP is acceptable in context reading (set {WORKTOP, L4}), not in default
    r = recorder([S(0, {**ALL4, "a": "WORKTOP"}, G1, "reading"), S(2400, {**ALL4, "a": "WORKTOP"}, G1, "default")])
    assert burden(r, 4800)["integral_D_s"] == pytest.approx(2400 * 0.25)


def test_burden_multi_object_and_bounds():
    r = recorder([S(0, dict(a="X", b="X", c="X", d="X"), G1)])
    assert burden(r, 100)["M_h"] == pytest.approx(1.0)
    r = recorder([S(0, dict(a="X", b="X", c="L4", d="L4"), G1)])
    assert burden(r, 100)["M_h"] == pytest.approx(0.5)


def test_effort_sum_no_double_count_and_overlap_detection():
    recs = [{"category": "find", "t_start": 0, "t_end": 10, "duration_s": 10, "distance_m": 4},
            {"category": "retrieve", "t_start": 10, "t_end": 16, "duration_s": 6, "distance_m": 0},
            {"category": "tidy", "t_start": 16, "t_end": 20, "duration_s": 4, "distance_m": 0},
            {"category": "activity", "t_start": 20, "t_end": 600, "duration_s": 580, "distance_m": 0}]
    e = effort(recs)
    assert e["C_H_s"] == 16 and e["overlap_s"] == 0 and e["tidy_s_not_in_eq1"] == 4
    bad = recs + [{"category": "clear", "t_start": 15, "t_end": 18, "duration_s": 3, "distance_m": 0}]
    assert effort(bad)["overlap_s"] > 0


def test_distance_duration_arithmetic():
    pts = [(-1.3, 0.9), (-0.4, 1.6), (1.6, 1.9), (2.75, 2.3)]
    d = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    assert B.route_length("DESK", "SHELF_SIDE") == pytest.approx(d)
    r = run("H_AA", "cooking", "future_A")
    nav = [x for x in r["_objects"]["resident"].records if x["prim"] == "navigate"
           and {x["zone_from"], x["zone_to"]} == {"DESK", "SHELF_SIDE"}]
    assert nav and all(x["duration_s"] == pytest.approx(round(d / 1.0, 3), abs=1e-3) for x in nav)


# ------------------------------------------------------------------ G2 engine semantics
def test_never_completes_both_programs_zero_effort_when_undisturbed():
    for prog, var in (("reading", "pause_resume"), ("reading", "mug"), ("reading", "finish"), ("cooking", "future_A")):
        r = run("H_AA", prog, var)
        assert list(r["completion"].values())[0]["status"] == "completed", (prog, var)
        assert r["effort"]["C_H_s"] == 0.0, (prog, var, r["effort"])


def test_clear_region_requirement_gates_progress_by_footprint():
    spice_prep = footprint(B.slot_xy("WORKTOP", "prep"), B.half)
    assert rect_overlap(spice_prep, B.clear_regions["PREP"]["rect"]) > 0
    for s in ("park", "side"):
        assert rect_overlap(footprint(B.slot_xy("WORKTOP", s), B.half), B.clear_regions["PREP"]["rect"]) == 0
    r = run("H_AA", "cooking", "future_B")            # Never: the parked spice obstructs PREP -> manual clearing
    assert r["effort"]["by_category_s"].get("clear", 0) > 0
    clears = [x for x in r["_objects"]["resident"].records if x["category"] == "clear"]
    assert {x["obj"] for x in clears if x["obj"]} == {"spice"}


def test_world_difference_changes_reaction_object_specific_attribution():
    never = run("H_AA", "cooking", "future_A")
    imm = run("H_AA", "cooking", "future_A", policy="Immediate")
    assert never["effort"]["C_H_s"] == 0 and imm["effort"]["C_H_s"] > 0
    moved = {m["target"] for m in imm["moves"] if m["placed"]}
    searched = {x["obj"] for x in imm["_objects"]["resident"].records if x["category"] in ("find", "retrieve")}
    assert searched and searched <= moved | {None}
    # commitment of the spice is untouched by a robot move of the bowl
    log = imm["_objects"]["resident"].commit_log
    assert all(c["obj"] in ("spice", "bowl") for c in log)


def test_helpful_harmful_mixed_cases_exist():
    b_never = run("H_AA", "cooking", "future_B")
    b_or = run("H_AA", "cooking", "future_B", policy="OracleRelease")
    a_never = run("H_AA", "cooking", "future_A")
    a_imm = run("H_AA", "cooking", "future_A", policy="Immediate")
    assert paired(a_never, a_imm)["dE_H_s"] < 0                       # harmful: premature MOVE adds search
    pb = paired(b_never, b_or)
    assert pb["dM_h"] > 0                                             # burden reduced (mixed or helpful)


def test_abandon_logged():
    r = run("H_BA", "reading", "pause_abandon")
    st = list(r["completion"].values())[0]
    assert st["status"] == "abandoned"


def test_paired_requires_matching():
    a = run("H_AA", "cooking", "future_A")
    b = run("H_AA", "cooking", "future_B")
    with pytest.raises(AssertionError):
        paired(a, b)


# ------------------------------------------------------------------ information boundary
def test_public_history_has_no_private_tokens():
    for h, prog, var, p in (("H_AB", "reading", "mug", "Immediate"), ("H_BB", "cooking", "future_B", "WaitK")):
        r = run(h, prog, var, policy=p)
        assert r["history_problems"] == []


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
    return out


def test_robot_side_modules_do_not_import_private_modules():
    for m in ("policy.py", "belief.py", "history.py"):
        imps = _imports(P2 / "hh2" / m)
        assert not any(x.endswith(("profile", "resident", "activity", "meter", "world")) for x in imps), (m, imps)
    for m in ("resident.py", "activity.py"):
        imps = _imports(P2 / "hh2" / m)
        assert not any(x.endswith(("policy", "belief", "history", "meter")) for x in imps), (m, imps)


def test_belief_reads_only_public_events():
    r = run("H_AB", "reading", "pause_resume", policy="WaitK")
    blob = json.dumps(r["_objects"]["history"].events)
    for tok in ("theta", "intention", "commit", "variant", "category"):
        assert tok not in blob


# ------------------------------------------------------------------ G3 series, isolation, reproducibility, seeds
def test_series_memory_persists_and_households_are_isolated():
    seeds = [100, 101, 102]
    st = BeliefStore()
    mk = lambda: pol("BeliefRef")  # noqa: E731
    wf = lambda p: (lambda: SymbolicWorld(B, p.objects))  # noqa: E731
    pa, pb = prof("H_AA"), prof("H_BB")
    run_series(pa, B, wf(pa), mk, st, seeds)
    rb_after = run_series(pb, B, wf(pb), mk, st, seeds)
    st2 = BeliefStore()
    rb_alone = run_series(pb, B, wf(pb), mk, st2, seeds)
    strip = lambda rows: [(r["effort"], r["burden"], [m["dest"] for m in r["moves"]]) for r in rows]  # noqa: E731
    assert strip(rb_after) == strip(rb_alone)
    assert st.get("H_AA").episodes_seen == [0, 1, 2] and st.get("H_BB").episodes_seen == [0, 1, 2]
    assert st.get("H_AA") is not st.get("H_BB")


def test_reproducible():
    a = run("H_AB", "reading", "mug", policy="WaitK")
    b = run("H_AB", "reading", "mug", policy="WaitK")
    for k in ("effort", "burden", "completion", "intentions_sha"):
        assert a[k] == b[k]


def test_reserved_seeds_refused():
    with pytest.raises(ValueError):
        check_seed(1000)
    with pytest.raises(ValueError):
        run("H_AA", "cooking", "future_A", seed=1050)


def test_households_share_public_initial_state():
    obs0 = []
    for h in ("H_AA", "H_AB", "H_BA", "H_BB"):
        r = run(h, "cooking", "future_A", policy="Never")
        obs0.append(r["_objects"]["history"].entries[0]["obs"]["objects"])
    assert all(o == obs0[0] for o in obs0)


# ------------------------------------------------------------------ reference accumulator (synthetic public events)
def _obs(t, desk, objs):
    return {"t": t, "human": {"DESK": "detected" if desk else "not_detected_covered", "SHELF_SIDE": "not_detected_covered",
                              "AWAY": "unobserved"}, "objects": objs}


def test_when_accumulator_return_putback_censored():
    b = HouseholdBelief("H_X")
    b.begin_episode(0)
    b.ingest([], _obs(0, True, {"book": "WORKTOP"}))
    b.ingest([], _obs(60, False, {"book": "WORKTOP"}))          # resident leaves: interval opens at 60
    b.ingest([], _obs(360, True, {"book": "WORKTOP"}))         # back after 300 s: pending
    b.ingest([{"type": "held_inferred", "obj": "book"}], _obs(420, True, {"book": "WITH_RESIDENT"}))
    assert b.when["book"]["returns"] == [300.0]
    b.ingest([], _obs(480, False, {"book": "WORKTOP"}))         # opens again
    b.ingest([{"type": "relocated", "obj": "book", "from": "WORKTOP", "to": "L3", "actor": "not_robot"}],
             _obs(900, False, {"book": "L3"}))
    assert b.when["book"]["put_back"] == 1 and b.where["book"]["L3"] == 1
    b.ingest([], _obs(960, False, {"mug": "WORKTOP"}))
    b.ingest([{"type": "robot_move", "obj": "mug", "completion": "abstract_success"}], _obs(1020, False, {"mug": "L4"}))
    assert b.when["mug"]["censored_robot"] == 1
    p, n = b.p_return(None, 100.0)
    assert n == 2 and p == pytest.approx(0.5)
    p, n = b.p_return(None, 400.0)
    assert p == 0.0


def test_robot_move_never_counts_as_where_evidence():
    b = HouseholdBelief("H_X")
    b.begin_episode(0)
    b.ingest([], _obs(0, False, {"spice": "WORKTOP"}))
    b.ingest([{"type": "relocated", "obj": "spice", "from": "WORKTOP", "to": "L4", "actor": "robot_self"}],
             _obs(60, False, {"spice": "L4"}))
    assert sum(b.where["spice"].values()) == 0


def test_binding_roles_default_and_prpl():
    assert B.roles["workspace"] == "WORKTOP" and B.roles["workspace_zone"] == "DESK"
    bp = SceneBinding.load("prpl_lab3d_p2")
    assert bp.roles["workspace"] == "STAGING" and set(bp.robot["destinations"]) == {"COUNTER_LEFT", "COUNTER_RIGHT"}
    pp = HouseholdProfile.from_config(load_households("households_prpl_p2"), "H_AB")
    it = draw_intentions(pp, rng_streams("H_AB", 100)["intentions"], program="cooking",
                         forced={"params": {"variant": "future_B"}})
    r = run_episode(pp, bp, SymbolicWorld(bp, pp.objects),
                    POLICIES["Never"](bp.robot["destinations"], bp.robot["default_where"], workspace="STAGING",
                                      workspace_zone="STAGING_SIDE"),
                    HouseholdBelief("H_AB", "STAGING", "STAGING_SIDE"), seed=100, intentions=it)
    assert list(r["completion"].values())[0]["status"] == "completed" and r["effort"]["by_category_s"].get("clear", 0) > 0


# ------------------------------------------------------------------ Ruby 2026-12-03: §6b coverage default, reaction variant
def test_default_t1_coverage_is_binding_calibration():
    from hh2.history import SymbolicObserver
    o = SymbolicObserver(B)
    assert "calibrated" in o.tier and {"L3:a", "L4:a"}.isdisjoint(o.slot_cov) and "L2:a" in o.slot_cov
    assert SymbolicObserver(B, "declared").slot_cov is None
    assert run("H_AA", "cooking", "future_A")["observer_tier"] == o.tier          # episode default = binding default
    assert SymbolicObserver(SceneBinding.load("prpl_lab3d_p2")).slot_cov is None  # PrplLab3D: explicit declared


def test_coverage_must_be_stated_and_match_binding():
    import tomllib
    from hh2.binding import CONFIG_DIR
    from hh2.history import SymbolicObserver
    cfg = tomllib.loads((CONFIG_DIR / "shelf3d_plus_p2.toml").read_text())
    del cfg["observation"]["slot_coverage"]
    with pytest.raises(ValueError):
        SymbolicObserver(SceneBinding(cfg))                                        # no silent default
    cal = json.loads((CONFIG_DIR / "shelf3d_plus_p2_coverage.json").read_text())
    cal["slots"].pop("L2:a")
    with pytest.raises(ValueError):
        SymbolicObserver(B, cal)                                                   # calibration must cover all slots
    with pytest.raises(ValueError):
        SymbolicObserver(SceneBinding.load("prpl_lab3d_p2"), "shelf3d_plus_p2_coverage.json")  # wrong binding


EQ1 = ("find", "retrieve", "clear", "recover")


def test_cleanup_reaction_trust_removes_only_the_cleanup_search():
    s = run("H_AA", "cooking", "future_B", policy="OracleRelease")
    t = run("H_AA", "cooking", "future_B", policy="OracleRelease", cleanup_reaction="trust")
    cl = [x for x in s["_objects"]["resident"].records if (x["activity"] or "").endswith(":cleanup") and x["category"] in EQ1]
    assert cl                                                                      # search: missing -> find (+ recover)
    assert not [x for x in t["_objects"]["resident"].records
                if (x["activity"] or "").endswith(":cleanup") and x["category"] in EQ1]
    # hand identity: the only eq.-1 difference is the cleanup search/recovery of the search resident
    assert math.isclose(s["effort"]["C_H_s"] - t["effort"]["C_H_s"], sum(x["duration_s"] for x in cl), abs_tol=1e-3)
    res = t["_objects"]["resident"]
    moved = {m["target"] for m in t["moves"] if m["placed"]}
    assert all(res.memory[o] == prof().theta(o, "default")[0] for o in moved)    # believes it was put away
    assert t["burden"]["M_h"] >= s["burden"]["M_h"]                               # unrecovered misplacement stays


def test_cleanup_reaction_irrelevant_without_robot_and_paired_refuses_mixed_models():
    for prog, var in (("cooking", "future_A"), ("cooking", "future_B"), ("reading", "pause_resume")):
        s, t = run("H_AB", prog, var), run("H_AB", prog, var, cleanup_reaction="trust")
        assert s["effort"] == t["effort"] and s["burden"] == t["burden"]           # Never: nothing goes missing
    with pytest.raises(AssertionError):
        paired(run("H_AA", "cooking", "future_B"),
               run("H_AA", "cooking", "future_B", policy="OracleRelease", cleanup_reaction="trust"))


def test_capable_oracle_moves_only_to_acceptable_destinations():
    for h in ("H_AA", "H_AB", "H_BB"):
        for var in ("future_A", "future_B"):
            r = run(h, "cooking", var, policy="OracleRelease-capable")
            p = prof(h)
            assert all(p.acceptable(m["target"], m["dest"]) for m in r["moves"] if m["placed"])
            assert "bowl" not in {m["target"] for m in r["moves"]}            # bowl: no acceptable robot destination
    assert "bowl" in {m["target"] for m in run("H_AA", "cooking", "future_B", policy="OracleRelease")["moves"]}
