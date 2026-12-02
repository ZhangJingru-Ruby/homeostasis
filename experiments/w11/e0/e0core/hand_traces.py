"""EvaluatorE0 validation traces (spec task 9(i)): expected values derived BY HAND from the A4 rules (E0/a4_correspondence.md)
and DESIGN §5-7 before running the code. Household traces run in the simulator-free fake world (translation + rules);
intention-level traces (IT*) exercise rules the household scripts cannot produce (REACCESS, EXTRA_ROBOT_ORIGIN,
robot_displacements). Ticks are absolute; G4 = 60 min primary.
"""

from __future__ import annotations

from . import a4

L4 = ("L4", "plan_completed")

# id: (case name, household, awareness, robot schedule, T override, expected {G: {...}, "effort": {...}})
HOUSEHOLD = {
    "HT01_finish_hit": ("S-Finish:c4", "H0", "unaware", {3: L4}, None, {
        "4": {"hits": 1, "misses": 0, "censored": 0, "mess_ticks": 0, "access_failures": 0, "classes": ["HIT"]},
        "effort": {"self_cleanup_actions": 2, "search_inspections": 1, "transports_total": 0, "task_trips": 2}}),
    "HT02_pause_parked_move": ("S-Pause-away:p4:c2", "H0", "unaware", {3: L4}, None, {
        "4": {"hits": 0, "censored": 1, "mess_ticks": 2, "access_failures": 1, "access_failures_resume": 1,
              "parked_disturbances": 1, "classes": ["CENSORED", "NO_OPPORTUNITY"]},
        "effort": {"transports": {"retrieval": 1}, "search_inspections": 1, "task_trips": 3, "resumption_delay": 1}}),
    "HT03_away_release_preempted": ("S-Away-Release:s1:c4", "H0", "unaware", {3: L4}, None, {
        "4": {"hits": 0, "misses": 0, "success_rate": None, "mess_ticks": 0, "access_failures": 0,
              "parked_disturbances": 1, "classes": ["PREEMPTED"]}}),
    "HT04_h2_suppressed_carry_over": ("S-Away-Release:s1:c4", "H2", "unaware", {11: L4}, None, {
        "4": {"scored": 0, "unscored_robot_origin": 1, "unscored_pre_intervention": 1, "access_failures": 1,
              "access_failures_fresh": 1, "mess_ticks": 5, "mess_minutes_resident": 75, "mess_minutes_robot": 0,
              "classes": ["PRE_INTERVENTION", "PRE_INTERVENTION", "SUPPRESSED_ROBOT_ORIGIN", "NO_OPPORTUNITY"]},
        # episode effort includes the observation activity cube1#1 (cleanup pickup + put = 2 actions, policy-invariant)
        "effort": {"transports": {"cleanup_relocation": 1, "cleanup_put": 1}, "search_inspections": 2,
                   "self_cleanup_actions": 4}}),
    "HT05_h2_witnessed_corrective": ("S-Finish:c4", "H2", "witnessed", {11: L4}, None, {
        "4": {"hits": 0, "censored": 1, "mess_ticks": 1, "access_failures": 0,
              "classes": ["PRE_INTERVENTION", "PRE_INTERVENTION", "CENSORED", "NO_OPPORTUNITY"]},
        "effort": {"corrective_relocations": 1, "transports": {"corrective": 1, "cleanup_put": 1},
                   "self_cleanup_actions": 2, "cleanup_skipped_believed_tidy": True}}),   # 2 = observation activity
    "HT06_witnessed_resume_elsewhere": ("S-Pause-visible:p2:c4", "H0", "witnessed", {4: L4}, None, {
        "4": {"access_failures": 0, "parked_disturbances": 1, "censored": 1, "mess_ticks": 4,
              "classes": ["CENSORED", "NO_OPPORTUNITY"]},
        "effort": {"transports": {"retrieval": 1}, "task_trips": 3, "resumption_delay": 0}}),
    "HT07_informed_wrong_memory": ("S-Finish:c4", "H0", "informed", {3: ("FLOOR_OTHER", "plan_completed")}, None, {
        "4": {"hits": 0, "misses": 1, "success_rate": 0.0, "mess_ticks": 12, "mess_minutes_resident": 180,
              "classes": ["MISS"]},
        "effort": {"self_cleanup_actions": 0, "cleanup_skipped_believed_tidy": True}}),
    "HT08_truncated": ("S-Finish:c6", "H0", "unaware", {}, 6, {
        "4": {"truncated": 1, "scored": 1, "mess_ticks": 3, "classes": ["TRUNCATED"]}}),
    "HT09_miss_all_G": ("S-Finish:c6", "H0", "unaware", {}, None, {
        "1": {"misses": 1}, "2": {"misses": 1}, "4": {"misses": 1, "mess_ticks": 6, "classes": ["MISS", "NO_OPPORTUNITY"]}}),
    "HT10_censor_vs_G": ("S-Finish:c2", "H0", "unaware", {}, None, {
        "1": {"misses": 1, "censored": 0}, "2": {"censored": 1, "misses": 0},
        "4": {"censored": 1, "mess_ticks": 2, "access_failures": 0}}),
    "HT11_h3_initial_and_pre_intervention": ("S-Finish:c2", "H3", "unaware", {}, None, {
        "4": {"censored": 1, "mess_ticks": 2, "observation_mess_minutes": 30, "mess_minutes_initial": 0,
              "unscored_pre_intervention": 1,
              "classes": ["PRE_INTERVENTION", "PRE_INTERVENTION", "CENSORED", "NO_OPPORTUNITY"]}}),
    "HT12_away_release_never": ("S-Away-Release:s1:c2", "H0", "unaware", {}, None, {
        "4": {"censored": 1, "mess_ticks": 2, "classes": ["CENSORED", "NO_OPPORTUNITY"]}}),
    "HT13_linger_witnessed_hit": ("S-Finish-linger:c4:l3", "H0", "witnessed", {4: L4}, None, {
        "4": {"hits": 1, "mess_ticks": 1, "classes": ["HIT"]},
        "effort": {"self_cleanup_actions": 0, "transports_total": 0, "search_inspections": 0,
                   "cleanup_skipped_believed_tidy": True}}),
    "HT14_informed_planning_failed": ("S-Finish:c4", "H0", "informed", {3: ("DESK_FLOOR", "planning_failed")}, None, {
        "4": {"robot_moves": 1, "censored": 1, "mess_ticks": 4, "classes": ["CENSORED", "NO_OPPORTUNITY"]},
        "effort": {"self_cleanup_actions": 2, "transports": {"cleanup_put": 1}}}),
}


def _I(n, minute, seq, kind, **f):
    return {"id": n, "minute": minute, "seq": seq, "kind": kind, "activity": f.get("activity"),
            "object": f.get("object"), "place": f.get("place"), "keep": f.get("keep"), "zone": None,
            "activity_type": f.get("activity_type")}


def intention_trace(name: str) -> dict:
    """Hand-built A4 logs (household-native minutes, dt = 15). Objects c0 (theta L3), c1 (theta L4)."""
    objs, theta, x0 = ["c0", "c1"], {"c0": "L3", "c1": "L4"}, {"c0": "L3", "c1": "L4"}
    m = a4.Machine(objs, {o: [theta[o]] for o in objs}, x0)
    its, ev = [], []

    def res(it):
        its.append(it)
        for typ, d in m.apply(it):
            ev.append({"minute": it["minute"], "phase": 0, "seq": sum(1 for e in ev if e["minute"] == it["minute"]
                                                                        and e["phase"] == 0), "type": typ, "data": d})

    def robot(minute, o, to):
        frm = m.x[o]
        m.x[o] = to
        ev.append({"minute": minute, "phase": 1, "seq": 0, "type": "robot_action", "data": {"action": ["MOVE", o, to],
                                                                                           "valid": True}})
        ev.append({"minute": minute, "phase": 1, "seq": 1, "type": "placement_change",
                   "data": {"object": o, "from": frm, "to": to, "actor": "robot"}})

    if name == "IT1_reaccess":
        # START/ACCESS c1 (FRESH ok) at 15; PUT keep at DESK_FLOOR 30 (parked, NOT paused); robot moves it to L2 at 30
        # (parked disturbance); ACCESS again at 45 -> REACCESS, x = L2 != eps DESK_FLOOR -> failure; PUT release at 60
        # DESK_FLOOR -> scored opportunity; END. T = 8 -> step_ends 0..105; deadline 120 -> TRUNCATED. Mess 60..105 = 4.
        res(_I("a", 15, 0, "START", activity="A", activity_type="t"))
        res(_I("b", 15, 1, "ACCESS", activity="A", object="c1"))
        res(_I("c", 30, 0, "PUT", activity="A", object="c1", place="DESK_FLOOR", keep=True))
        robot(30, "c1", "L2")
        res(_I("d", 45, 0, "ACCESS", activity="A", object="c1"))
        res(_I("e", 60, 0, "PUT", activity="A", object="c1", place="DESK_FLOOR", keep=False))
        res(_I("f", 60, 1, "END", activity="A"))
        exp = {"access_failures": 1, "access_failures_reaccess": 1, "access_failures_fresh": 0,
               "parked_disturbances": 1, "truncated": 1, "scored": 1, "mess_ticks": 4, "mess_minutes_resident": 60,
               "robot_moves": 1, "classes": ["TRUNCATED"]}
    elif name == "IT2_extra_robot_origin":
        # c1 parked IN theta (PUT keep L4 at 30), robot moves it out to DESK_FLOOR at 30 (parked disturbance, label
        # robot); END at 45 -> end_in_place release at DESK_FLOOR, last actor robot -> unscored robot_origin; REF
        # replay place L4 in theta -> non-reference -> EXTRA_ROBOT_ORIGIN. Robot also displaces RELEASED c0 out of
        # theta at 45 (robot_displacements). T = 6 -> step_ends 0..75: mess c1 45..75 = 3 (robot), c0 45..75 = 3.
        res(_I("a", 15, 0, "START", activity="A", activity_type="t"))
        res(_I("b", 15, 1, "ACCESS", activity="A", object="c1"))
        res(_I("c", 30, 0, "PUT", activity="A", object="c1", place="L4", keep=True))
        robot(30, "c1", "DESK_FLOOR")
        res(_I("d", 45, 0, "END", activity="A"))
        robot(45, "c0", "DESK_FLOOR")
        exp = {"unscored_robot_origin": 1, "scored": 0, "parked_disturbances": 1, "robot_displacements": 1,
               "mess_ticks": 6, "mess_minutes_robot": 90, "mess_minutes_resident": 0, "robot_moves": 2,
               "classes": ["EXTRA_ROBOT_ORIGIN"]}
    else:
        raise KeyError(name)
    T = 6 if name == "IT2_extra_robot_origin" else 8
    allev = []
    for t in range(T):
        allev += [e for e in ev if e["minute"] == t * a4.DT]
        allev.append({"minute": t * a4.DT, "phase": 2, "seq": 0, "type": "step_end", "data": {"t": t}})
    allev.sort(key=lambda e: (e["minute"], e["phase"], e["seq"]))
    return {"objects": objs, "theta": theta, "initial": x0, "intentions": its, "events": allev, "T": T,
            "start_min": 0, "expected": exp}


INTENTION_LEVEL = ("IT1_reaccess", "IT2_extra_robot_origin")


def check(expected: dict, a4res: dict, effort: dict | None = None) -> list[str]:
    """Compare a4_evaluate output (one G) [+ effort episode dict] with expected values; return mismatch strings."""
    bad = []
    for k, v in expected.items():
        if k == "classes":
            got = [r["class"] for r in a4res["releases"]]
        elif k in a4res["metrics"]:
            got = a4res["metrics"][k]
        else:
            got = a4res["household"][k]
        if got != v:
            bad.append(f"{k}: expected {v!r}, got {got!r}")
    return bad


def check_effort(expected: dict, ep: dict) -> list[str]:
    bad = []
    for k, v in expected.items():
        got = ep[k]
        if isinstance(v, dict):
            got = {kk: got[kk] for kk in v}
        if got != v:
            bad.append(f"effort {k}: expected {v!r}, got {got!r}")
    return bad
