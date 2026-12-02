"""EvaluatorE0: object-keyed household evaluator (DESIGN §7). Reads everything (truth, private resident state, MOVE
evaluation); never read by the policy or the resident.

Outputs per run (pre-declared, no scalar, no weights):
  a4[G]      A4 vector (SR_G, Mess ticks with initial/resident/robot attribution, AccessFailures official + per kind,
             Moves) + opportunity ledger + REF release classes, for G in G_ticks (a4.py)
  effort     human-effort components (a)-(f), per episode and per activity, never summed across components
  robot      per-MOVE completion / placement / full-MOVE (household-only, separate)
  sensitivity  ledger rows whose class depends on the declared access-timing convention (diagnostic)
"""

from __future__ import annotations

from . import a4

TRANSPORT_TYPES = ("retrieval", "cleanup_put", "cleanup_relocation", "corrective")
TRIP_PURPOSES = ("retrieve", "cleanup_pickup", "cleanup_put", "cleanup_search", "corrective", "corrective_put")
CLEANUP_PURPOSES = ("cleanup_pickup", "cleanup_put", "cleanup_search", "cleanup_search_gave_up")
PARETO_KEYS = ("access_failures", "search_inspections", "transports", "task_trips", "resumption_delay",
               "self_cleanup_actions", "mess_ticks")


class EvaluatorE0:
    tier = "privileged"

    def __init__(self, behavior, memory, placements_fn, objects: list[str], case: dict, awareness: str,
                 zone0: str = "SHELF_SIDE") -> None:
        self.beh, self.mem, self.placements_fn = behavior, memory, placements_fn
        self.objects, self.case, self.awareness, self.zone0 = list(objects), case, awareness, zone0
        self.rows: list[dict] = []
        self._mem_before = dict(memory.last_known)
        self._log_n = 0

    def before_resident(self) -> None:
        """Snapshot the resident memory before its turn (eps of an access = memory at the first attempt).
        Behavior-log events are collected from the end of the previous record (incl. construction-time starts)."""
        self._mem_before = dict(self.mem.last_known)

    def record(self, t: int, rr: dict, zone: str, pre_robot: dict, action: dict, forced: bool, move: dict | None,
               holding: str | None) -> dict:
        ev = self.beh.log[self._log_n:]
        row = {"tick": t, "resident_zone": zone, "intent": rr["intent"], "outcome": rr["outcome"],
               "activity_id": self.beh.activity_id, "family": self.beh.family, "phase_after": self.beh.phase,
               "committed": self.beh.committed, "released_at": self.beh.released_at, "holding": holding,
               "memory_before": self._mem_before, "memory_after": dict(self.mem.last_known),
               "beh_events": [dict(e) for e in ev],
               "placements_pre_robot": pre_robot, "placements_post": self.placements_fn(),
               "robot": action, "forced_wait": forced, "move": None}
        if move is not None:
            row["move"] = {k: move.get(k) for k in ("target", "dest", "completion", "placement_success",
                                                     "full_move_strict", "plan_length")}
        self._log_n = len(self.beh.log)
        self.rows.append(row)
        return row

    # ------------------------------------------------------------------ outputs
    def meta(self) -> dict:
        return {"objects": self.objects, "theta": dict(self.beh.theta), "initial": dict(self.case["initial"]),
                "obj": self.beh.obj, "intervention_start": int(self.case["intervention_start"]),
                "T": len(self.rows), "awareness": self.awareness}

    def finalize(self, G_ticks: list[int]) -> dict:
        meta = self.meta()
        tr = a4.translate(self.rows, meta)
        start = meta["intervention_start"] * a4.DT
        res = {"translation": {k: tr[k] for k in ("eps_mismatches", "x_mismatches", "open_activities", "episodes")},
               "a4": {}}
        for G in G_ticks:
            r = a4.a4_evaluate(self.objects, meta["theta"], meta["initial"], tr["intentions"], tr["events"],
                               meta["T"], G * a4.DT, start)
            res["a4"][str(G)] = {"metrics": r["metrics"], "household": r["household"], "objects": r["objects"],
                                 "opportunities": r["opportunities"], "releases": r["releases"],
                                 "sensitivity_attempt": a4.attempt_sensitivity(r["opportunities"], tr["episodes"])}
        res["effort"] = effort_components(self.rows, self.case, self.zone0)
        res["robot"] = [dict(r["move"], tick=r["tick"]) for r in self.rows if r["move"] is not None]
        res["intentions"], res["events"] = tr["intentions"], tr["events"]
        return res


def effort_components(rows: list[dict], case: dict, zone0: str = "SHELF_SIDE") -> dict:
    """(a)-(f) of DESIGN §7, per episode and per activity id. Overlaps are documented, not netted."""
    acts: dict[str, dict] = {}

    def A(aid):
        return acts.setdefault(aid or "none", {
            "transports": dict.fromkeys(TRANSPORT_TYPES, 0), "zone_transitions": 0, "task_trips": 0,
            "search_inspections": 0, "corrective_relocations": 0, "self_cleanup_actions": 0,
            "cleanup_skipped_believed_tidy": False, "access_failures_household": 0})

    prev_zone = zone0
    for r in rows:
        it, out, aid = r["intent"], r["outcome"], r["activity_id"]
        p, z, a = it["purpose"], r["resident_zone"], A(r["activity_id"])
        if z != prev_zone:
            a["zone_transitions"] += 1
            if p in TRIP_PURPOSES or (p == "access" and z != "DESK"):
                a["task_trips"] += 1
        prev_zone = z
        if p in ("retrieve", "cleanup_search"):
            a["search_inspections"] += len(out["inspected"])
        if out.get("took") and (p == "retrieve" or (p == "access" and out.get("took_from") != "DESK_FLOOR")):
            a["transports"]["retrieval"] += 1
        if p == "cleanup_put" and out.get("put"):
            a["transports"]["cleanup_put"] += 1
        if p == "cleanup_search" and out.get("relocated"):
            a["transports"]["cleanup_relocation"] += 1
        if (p == "corrective" and out.get("relocated")) or (p == "corrective_put" and out.get("put")):
            a["transports"]["corrective"] += 1
            a["corrective_relocations"] += 1
        if p in CLEANUP_PURPOSES:
            a["self_cleanup_actions"] += 1
        if p == "cleanup_skipped_believed_tidy":
            a["cleanup_skipped_believed_tidy"] = True
        if p == "access" and not out.get("took"):
            a["access_failures_household"] += 1
    # (e) activity resumption delay: scheduled resume tick -> successful re-take
    delays = {}
    for act in case.get("activities") or []:
        tl = act["timeline"]
        if "resume" not in tl:
            continue
        take = next((r["tick"] for r in rows if r["tick"] >= tl["resume"] and r["activity_id"] == act["id"]
                     and r["intent"]["purpose"] in ("access", "retrieve") and r["outcome"].get("took")), None)
        delays[act["id"]] = {"scheduled": tl["resume"], "retake": take,
                             "delay": None if take is None else take - tl["resume"], "censored": take is None}
    ep = {"transports": {k: sum(v["transports"][k] for v in acts.values()) for k in TRANSPORT_TYPES}}
    for k in ("zone_transitions", "task_trips", "search_inspections", "corrective_relocations",
              "self_cleanup_actions", "access_failures_household"):
        ep[k] = sum(v[k] for v in acts.values())
    ep["transports_total"] = sum(ep["transports"].values())
    ep["cleanup_skipped_believed_tidy"] = any(v["cleanup_skipped_believed_tidy"] for v in acts.values())
    ep["resumption"] = delays
    ep["resumption_delay"] = sum((d["delay"] or 0) for d in delays.values())
    ep["resumption_censored"] = any(d["censored"] for d in delays.values())
    return {"episode": ep, "per_activity": acts,
            "overlaps": "(a) shares events with (d) and (f); (b) task trips share events with (f); not netted"}


def pareto_vector(res: dict, G: str = "4") -> dict:
    e = res["effort"]["episode"]
    return {"access_failures": res["a4"][G]["metrics"]["access_failures"], "search_inspections": e["search_inspections"],
            "transports": e["transports_total"], "task_trips": e["task_trips"], "resumption_delay": e["resumption_delay"],
            "self_cleanup_actions": e["self_cleanup_actions"], "mess_ticks": res["a4"][G]["metrics"]["mess_ticks"]}


def pareto_class(probe: dict, never: dict) -> str:
    """helpful = Pareto-dominates the matched Never run; harmful = dominated by it; trade-off = neither; neutral = equal."""
    le = all(probe[k] <= never[k] for k in PARETO_KEYS)
    ge = all(probe[k] >= never[k] for k in PARETO_KEYS)
    if le and ge:
        return "neutral"
    if le:
        return "helpful"
    if ge:
        return "harmful"
    return "trade-off"
