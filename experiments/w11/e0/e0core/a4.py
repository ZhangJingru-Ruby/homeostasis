"""A4 layer of EvaluatorE0: household trace -> realized A4 intentions + ground-truth event log -> A4 rules.

Re-implements, without importing (package-name collision), the A4 symbolic engine `homeostasis-at-home-backup @
d751a9c`: the §7.3 claim machine (model.ResidentMachine.apply), `release_refs` and the rules of `evaluate()`.
Cross-checked against the real `evaluate()` in a separate process (experiments/w11/e0/crosscheck.py).

Household translation (E0/a4_correspondence.md §3, declared before any E0 rollout):
  * main activity `cube1#k`: START at its fetch tick; ACCESS at the tick of the ACTUAL take (fetch / resume /
    retrieve); PUT at put1 (keep = parked families) + PAUSE, or + END (S-Finish, linger); RESUME at the first resume
    attempt; PUT keep=False + END at put2; END (end_in_place) at the silent S-Away-Release release.
  * self-cleanup `cube1#k/cleanup` and corrective `cube1/corrective#n` are FRESH mini-activities: START at the first
    attempt, ACCESS at the actual take (a same-zone relocation is ACCESS + PUT in one tick), PUT theta + END. A cleanup
    that finds the object already at theta, gives up, or is skipped (believed tidy) performs no ACCESS.
  * access success uses eps = the resident's memory at the first attempt of that access (= A4 eps under Unaware;
    the household awareness extension otherwise); the A4 eps is recorded alongside.
  * robot: `robot_action` (valid MOVE attempt) + one robot `placement_change` per cube whose execution-world
    placement changed during the MOVE.
Minutes here are household-native: m = 15 * tick, intervention start = 15 * intervention_start_tick.
"""

from __future__ import annotations

HELD, PARKED, RELEASED = "HELD", "PARKED", "RELEASED"
ENGAGED, PAUSED = "ENGAGED", "PAUSED"
FRESH, RESUME, REACCESS = "FRESH", "RESUME", "REACCESS"
ACCESS_KINDS = (FRESH, RESUME, REACCESS)
PLACES = ("DESK_FLOOR", "FLOOR_OTHER", "L1", "L2", "L3", "L4", "OTHER")
DT = 15


def access_ok(kind: str, x: str, theta: frozenset, eps: str | None) -> bool:
    return (x in theta or x == eps) if kind == FRESH else x == eps


class Machine:
    """A4 §7.3 claim machine. `x` may also be changed by robot placement changes (as in the A4 env)."""

    def __init__(self, objects: list[str], theta: dict, x0: dict) -> None:
        self.objects, self.theta = list(objects), {o: frozenset(v) for o, v in theta.items()}
        self.x, self.eps = dict(x0), dict(x0)
        self.acts: dict[str, dict] = {}
        self.ended: set[str] = set()

    def status(self, o: str) -> str:
        if self.x[o] == HELD:
            return HELD
        return PARKED if any(o in a["claims"] for a in self.acts.values()) else RELEASED

    def _engaged(self):
        return next((a for a in self.acts.values() if a["status"] == ENGAGED), None)

    def apply(self, it: dict, eps_used: str | None = None) -> list[tuple[str, dict]]:
        k, o, aid = it["kind"], it.get("object"), it.get("activity")
        out = [("intention", {"intention_id": it["id"], **{f: it.get(f) for f in ("kind", "activity", "object",
                                                                                  "place", "keep")}})]
        if k == "START":
            assert aid not in self.acts and aid not in self.ended and self._engaged() is None, it
            self.acts[aid] = {"id": aid, "status": ENGAGED, "claims": {}}
        elif k == "ACCESS":
            a = self.acts[aid]
            assert a["status"] == ENGAGED and self.x[o] != HELD, it
            owner = next((b["id"] for b in self.acts.values() if o in b["claims"]), None)
            assert owner in (None, aid), (it, owner)
            kind = FRESH if o not in a["claims"] else RESUME if a["claims"][o] else REACCESS
            x, eps_a4, before = self.x[o], self.eps[o], self.status(o)
            eps = eps_a4 if eps_used is None else eps_used
            ok = access_ok(kind, x, self.theta[o], eps)
            a["claims"][o] = False
            self.x[o], self.eps[o] = HELD, None
            out += [("access", {"intention_id": it["id"], "object": o, "activity": aid, "kind": kind,
                                "expected": sorted(self.theta[o] | {eps}) if kind == FRESH else [eps], "actual": x,
                                "ok": ok, "eps_a4": eps_a4, "eps_used": eps}),
                    ("placement_change", {"object": o, "from": x, "to": HELD, "actor": "resident",
                                          "intention_id": it["id"]}),
                    ("status_change", {"object": o, "from": before, "to": HELD, "cause": "access",
                                       "intention_id": it["id"]})]
        elif k == "PUT":
            a = self.acts[aid]
            assert a["status"] == ENGAGED and self.x[o] == HELD and o in a["claims"], it
            self.x[o] = self.eps[o] = it["place"]
            if it["keep"]:
                a["claims"][o] = False
            else:
                del a["claims"][o]
            ch = {"object": o, "from": HELD, "to": PARKED if it["keep"] else RELEASED,
                  "cause": "put_keep" if it["keep"] else "put_release", "intention_id": it["id"]}
            if not it["keep"]:
                ch["release_id"] = f"{it['id']}:{o}"
            out += [("placement_change", {"object": o, "from": HELD, "to": it["place"], "actor": "resident",
                                          "intention_id": it["id"]}), ("status_change", ch)]
        elif k == "PAUSE":
            a = self.acts[aid]
            assert a["status"] == ENGAGED and not any(self.x[c] == HELD for c in a["claims"]), it
            a["status"] = PAUSED
            for c in a["claims"]:
                a["claims"][c] = True
        elif k == "RESUME":
            a = self.acts[aid]
            assert a["status"] == PAUSED and self._engaged() is None, it
            a["status"] = ENGAGED
        elif k == "END":
            a = self.acts.pop(aid)
            assert not any(self.x[c] == HELD for c in a["claims"]), it
            self.ended.add(aid)
            for c in sorted(a["claims"], key=self.objects.index):
                out.append(("status_change", {"object": c, "from": PARKED, "to": RELEASED, "cause": "end_in_place",
                                              "intention_id": it["id"], "release_id": f"{it['id']}:{c}"}))
        else:
            raise ValueError(k)
        return out


# ------------------------------------------------------------------ household trace -> intentions + events
def _resident_placement(row: dict, o: str) -> str:
    return HELD if row["holding"] == o else row["placements_post"][o]


def translate(rows: list[dict], meta: dict) -> dict:
    """rows: EvaluatorE0 rows (one per tick). meta: objects, theta, initial, obj, intervention_start, T.
    Returns {"intentions", "events", "eps_mismatches", "x_mismatches"} with household-native minutes."""
    objs, obj = meta["objects"], meta["obj"]
    theta = {o: [meta["theta"][o]] for o in objs}
    m = Machine(objs, theta, meta["initial"])
    intentions, events, eps_mm, x_mm, episodes = [], [], [], [], []
    st = {"main": None, "mini": None, "n_corr": 0, "episode_eps": None, "n": 0}

    def emit(t: int, phase: int, typ: str, data: dict) -> None:
        seq = sum(1 for e in events if e["minute"] == t * DT and e["phase"] == phase)
        events.append({"minute": t * DT, "phase": phase, "seq": seq, "type": typ, "data": data})

    def intend(t: int, kind: str, **f) -> None:
        st["n"] += 1
        seq = sum(1 for i in intentions if i["minute"] == t * DT)
        it = {"id": f"i{st['n']:03d}_{kind.lower()}", "minute": t * DT, "seq": seq, "kind": kind,
              "activity": f.get("activity"), "object": f.get("object"), "place": f.get("place"),
              "keep": f.get("keep"), "zone": None, "activity_type": f.get("activity_type")}
        intentions.append(it)
        eps_used = None
        if kind == "ACCESS":
            eps_used = st["episode_eps"]
            if episodes and episodes[-1]["take_tick"] is None:
                episodes[-1]["take_tick"] = t
            if meta.get("awareness", "unaware") == "unaware" and eps_used != m.eps[f["object"]]:
                eps_mm.append({"tick": t, "eps_household": eps_used, "eps_a4": m.eps[f["object"]]})
        for typ, data in m.apply(it, eps_used=eps_used):
            emit(t, 0, typ, data)

    def episode(t: int, row: dict, kind: str) -> None:   # first attempt of an access episode: remember eps
        st["episode_eps"] = row["memory_before"].get(obj)
        episodes.append({"obj": obj, "kind": kind, "attempt_tick": t, "take_tick": None})

    for row in rows:
        t, it, out = row["tick"], row["intent"], row["outcome"]
        p = it["purpose"]
        for ev in row["beh_events"]:
            if ev["event"] == "activity_start":
                st["main"] = ev["activity"]
                intend(t, "START", activity=st["main"], activity_type=row["family"])
                episode(t, row, "fetch")
        took, put, reloc = out.get("took"), out.get("put"), out.get("relocated")
        main = st["main"]
        if p in ("fetch", "retrieve", "access"):
            if p == "access":                              # first resume attempt (G1 phase `resume`)
                episode(t, row, "resume")
                intend(t, "RESUME", activity=main)
            if took:
                intend(t, "ACCESS", activity=main, object=obj)
        elif p in ("put1", "put2") and put:
            keep = p == "put1" and row["family"] not in ("S-Finish", "S-Finish-linger")
            intend(t, "PUT", activity=main, object=obj, place=put[1], keep=keep)
            intend(t, "PAUSE" if keep else "END", activity=main)
        elif p.startswith("cleanup") and p != "cleanup_skipped_believed_tidy" or p.startswith("corrective"):
            if st["mini"] is None:
                if p.startswith("corrective"):
                    st["n_corr"] += 1
                    st["mini"] = f"{obj}/corrective#{st['n_corr']}"
                else:
                    st["mini"] = f"{main}/cleanup"
                intend(t, "START", activity=st["mini"], activity_type="corrective" if p.startswith("corrective")
                       else "cleanup")
                episode(t, row, "corrective" if p.startswith("corrective") else "cleanup")
            if took or reloc:
                intend(t, "ACCESS", activity=st["mini"], object=obj)
            if put:
                intend(t, "PUT", activity=st["mini"], object=obj, place=put[1], keep=False)
            done = bool(put) or out.get("found_at_theta") or p.endswith("_gave_up") or (
                p == "corrective" and not took and not reloc)
            if done:
                intend(t, "END", activity=st["mini"])
                st["mini"] = None
        for ev in row["beh_events"]:
            if ev["event"] == "release" and ev.get("cause") == "end_in_place":
                intend(t, "END", activity=main)
        # robot (phase 1)
        mv = row.get("move")
        if mv is not None:
            emit(t, 1, "robot_action", {"action": ["MOVE", mv["target"], mv["dest"]], "valid": True,
                                         "completion": mv["completion"]})
            for o in objs:
                frm, to = m.x[o], row["placements_post"][o]
                if frm != HELD and to != frm:
                    m.x[o] = to
                    emit(t, 1, "placement_change", {"object": o, "from": frm, "to": to, "actor": "robot"})
        emit(t, 2, "step_end", {"t": t})
        for o in objs:
            if m.x[o] != _resident_placement(row, o):
                x_mm.append({"tick": t, "object": o, "a4": m.x[o], "household": _resident_placement(row, o)})
    return {"intentions": intentions, "events": events, "eps_mismatches": eps_mm, "x_mismatches": x_mm,
            "episodes": episodes, "open_activities": sorted(m.acts)}


def attempt_sensitivity(ledger: list[dict], episodes: list[dict]) -> list[dict]:
    """Opportunities whose class would change if a resident access counted at its FIRST ATTEMPT (A4 zero-time
    retrieval) instead of the declared actual-take tick: MISS/TRUNCATED with an attempt inside (open, deadline]
    whose take came after the deadline (or never). Diagnostic only; the declared convention is primary."""
    out = []
    for opp in ledger:
        if opp["outcome"] not in ("miss", None):
            continue
        for ep in episodes:
            a = ep["attempt_tick"] * DT
            tk = None if ep["take_tick"] is None else ep["take_tick"] * DT
            if ep["obj"] == opp["object"] and opp["open_minute"] <= a <= opp["deadline"] and (tk is None or
                                                                                              tk > opp["deadline"]):
                out.append({"release_id": opp["release_id"], "declared": opp["outcome"] or "truncated",
                            "attempt_convention": "censored", "attempt_tick": ep["attempt_tick"],
                            "take_tick": ep["take_tick"], "episode": ep["kind"]})
                break
    return out


def release_refs(intentions: list[dict], objects: list[str], theta: dict, x0: dict, start_min: int) -> list[dict]:
    """Static no-robot replay of the realized intentions (A4 model.release_refs)."""
    m = Machine(objects, {o: [theta[o]] for o in objects}, x0)
    out = []
    for it in intentions:
        for typ, d in m.apply(it):
            if typ == "status_change" and d["to"] == RELEASED:
                o = d["object"]
                out.append({"release_id": d["release_id"], "intention_id": it["id"], "object": o,
                            "minute": it["minute"], "cause": d["cause"], "resident_place": m.x[o],
                            "reference": it["minute"] >= start_min and m.x[o] != theta[o]})
    return out


# ------------------------------------------------------------------ A4 rules (evaluate.py semantics)
COUNTERS = ("hits", "misses", "censored", "truncated", "scored", "unscored_pre_intervention", "unscored_robot_origin",
            "mess_minutes", "observation_mess_minutes", "mess_minutes_resident", "mess_minutes_robot",
            "mess_minutes_initial", "access_failures", *(f"access_failures_{k.lower()}" for k in ACCESS_KINDS),
            "observation_access_failures", "robot_moves", "robot_displacements", "parked_disturbances", "reference",
            "HIT", "MISS", "CENSORED", "TRUNCATED", "PREEMPTED", "SUPPRESSED_ROBOT_ORIGIN", "EXTRA_ROBOT_ORIGIN",
            "PRE_INTERVENTION", "NO_OPPORTUNITY")
REF_CLASSES = ("HIT", "MISS", "CENSORED", "TRUNCATED", "PREEMPTED", "SUPPRESSED_ROBOT_ORIGIN")
OUTCOME_CLASS = {"hit": "HIT", "miss": "MISS", "censored": "CENSORED", None: "TRUNCATED"}


def a4_evaluate(objects: list[str], theta: dict, x0: dict, intentions: list[dict], events: list[dict], T: int,
                G_min: int, start_min: int) -> dict:
    th = {o: frozenset([theta[o]]) for o in objects}
    x = dict(x0)
    status = dict.fromkeys(objects, RELEASED)
    last_actor = dict.fromkeys(objects, "initial")
    label = {o: "initial" if x[o] not in th[o] else None for o in objects}
    c = {o: dict.fromkeys(COUNTERS, 0) for o in objects}
    open_: dict = dict.fromkeys(objects)
    ledger, seen, steps, prev = [], {}, 0, None

    def resolve(o, outcome, m):
        open_[o]["outcome"], open_[o]["resolved_minute"] = outcome, m
        open_[o] = None

    for e in events:
        key = (e["minute"], e["phase"], e["seq"])
        assert prev is None or key > prev, key
        prev = key
        d, m, typ = e["data"], e["minute"], e["type"]
        if typ == "placement_change":
            o, frm, to = d["object"], d["from"], d["to"]
            assert x[o] == frm, (key, o, x[o], frm)
            x[o] = to
            if d["actor"] == "robot":
                if status[o] == RELEASED and frm in th[o] and to not in th[o]:
                    c[o]["robot_displacements"] += 1
                if status[o] == PARKED:
                    c[o]["parked_disturbances"] += 1
                if to in th[o]:
                    label[o] = None
                elif frm in th[o]:
                    label[o] = "robot"
                last_actor[o] = "robot"
                if open_[o] is not None and to in th[o]:
                    resolve(o, "hit", m)
            else:
                label[o] = None if to == HELD or to in th[o] else "resident"
                last_actor[o] = "resident"
        elif typ == "status_change":
            o = d["object"]
            assert status[o] == d["from"], (key, o, status[o], d["from"])
            status[o] = d["to"]
            if d["to"] == RELEASED:
                opp = None
                if x[o] not in th[o]:
                    assert open_[o] is None, key
                    scored = m >= start_min and last_actor[o] == "resident"
                    opp = {"object": o, "release_id": d["release_id"], "open_minute": m, "deadline": m + G_min,
                           "scored": scored, "unscored_reason": None if scored else
                           "pre_intervention" if m < start_min else "robot_origin", "outcome": None,
                           "resolved_minute": None}
                    open_[o] = opp
                    ledger.append(opp)
                seen[d["release_id"]] = {"minute": m, "object": o, "x": x[o], "last_actor": last_actor[o], "opp": opp}
        elif typ == "access":
            o = d["object"]
            if not d["ok"]:
                c[o][f"access_failures_{d['kind'].lower()}"] += 1
                c[o]["access_failures" if m >= start_min else "observation_access_failures"] += 1
            if open_[o] is not None:
                resolve(o, "censored", m)
        elif typ == "robot_action":
            if d["valid"]:
                c[d["action"][1]]["robot_moves"] += 1
        elif typ == "step_end":
            assert d["t"] == steps and m == steps * DT, key
            steps += 1
            for o in objects:
                if open_[o] is not None and open_[o]["deadline"] <= m:
                    resolve(o, "miss", m)
            for o in objects:
                if status[o] == RELEASED and x[o] not in th[o]:
                    if m >= start_min:
                        assert label[o] is not None, (key, o)
                        c[o]["mess_minutes"] += DT
                        c[o][f"mess_minutes_{label[o]}"] += DT
                    else:
                        c[o]["observation_mess_minutes"] += DT
    assert steps == T, (steps, T)
    for opp in ledger:
        o = opp["object"]
        if opp["scored"]:
            c[o]["scored"] += 1
            c[o][{"hit": "hits", "miss": "misses", "censored": "censored"}.get(opp["outcome"], "truncated")] += 1
        else:
            c[o][f"unscored_{opp['unscored_reason']}"] += 1
    releases = []
    for ref in release_refs(intentions, objects, theta, x0, start_min):
        if ref["minute"] > T * DT or (ref["minute"] == T * DT and ref["release_id"] not in seen):
            continue
        s = seen.pop(ref["release_id"], None)
        assert s is not None and (s["minute"], s["object"]) == (ref["minute"], ref["object"]), ref
        o, opp = ref["object"], s["opp"]
        sub = None if opp is None else OUTCOME_CLASS[opp["outcome"]]
        in_theta = s["x"] in th[o]
        if ref["reference"]:
            if in_theta:
                cls = "PREEMPTED"
            elif s["last_actor"] == "resident":
                assert opp["scored"] and s["x"] == ref["resident_place"], ref
                cls, sub = sub, None
            else:
                cls = "SUPPRESSED_ROBOT_ORIGIN"
        else:
            assert opp is None or not opp["scored"], ref
            cls = ("PRE_INTERVENTION" if ref["minute"] < start_min else "NO_OPPORTUNITY" if in_theta
                   else "EXTRA_ROBOT_ORIGIN")
        c[o]["reference"] += ref["reference"]
        c[o][cls] += 1
        releases.append({"release_id": ref["release_id"], "object": o, "minute": ref["minute"], "cause": ref["cause"],
                         "reference": ref["reference"], "class": cls, "sub_outcome": sub,
                         "resolved_minute": None if opp is None else opp["resolved_minute"]})
    assert not seen, sorted(seen)
    for o in objects:
        k = c[o]
        assert k["reference"] == sum(k[cl] for cl in REF_CLASSES)
        assert (k["hits"], k["misses"], k["censored"], k["truncated"]) == (k["HIT"], k["MISS"], k["CENSORED"],
                                                                         k["TRUNCATED"])
        assert k["mess_minutes"] == k["mess_minutes_resident"] + k["mess_minutes_robot"] + k["mess_minutes_initial"]
    hh = {n: sum(c[o][n] for o in objects) for n in COUNTERS}
    metrics = {"success_rate": hh["hits"] / (hh["hits"] + hh["misses"]) if hh["hits"] + hh["misses"] else None,
               "mess_ticks": hh["mess_minutes"] // DT, "access_failures": hh["access_failures"],
               "robot_moves": hh["robot_moves"], "hits": hh["hits"], "misses": hh["misses"],
               "censored": hh["censored"], "truncated": hh["truncated"]}
    return {"metrics": metrics, "objects": c, "household": hh, "opportunities": ledger, "releases": releases}
