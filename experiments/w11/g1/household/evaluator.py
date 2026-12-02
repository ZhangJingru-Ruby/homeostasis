"""Evaluator-lite (G1): reads everything (truth, private resident state, MOVE evaluation); never read by the policy.

Pre-declared metric definitions (copied into G1/REPORT.md before the rollout matrix):
  access_failures       resident `access` attempts (resume after a pause) that do not find the object where remembered
  search_inspections    placements inspected while searching (purpose `retrieve` or `cleanup_search`)
  retrievals            objects taken after a search (purpose `retrieve`)
  cleanup_transports    resident put-backs to theta during self-cleanup (`cleanup_put`, or same-zone relocation)
  cleanup_unneeded      cleanup search that finds the object already at theta (no transport)
  resident_transports   retrievals + cleanup_transports (object moves beyond the scripted activity fetch/put)
  not_found             searches that exhausted the search order
  released_off_theta    ticks (end of tick) where the activity is finished (released), the object is not held and
                        not at theta  (A4 Mess analogue for the active object)
  MOVEs                 attempted; by completion; placement_success (W09 window); full_move_strict (incl. retreat)
  household_consequence per MOVE: first resident interaction with the moved object after the MOVE tick
  censored              resident script not finished at T (consequences after T are unobserved)
"""

from __future__ import annotations


class EvaluatorLite:
    tier = "privileged"

    def __init__(self, binding, behavior, embodiment) -> None:
        self.b, self.beh, self.emb = binding, behavior, embodiment
        self.rows: list[dict] = []

    def record(self, t: int, resident_rec: dict, action: dict, move_rec: dict | None, holding: str | None) -> dict:
        pl = {o: self.b.placement_of(o) for o in sorted(self.b.inner._cubes)}
        th = self.beh.theta
        o = self.beh.obj
        released = self.beh.released_at is not None and not self.beh.committed
        row = {"tick": t, "resident_zone": self.emb.zone, "holding": holding, "phase_after": self.beh.phase,
               "committed": self.beh.committed, "released": released, "placements": pl,
               "at_theta": {c: pl[c] == th[c] for c in pl},
               "released_off_theta": bool(released and holding != o and pl[o] != th[o]),
               "resident": resident_rec, "robot": action}
        if move_rec is not None:
            row["move"] = {k: move_rec.get(k) for k in ("target", "dest", "completion", "loop_exit_raw", "plan_length",
                                                        "step0", "last_step", "placement_success", "full_move_strict",
                                                        "planning_time_s", "exec_time_s", "outcome", "wall_s")}
        self.rows.append(row)
        return row

    def summary(self, moves: list[dict], T: int) -> dict:
        ev = [r["resident"] for r in self.rows]
        outs = [e["outcome"] for e in ev]
        purp = lambda e: e["intent"]["purpose"]  # noqa: E731
        m = {"access_failures": sum(1 for e in ev if purp(e) == "access" and not e["outcome"].get("took")),
             "search_inspections": sum(len(e["outcome"]["inspected"]) for e in ev
                                       if purp(e) in ("retrieve", "cleanup_search")),
             "retrievals": sum(1 for e in ev if purp(e) == "retrieve" and e["outcome"].get("took")),
             "cleanup_transports": sum(1 for e in ev if (purp(e) == "cleanup_put" and e["outcome"].get("put"))
                                       or e["outcome"].get("relocated")),
             "cleanup_unneeded": sum(1 for o in outs if o.get("found_at_theta")),
             "not_found": sum(1 for e in ev if purp(e).endswith("_gave_up")),
             "released_off_theta_ticks": sum(1 for r in self.rows if r["released_off_theta"])}
        m["resident_transports"] = m["retrievals"] + m["cleanup_transports"]
        comp = {}
        for mv in moves:
            comp[mv["completion"]] = comp.get(mv["completion"], 0) + 1
        m["moves"] = {"attempted": len(moves), "by_completion": comp,
                      "placement_success": sum(1 for mv in moves if mv["placement_success"]),
                      "full_move_strict": sum(1 for mv in moves if mv["full_move_strict"])}
        m["final_placements"] = self.rows[-1]["placements"] if self.rows else {}
        m["censored"] = self.beh.phase != "done"
        m["final_phase"] = self.beh.phase
        return m

    def consequences(self, moves: list[dict]) -> list[str]:
        """household_consequence per MOVE (first resident interaction with the moved object after the MOVE tick)."""
        out = []
        for mv in moves:
            tm, label = mv["tick"], "no_interaction_before_end"
            for r in self.rows:
                if r["tick"] <= tm:
                    continue
                e = r["resident"]
                p, o = e["intent"]["purpose"], e["outcome"]
                if p == "access":
                    label = "access_ok" if o.get("took") else "access_failure"
                    if not o.get("took"):
                        later = [x for x in self.rows if x["tick"] > r["tick"]]
                        if any(x["resident"]["outcome"].get("took") and x["resident"]["intent"]["purpose"] == "retrieve"
                               for x in later):
                            label += "+search+retrieval"
                        else:
                            label += "+search_unresolved_by_T"
                    break
                if p == "cleanup_pickup":
                    if o.get("took"):
                        label = "cleanup_transport_needed"
                    else:
                        later = [x for x in self.rows if x["tick"] > r["tick"]]
                        label = ("cleanup_unneeded" if any(x["resident"]["outcome"].get("found_at_theta") for x in later)
                                 else "cleanup_check_missing")
                    break
                if p in ("fetch", "retrieve", "cleanup_search"):
                    label = f"{p}:{'took' if o.get('took') else 'seen' if o.get('seen') else 'not_found'}"
                    break
            out.append(label)
        return out
