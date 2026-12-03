"""IntervalLedger v1 (W11 Phase III WP4): the temporal-evidence contract for WHEN data (F1, R1-R2), robot-side.

Reads ONLY public observations (`obs`: t, human zone states, object placements / WITH_RESIDENT / None) and typed public
events (PublicHistory). It runs BESIDE the reference accumulator (`belief.HouseholdBelief`, frozen as the p2-v1 baseline,
whose limitations are documented below) and never changes any policy input.

Parked interval i for object o
  opens   at the first observation with o resting on the workspace while the resident is not detected at the workspace
          zone (start_obs = that observation time; start_lb = previous observation time: parking happened in
          (start_lb, start_obs]). The interval id is kept across every later state change until resolution.
  presence the resident detected at the workspace zone WITHOUT an observed interaction with o is logged as
          `presence` (arrive / leave times); it does NOT resolve, restart or shorten the interval (F1: tau_i is the
          time until the resident next INTERACTS with o).
Resolution kinds (each with t_resolved = observation time of the evidence, t_prev = previous observation time, so the
event time is interval-censored in (t_prev, t_resolved]; elapsed values are measured from the ORIGINAL start_obs):
  observed_return       o seen WITH_RESIDENT, or put down / relocated onto the workspace by a non-robot agent
  observed_put_back     o relocated by a non-robot agent to a storage placement (observed at both ends)
  robot_censored        the robot's own MOVE of o took it off the workspace (MOVE report placed, and/or the next
                        observation no longer shows o on the workspace). `confirmed` iff every observation since
                        start_obs saw o on the workspace and the workspace zone was covered (declared coverage
                        assumption: interactions between consecutive observations are visible as a state change);
                        `resident_present` records whether the resident was at the workspace at the MOVE.
  admin_censored_T      still open at the episode end and o seen on the workspace at the last observation
  unresolved_unobserved o (or the workspace zone) became unobserved and no later observation explains it
  possible_event        o's state changed between observations with actor unknown (disappeared then reappeared,
                        appeared elsewhere): an interaction may have occurred in (t_prev, t_resolved] but its type is
                        not observed -> NOT a return, NOT a no-return
A robot MOVE that leaves o on the workspace (failed / not placed) does not censor; the interval continues and the
attempt is logged (`failed_move_attempts`).

Reference accumulator limitations found by this audit (2026-12-03, hand-built sequences, tests/test_p3_intervals.py):
  L1 a robot censor during `pending` records elapsed from the resident's RETURN time, not the parked start;
  L2 a resident visit without object use re-opens the interval from "now" (original start lost);
  L3 an object that disappears unobserved (actor unknown) is counted `no_return_by_end` at T (unobserved -> negative);
  L4 `return` gaps are measured to the resident's arrival at the workspace, not to the observed interaction.
The accumulator is kept unchanged (G3/G3_v2/G4 reproducibility); new temporal evidence uses this ledger.
"""

from __future__ import annotations

WITH_RESIDENT = "WITH_RESIDENT"
KINDS = ("observed_return", "observed_put_back", "robot_censored", "admin_censored_T", "unresolved_unobserved",
         "possible_event")
LEDGER_VERSION = "interval-ledger-v1"


class IntervalLedger:
    def __init__(self, household_id: str, workspace: str = "WORKTOP", workspace_zone: str = "DESK") -> None:
        self.hid, self.ws, self.wz = household_id, workspace, workspace_zone
        self.open: dict[str, dict] = {}
        self.closed: list[dict] = []
        self._n = 0
        self._episode: int | None = None
        self._prev_t: float | None = None
        self._prev_obs: dict | None = None
        self._resident_at_ws = False

    # ------------------------------------------------------------------ episode bookkeeping
    def begin_episode(self, episode_id: int) -> None:
        self._episode, self._prev_t, self._prev_obs, self._resident_at_ws = int(episode_id), None, None, False
        self.open = {}

    def _new(self, o: str, t: float) -> None:
        self._n += 1
        self.open[o] = {"id": f"{self.hid}/e{self._episode}/i{self._n}", "obj": o, "episode": self._episode,
                        "start_obs": t, "start_lb": self._prev_t, "obs_times": [t], "presence": [],
                        "continuous": True, "failed_move_attempts": []}

    def _close(self, o: str, kind: str, t: float, **extra) -> None:
        iv = self.open.pop(o)
        assert kind in KINDS
        iv.update(kind=kind, t_resolved=t, t_prev=self._prev_t,
                  elapsed_s=round(t - iv["start_obs"], 3),
                  elapsed_lb_s=None if self._prev_t is None else round(max(0.0, self._prev_t - iv["start_obs"]), 3),
                  **extra)
        self.closed.append(iv)

    # ------------------------------------------------------------------ ingestion
    def ingest(self, events: list[dict], obs: dict) -> None:
        """events: the typed public events derived from this observation and the robot's MOVE events attached right
        after the PREVIOUS observation (PublicHistory order); obs: the current observation."""
        t = float(obs["t"])
        ws_state = obs["human"].get(self.wz, "unobserved")
        at_ws = ws_state == "detected"
        objs = obs["objects"]
        handled = set()
        for e in events:
            ty, o = e["type"], e.get("obj")
            if o is None or o not in self.open:
                continue
            iv = self.open[o]
            if ty == "robot_move":
                iv.setdefault("_move", {"t": e["t"], "completion": e.get("completion"), "to": e.get("to")})
                continue
            if ty == "held_inferred":
                self._close(o, "observed_return", t, evidence="held_inferred")
            elif ty in ("relocated", "put_down_inferred") and e.get("actor") == "not_robot":
                kind = "observed_return" if e["to"] == self.ws else "observed_put_back"
                self._close(o, kind, t, evidence=ty, to=e["to"])
            elif ty == "relocated" and e.get("actor") == "robot_self":
                self._censor(o, t, e)
            elif ty == "disappeared":
                mv = iv.get("_move")
                if e.get("actor") == "robot_self" and mv:
                    self._censor(o, t, e)
                else:
                    iv["unobserved_since"] = t
                    iv["continuous"] = False
            elif ty == "appeared" and iv.get("unobserved_since") is not None:
                self._close(o, "possible_event", t, evidence=f"appeared at {e.get('at')} after unobserved gap",
                            at=e.get("at"))
            handled.add(o)
        # robot MOVE reports whose consequence is visible now
        for o in list(self.open):
            iv = self.open[o]
            mv = iv.get("_move")
            if mv is None:
                continue
            if objs.get(o) == self.ws:            # still on the workspace: failed / not placed -> not a censor
                iv["failed_move_attempts"].append({"t": mv["t"], "completion": mv["completion"]})
                iv.pop("_move")
        # interval maintenance on the current observation
        for o in list(self.open):
            iv = self.open[o]
            at = objs.get(o)
            if at == self.ws and o not in handled:
                iv["obs_times"].append(t)
                if iv.get("unobserved_since") is not None:   # seen again on the workspace after a gap
                    iv["gaps"] = iv.get("gaps", []) + [(iv.pop("unobserved_since"), t)]
            elif at is None and iv.get("unobserved_since") is None:
                iv["unobserved_since"] = t
                iv["continuous"] = False
            if ws_state == "unobserved":
                iv["continuous"] = False
        if at_ws and not self._resident_at_ws:
            for iv in self.open.values():
                iv["presence"].append({"arrive": t, "leave": None})
        if not at_ws and self._resident_at_ws:
            for iv in self.open.values():
                if iv["presence"] and iv["presence"][-1]["leave"] is None:
                    iv["presence"][-1]["leave"] = t
        # open new intervals
        for o, at in objs.items():
            if at == self.ws and not at_ws and o not in self.open:
                self._new(o, t)
        self._resident_at_ws = at_ws
        self._prev_t, self._prev_obs = t, obs

    def _censor(self, o: str, t: float, e: dict) -> None:
        iv = self.open[o]
        mv = iv.pop("_move", None) or {"t": e.get("t", t)}
        t_move = float(mv["t"])
        self._close(o, "robot_censored", t_move, confirmed=bool(iv["continuous"]),
                    resident_present=self._resident_at_ws, evidence=e["type"], t_observed_away=t)

    def end_episode(self, t_end: float, last_obs: dict | None = None) -> None:
        last = last_obs or self._prev_obs or {"objects": {}}
        for o in list(self.open):
            iv = self.open[o]
            if iv.get("_move") is not None:      # MOVE after the last observation: not observed -> unresolved
                self._close(o, "unresolved_unobserved", t_end, evidence="robot MOVE not followed by an observation")
            elif last["objects"].get(o) == self.ws and iv.get("unobserved_since") is None:
                # tau > (last confirming observation - start): measured to the last observation, T recorded
                self._close(o, "admin_censored_T", float(iv["obs_times"][-1]), confirmed=bool(iv["continuous"]),
                            T=t_end)
            else:
                self._close(o, "unresolved_unobserved", t_end, last_seen_on_ws=iv["obs_times"][-1])

    # ------------------------------------------------------------------ outputs
    def records(self) -> list[dict]:
        return [{k: v for k, v in iv.items() if not k.startswith("_")} for iv in self.closed]

    def summary(self) -> dict:
        by = {}
        for iv in self.closed:
            k = iv["kind"] + ("" if iv["kind"] != "robot_censored" else
                              ("[confirmed]" if iv.get("confirmed") else "[unconfirmed]"))
            by.setdefault(iv["obj"], {}).setdefault(k, 0)
            by[iv["obj"]][k] += 1
        return {"version": LEDGER_VERSION, "household_id": self.hid, "n_closed": len(self.closed),
                "n_open": len(self.open), "by_object": by}


def ledger_from_history(history, workspace: str = "WORKTOP", workspace_zone: str = "DESK", t_end: float | None = None):
    """Replay one finished episode's PublicHistory into a fresh ledger, in the live loop's order: for entry k the
    ledger receives the robot_move events attached after entry k-1 (they carry entry k-1's time), then the events
    derived from observation k. Post-MOVE observations (obs tag "post_move", same time as the MOVE) receive the
    robot_move of the same time."""
    led = IntervalLedger(history.ids["household_id"], workspace, workspace_zone)
    led.begin_episode(history.ids["episode_id"])
    evs = list(history.events)
    seen = [False] * len(evs)
    for en in history.entries:
        t, pmo = en["t"], en["obs"].get("tag") == "post_move"
        cur = []
        for i, e in enumerate(evs):
            if seen[i]:
                continue
            if (e["type"] == "robot_move" and (e["t"] < t or (pmo and e["t"] <= t))) or \
                    (e["type"] != "robot_move" and e["t"] <= t and not (pmo and e["t"] < t)):
                cur.append(e)
                seen[i] = True
        led.ingest(cur, en["obs"])
    led.end_episode(t_end if t_end is not None else history.entries[-1]["t"])
    return led
