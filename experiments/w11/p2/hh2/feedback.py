"""Sparse resident-initiated feedback — candidate protocol `fb-v1` (W11 Phase IV WP4; NOT the historical protocol).

Recovered semantics [verified source: W05 `Problem Formulation for Homeostasis at Home.md` Appendix A]:
  CORRECTION  resident sees a released object outside theta(o), p_corr, at most once per out-of-place episode
  COMPLAINT   an access to o fails, p_comp
  GOOD_JOB    resident first sees o after a USEFUL robot move of o, p_good   <- "useful" is an evaluator label
  feedback is immediate. A4 (Oct 31) lists "optional sparse feedback" among public observations; no further detail
  was found [missing evidence]. fb-v1 keeps the triggers' spirit but conditions every opportunity ONLY on what the
  resident experiences (own memory, own preferences Theta_h, own unfinished activities, what they physically find or
  witness) -- never on evaluator correctness, robot policy internals or the meter.

fb-v1 opportunities (resident side, PRIVATE inputs; one message per opportunity at most):
  still_using   an expected-location access fails during a RESUME (the object was parked for this activity) and the
                resident finds it where they did not leave it                                   (WHEN content)
  leave_here    the resident WITNESSES a robot MOVE of an object an unfinished activity still needs (WHEN content)
  not_there     a non-resume access / cleanup finds the object where they did not leave it, outside their Theta
                (placement = where it was found)                                               (WHERE content, -)
  put_instead   same circumstance, expressed as the habitual place theta[0] (placement = theta[0]) (WHERE content, +)
                -- not_there vs put_instead is drawn 50/50 (feedback RNG)
  thanks        cleanup / access finds the object where they did not leave it, INSIDE their Theta, not needed
                (WHERE content for that destination only; does NOT certify WHEN)
Eligibility: each (object, kind) at most once per episode; optional budget per episode; probability per kind.
Delivery: at the next robot epoch after the opportunity (+ declared delay); typed public event `resident_feedback`.
Feedback time is NOT human effort (W07 eq. 1 unchanged); counts are reported separately. No feedback is not consent.
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np

KINDS = ("still_using", "leave_here", "not_there", "put_instead", "thanks")
MODES = {
    "none": {"p": {k: 0.0 for k in KINDS}, "budget": 0},
    "occasional": {"p": {"still_using": 0.5, "leave_here": 0.5, "not_there": 0.3, "put_instead": 0.3, "thanks": 0.2},
                   "budget": None},
    "budget1": {"p": {"still_using": 0.5, "leave_here": 0.5, "not_there": 0.3, "put_instead": 0.3, "thanks": 0.2},
                "budget": 1},
}


class FeedbackModel:
    """Resident-side generator (private). Reads only the Resident it is attached to and the physical MOVE it saw."""

    def __init__(self, mode: str = "occasional", delay_s: float = 0.0, p: dict | None = None,
                 budget: int | None = -1) -> None:
        cfg = MODES[mode]
        self.mode, self.delay_s = mode, float(delay_s)
        self.p = dict(cfg["p"], **(p or {}))
        self.budget = cfg["budget"] if budget == -1 else budget
        self.version = "fb-v1"

    def begin_episode(self, hid: str, seed: int, episode_id: int) -> None:
        h = int(hashlib.sha256(f"feedback|{hid}".encode()).hexdigest()[:8], 16)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), h, 11]))
        self.episode_id = episode_id
        self.used: set = set()
        self.outbox: list[dict] = []
        self.opportunities: list[dict] = []
        self.delivered: list[dict] = []
        self.n_sent = 0

    # ------------------------------------------------------------------ resident's own knowledge
    @staticmethod
    def _own_last_placement(res, obj):
        """Where the resident last put / saw `obj` by their OWN action (memory provenance), excluding HELD."""
        for m in reversed(res.mem_log):
            if m["obj"] == obj and m["source"] in ("own_action", "witnessed", "informed") and m["value"] not in (None, "HELD"):
                return m["value"]
        m0 = getattr(res, "memory_init", {}).get(obj)       # carried own belief at session start (WP5 continuity fix)
        return m0 if m0 not in (None, "HELD") else res.p.reset.get(obj, (None,))[0]

    def _offer(self, res, kind: str, obj: str, t: float, placement, about_move_t, why: str) -> None:
        opp = {"t": round(float(t), 3), "kind": kind, "obj": obj, "placement": placement, "why": why,
               "episode": self.episode_id}
        u = float(self.rng.random())                    # always drawn: delivery decisions do not shift other draws
        eligible = (obj, kind) not in self.used and (self.budget is None or self.n_sent < self.budget)
        opp["eligible"], opp["u"] = eligible, round(u, 4)
        opp["sent"] = bool(eligible and u < self.p.get(kind, 0.0))
        self.opportunities.append(opp)
        if opp["sent"]:
            self.used.add((obj, kind))
            self.n_sent += 1
            self.outbox.append({"t_said": round(float(t), 3), "t_deliver": round(float(t) + self.delay_s, 3),
                                "obj": obj, "says": kind, "placement": placement, "about_move_t": about_move_t,
                                "source": "resident_initiated", "basis": "explicit", "protocol": self.version})

    # ------------------------------------------------------------------ hooks called by the Resident
    def on_access(self, res, act, obj, ctx, out, looks, found) -> None:
        if not looks or looks[0]["outcome"].get("present") or found is None:
            return
        own = self._own_last_placement(res, obj)
        if found == own:
            return                                        # it is where I left it: my memory was wrong, not the robot
        if ctx == "RESUME":
            self._offer(res, "still_using", obj, res.t, None, None, f"resume access failed at {looks[0]['placement']}")
        elif res.p.acceptable(obj, found, res.context()):
            self._offer(res, "thanks", obj, res.t, found, None, "found elsewhere, but where I keep it")
        else:
            k = "not_there" if self.rng.random() < 0.5 else "put_instead"
            self._offer(res, k, obj, res.t, found if k == "not_there" else res.p.theta(obj, res.context())[0], None,
                        f"expected {looks[0]['placement']}, found {found}")

    def on_cleanup_found(self, res, act, obj, found_at, how) -> None:
        own = self._own_last_placement(res, obj)
        if found_at == own:
            return
        if res.p.acceptable(obj, found_at, res.context()):
            self._offer(res, "thanks", obj, res.t, found_at, None, "cleanup: already where I keep it")
        else:
            k = "not_there" if self.rng.random() < 0.5 else "put_instead"
            self._offer(res, k, obj, res.t, found_at if k == "not_there" else res.p.theta(obj, res.context())[0],
                        None, f"cleanup: found at {found_at}")

    def on_robot_move(self, res, report, t, witnessed: bool) -> None:
        if not witnessed:
            return
        o = report["target"]
        if res.needed(o):
            self._offer(res, "leave_here", o, t, report.get("source"), round(float(t), 3), "witnessed MOVE of an object I still need")

    # ------------------------------------------------------------------ delivery (episode loop)
    def deliver(self, t: float) -> list[dict]:
        out = [m for m in self.outbox if m["t_deliver"] <= t + 1e-9]
        self.outbox = [m for m in self.outbox if m["t_deliver"] > t + 1e-9]
        for m in out:
            m["t_delivered"] = round(float(t), 3)
            self.delivered.append(m)
        return out

    def summary(self) -> dict:
        return {"protocol": self.version, "mode": self.mode, "budget": self.budget, "p": self.p,
                "opportunities": dict(Counter(o["kind"] for o in self.opportunities)),
                "sent": dict(Counter(o["kind"] for o in self.opportunities if o["sent"])),
                "delivered": len(self.delivered), "undelivered_at_T": len(self.outbox),
                "opportunity_log": self.opportunities}


class FeedbackEvidence:
    """Robot-side REFERENCE representation of explicit feedback (testbed validation, NOT a learner). Reads typed public
    events only. Each message is a scoped record (this object, this message, linked to the robot's own latest MOVE of
    the object if any); counts are kept per (object, placement). Silence never updates anything."""

    def __init__(self, household_id: str) -> None:
        self.hid = household_id
        self.records: list[dict] = []
        self.where_pos: Counter = Counter()
        self.where_neg: Counter = Counter()
        self.when_hold: Counter = Counter()
        self.thanks: Counter = Counter()
        self._last_move: dict = {}

    def ingest(self, events: list[dict]) -> None:
        for e in events:
            if e["type"] == "robot_move" and e.get("completion") in ("abstract_success", "plan_completed"):
                self._last_move[e["obj"]] = {"t": e["t"], "to": e["to"], "from": e["from"]}
            if e["type"] != "resident_feedback":
                continue
            o, s, pl = e["obj"], e["says"], e.get("placement")
            mv = self._last_move.get(o)
            upd = None
            if s in ("still_using", "leave_here"):
                self.when_hold[o] += 1
                upd = f"when_hold[{o}] += 1 (object still in use at the linked MOVE)"
            elif s == "not_there" and pl:
                self.where_neg[(o, pl)] += 1
                upd = f"where_neg[{o},{pl}] += 1"
            elif s == "put_instead" and pl:
                self.where_pos[(o, pl)] += 1
                upd = f"where_pos[{o},{pl}] += 1"
            elif s == "thanks":
                dest = pl or (mv or {}).get("to")
                if dest:
                    self.thanks[(o, dest)] += 1
                    upd = f"thanks[{o},{dest}] += 1 (WHERE of that destination only; WHEN not certified)"
            self.records.append({"t": e["t"], "obj": o, "says": s, "placement": pl, "linked_move": mv, "update": upd,
                                 "scope": "single message; not a permanent preference"})

    def summary(self) -> dict:
        return {"n": len(self.records), "where_pos": {f"{k[0]}@{k[1]}": v for k, v in self.where_pos.items()},
                "where_neg": {f"{k[0]}@{k[1]}": v for k, v in self.where_neg.items()},
                "when_hold": dict(self.when_hold), "thanks": {f"{k[0]}@{k[1]}": v for k, v in self.thanks.items()}}
