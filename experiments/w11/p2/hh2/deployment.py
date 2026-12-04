"""Longitudinal household deployment — protocol `dep-v1` (W11 Phase IV WP5; restores the A4 / W06 7+7-day design).

Units (kept distinct in every record):
  activity instance  one ActivityProgram run (`<program>#k`) inside a session
  session (day)      one household-clock interval [0, session_s] with its own exogenous day schedule; resident memory,
                     object arrangement and robot experience CARRY OVER to the next session
  deployment         observation_days + execution_days consecutive sessions of ONE household (one world object); S0 is
                     set ONCE before day 0 (declared public); never reset between sessions
  reset episode      hh2.episode.run_episode default (S0 every episode) -- kept for regression / matched experiments
Phases: observation days -> the robot's policy runs but every MOVE is BLOCKED by a guard and recorded (WAIT-only; no
privileged demonstrations); execution days -> WAIT / MOVE. Both phases: same observer (partial, budgeted), same epoch.
Carried state: world (arrangement), resident memory + zone (+ memory provenance log), robot HouseholdBelief (reference
accumulator), IntervalLedger, FeedbackEvidence, the robot's last observation (the next session's first observation is
differenced against it). NOT carried (declared): unfinished activity commitments (an activity incomplete at session end
is recorded as such; its objects stay where they are). Sessions end idle: after the measured horizon the resident
finishes its in-progress agenda (an unmeasured end-of-day tail, reported per day), so nothing is carried while HELD.
Exogenous intentions per (household, deployment seed, day): drawn from a day-specific stream derived from the
deployment seed (SeedSequence), identical across robot policies (matched).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from . import check_seed
from . import scenarios  # noqa: F401  (registers cooking_seq = make_room + Interrupted Cooking)
from .episode import run_episode
from .profile import draw_intentions, rng_streams


def day_seed(seed: int, day: int) -> int:
    v = int(np.random.SeedSequence([int(seed), int(day), 31]).generate_state(1)[0])
    return v + 2 ** 31 if 1000 <= v < 1100 else v           # never lands in the reserved evaluation partition


# cooking runs as cooking_seq (P3 WP5 candidate: make room on the worktop first) because in a continuous deployment the
# worktop can hold leftovers from earlier days; tea makes room itself.
DEFAULT_DAY = [{"program": "tea", "window_s": [0.0, 900.0]},
               {"program": "cooking", "run_as": "cooking_seq", "window_s": [3600.0, 4500.0]}]


def draw_day(profile, seed: int, day: int, schedule: list[dict]) -> dict:
    """Day schedule: each slot draws its program's intentions from the day stream; onset = window start + U(window)."""
    rng = rng_streams(profile.hid, day_seed(seed, day))["intentions"]
    acts = []
    for k, slot in enumerate(schedule):
        it = draw_intentions(profile, rng, program=slot["program"])
        a = dict(it["activities"][0])
        lo, hi = slot["window_s"]
        a["onset_s"] = round(float(lo + rng.uniform(0.0, hi - lo)), 3)
        a["program"] = slot.get("run_as", slot["program"])
        a["id"] = f"{a['program']}#d{day}.{k + 1}"
        acts.append(a)
    acts.sort(key=lambda a: a["onset_s"])
    it = {"household": profile.hid, "activities": acts, "forced": True, "day": day}
    it["sha"] = hashlib.sha256(json.dumps(it, sort_keys=True).encode()).hexdigest()[:16]
    return it


class Deployment:
    def __init__(self, profile, binding, world, policy_factory, observer_factory, observation_days: int = 7,
                 execution_days: int = 7, session_s: float = 4 * 3600.0, schedule: list[dict] | None = None,
                 belief=None, ledger=None, fb_model=None, fb_evidence=None, resident_kw: dict | None = None,
                 awareness: str = "unaware", cleanup_reaction: str = "search") -> None:
        self.p, self.b, self.w = profile, binding, world
        self.policy_factory, self.observer_factory = policy_factory, observer_factory
        self.obs_days, self.exe_days, self.session_s = int(observation_days), int(execution_days), float(session_s)
        self.schedule = schedule or DEFAULT_DAY
        self.belief, self.ledger, self.fb_model, self.fb_evidence = belief, ledger, fb_model, fb_evidence
        self.resident_kw, self.awareness, self.cleanup_reaction = dict(resident_kw or {}), awareness, cleanup_reaction
        self.memory, self.zone, self.prev_obs = None, None, None
        self.days: list[dict] = []
        self.protocol = {"version": "dep-v1", "observation_days": self.obs_days, "execution_days": self.exe_days,
                         "session_s": self.session_s, "epoch_s": profile.robot_epoch_s, "schedule": self.schedule,
                         "reset": "S0 once before day 0; no reset between sessions"}

    def phase(self, day: int) -> str:
        return "observation" if day < self.obs_days else "execution"

    def run(self, seed: int, out=None) -> list[dict]:
        check_seed(seed)
        prof = self.p
        prof.horizon_s = self.session_s
        for day in range(self.obs_days + self.exe_days):
            ph = self.phase(day)
            it = draw_day(prof, seed, day, self.schedule)
            guard = (lambda t, a: "observation_phase: MOVE prohibited") if ph == "observation" else None
            rkw = dict(self.resident_kw)
            if self.memory is not None:
                rkw.update(memory=self.memory, zone=self.zone)
            before = self.w.snapshot() if day > 0 else {o: pl for o, (pl, _) in self.p.reset.items()}
            r = run_episode(prof, self.b, self.w, self.policy_factory(), self.belief, seed=seed, episode_id=day,
                            observer=self.observer_factory(), intentions=it, awareness=self.awareness,
                            cleanup_reaction=self.cleanup_reaction, ledger=self.ledger, resident_kw=rkw,
                            setup_world=(day == 0), feedback=self.fb_model, fb_evidence=self.fb_evidence,
                            move_guard=guard, stream_seed=day_seed(seed, day), prev_obs=self.prev_obs,
                            out=(out / f"{prof.hid}_d{day:02d}") if out else None)
            res, hist = r["_objects"]["resident"], r["_objects"]["history"]
            # end-of-day tail (declared): the household finishes what it was doing after the measured horizon (no
            # robot epochs, not in the meter); guarantees sessions end idle (no object left HELD across sessions)
            n_rec = len(res.records)
            res.advance_to(float("inf"))
            tail = res.records[n_rec:]
            putdown = []
            for o in list(res.holding):     # guard (declared, counted): nothing is carried across sessions while HELD
                dest = prof.theta(o)[0]
                q = dest if self.w.free_slot(dest) else next((x for x in self.b.placements if self.w.free_slot(x)), None)
                if q is None:
                    raise RuntimeError(f"no free slot anywhere for {o} at the end of day {day}")
                self.w.resident_put(o, q, self.w.free_slot(q), res.t)
                res.holding.remove(o)
                res.memory[o] = q
                putdown.append({"obj": o, "to": q})
            self.memory, self.zone = dict(res.memory), res.zone
            self.prev_obs = hist.entries[-1]["obs"] if hist.entries else self.prev_obs
            row = {"day": day, "phase": ph, "seed": seed, "day_seed": day_seed(seed, day), "intentions_sha": it["sha"],
                   "activities": [a["id"] for a in it["activities"]], "completion": r["completion"],
                   "C_H_s": r["effort"]["C_H_s"], "by_category_s": r["effort"]["by_category_s"],
                   "M_h": r["burden"]["M_h"], "moves_attempted": len(r["moves"]),
                   "moves_placed": sum(1 for m in r["moves"] if m.get("placed")),
                   "blocked_moves": len((r.get("p4") or {}).get("blocked_moves", [])), "observations": len(hist.entries),
                   "feedback_delivered": ((r.get("p4") or {}).get("feedback") or {}).get("delivered", 0),
                   "arrangement_start": before, "arrangement_end": self.w.snapshot(),
                   "memory_end": dict(self.memory), "resident_zone_end": self.zone,
                   "belief_after": self.belief.summary() if self.belief is not None else None,
                   "holding_at_end": list(res.holding), "history_problems": r["history_problems"],
                   "tail_after_T": {"n_actions": len(tail), "s": round(sum(x["duration_s"] for x in tail), 3),
                                    "categories": sorted({x["category"] for x in tail})},
                   "end_of_day_putdown_guard": putdown,
                   "unfinished_at_T": [a for a, c in r["completion"].items() if c["status"].startswith("incomplete")],
                   "episode": {k: v for k, v in r.items() if k != "_objects"}}
            self.days.append(row)
        return self.days
