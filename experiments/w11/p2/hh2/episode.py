"""One household episode (protocol p2-v1), environment-independent.

Loop per robot epoch t = 0, dt, 2dt, ... <= T:
  resident.advance_to(t)            resident primitives ending <= t take effect (world writes via the WorldPort)
  obs = observer.observe(t)         robot's own observation (tier-labelled)
  history.append(obs) -> events     typed public events
  belief.ingest(new events, obs)    persistent per-household memory (robot-side)
  a = policy.act(history, belief)   WAIT | MOVE(o, l)
  MOVE: world.robot_move -> report; resident awareness hook (physical co-location only)
The robot MOVE is atomic in household time (its simulated duration is recorded, not advanced). After the last epoch the
resident runs to T. All meter quantities use the same T for every policy (matched horizon).

Observation after a MOVE (contract corrected 2026-12-03, Phase III WP4): in protocol p2-v1 (default) the robot's next
observation is the NEXT epoch's (t + dt); there is no immediate post-MOVE observation (the earlier docstring said so,
the loop never did). `post_move_observation=True` adds one observation at the MOVE time right after the MOVE (tag
"post_move"), ingested by belief/ledger but not followed by a second policy decision; it changes the robot's information
budget and is labelled protocol "p2-v1+pmo". Optional `ledger` (hh2.intervals.IntervalLedger) is fed the same events
and observations as the belief; optional `horizon_audit=True` reports the resident action in progress at T (its
elapsed part is NOT in eq. 1 under p2-v1). Neither option changes any p2-v1 output field.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import PROTOCOL, check_seed
from .history import PublicHistory, SymbolicObserver
from .meter import BurdenRecorder, a4_analogue, burden, completion, effort, horizon_in_progress
from .profile import draw_intentions, rng_streams
from .resident import Resident, TimeModel


def search_rng(household: str, seed: int):
    """Separate seeded stream for the resident's stochastic fallback search (P4 WP3); the four p2-v1 streams are
    untouched."""
    import hashlib

    import numpy as np
    h = int(hashlib.sha256(f"search|{household}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([int(seed), h, 7]))


def run_episode(profile, binding, world, policy, belief, seed: int, episode_id: int = 0, observer=None,
                intentions: dict | None = None, awareness: str = "unaware", tm: TimeModel | None = None,
                out: Path | None = None, hooks: dict | None = None, cleanup_reaction: str = "search",
                ledger=None, post_move_observation: bool = False, horizon_audit: bool = False,
                resident_kw: dict | None = None, setup_world: bool = True, feedback=None, fb_evidence=None,
                move_guard=None, stream_seed: int | None = None, prev_obs: dict | None = None) -> dict:
    """P4 options (defaults = p2-v1 unchanged): resident_kw -> Resident (search_model, search_cfg, trace_chains,
    witness_rule, memory, zone); setup_world=False keeps the world as it is (continuous deployment, WP5); feedback =
    resident-side FeedbackModel (WP4; messages are delivered into PublicHistory at the next robot epoch); fb_evidence =
    robot-side reference accumulator fed the same public events; move_guard(t, action) -> None | reason blocks a MOVE
    (observation phase, WP5) and records it."""
    check_seed(seed)
    t_wall = time.time()
    hooks = hooks or {}
    streams = rng_streams(profile.hid, seed if stream_seed is None else stream_seed)   # stream_seed: WP5 day streams
    it = intentions or draw_intentions(profile, streams["intentions"])
    tm = tm or TimeModel.from_dict(profile.time_model)
    observer = observer or SymbolicObserver(binding)
    T, dt = profile.horizon_s, profile.robot_epoch_s
    if setup_world:
        world.setup({o: v for o, v in profile.reset.items() if o in world.objects}, t=0.0)
    rkw = dict(resident_kw or {})
    if rkw.get("search_cfg", {}).get("fallback") == "random" and "search_rng" not in rkw:
        rkw["search_rng"] = search_rng(profile.hid, seed if stream_seed is None else stream_seed)
    if feedback is not None:
        feedback.begin_episode(profile.hid, seed if stream_seed is None else stream_seed, episode_id)
        rkw["feedback"] = feedback
    res = Resident(profile, it, world, binding, tm, awareness, rng=streams["resident_outcomes"],
                   cleanup_reaction=cleanup_reaction, **rkw)
    world.set_resident_zone(res.zone, 0.0)
    rec = BurdenRecorder(profile, world, res)
    res.listeners = [rec.snap]
    rec.snap(0.0)
    if hasattr(policy, "resident"):     # privileged oracle only
        policy.resident, policy.profile = res, profile
    hist = PublicHistory(binding, profile.hid, episode_id, prev_obs=prev_obs)
    if hooks.get("created"):
        hooks["created"](res, rec, hist)
    if belief is not None:
        belief.begin_episode(episode_id)
    if ledger is not None:
        ledger.begin_episode(episode_id)
    moves, decisions, n_ev, blocked = [], [], 0, []
    t = 0.0
    while t <= T + 1e-9:
        res.advance_to(t)
        rec.snap(t)
        if feedback is not None:
            for msg in feedback.deliver(t):
                hist.append_feedback(msg)
        obs = observer.observe(t, world, res.zone)
        hist.append_observation(obs)
        new = hist.events[n_ev:]
        n_ev = len(hist.events)
        if belief is not None:
            belief.ingest(new, obs)
        if ledger is not None:
            ledger.ingest(new, obs)
        if fb_evidence is not None:
            fb_evidence.ingest(new)
        a = policy.act(hist, belief)
        if move_guard is not None and a["action"] == "MOVE":
            why = move_guard(t, a)
            if why:
                blocked.append({"t": t, "blocked": {k: a.get(k) for k in ("target", "dest", "why")}, "reason": why})
                a = {"action": "WAIT", "why": f"blocked: {why}"}
        decisions.append({"t": t, **{k: a.get(k) for k in ("action", "target", "dest", "why")}})
        if hooks.get("decision"):
            hooks["decision"](t, obs, a)
        if a["action"] == "MOVE":
            rep = world.robot_move(a["target"], a["dest"], t,
                                   **({"frame": hooks["move_frame"]} if hooks.get("move_frame") else {}))
            rep["policy_why"] = a.get("why")
            moves.append(rep)
            res.on_robot_move(rep, t)
            rec.snap(t)
            hist.attach_robot(a, rep)
            if hooks.get("after_move"):
                hooks["after_move"](t, rep)
            if post_move_observation:
                obs = observer.observe(t, world, res.zone, tag="post_move")
                hist.append_observation(obs)
                new = hist.events[n_ev:]
                n_ev = len(hist.events)
                if belief is not None:
                    belief.ingest(new, obs)
                if ledger is not None:
                    ledger.ingest(new, obs)
        else:
            hist.attach_robot(a)
        if hooks.get("after_epoch"):
            hooks["after_epoch"](t, res, obs, a)
        t += dt
    res.advance_to(T)
    rec.snap(T)
    if belief is not None:
        belief.end_episode(T)
    if ledger is not None:
        ledger.end_episode(T)
    b = burden(rec, T)
    out_d = {"protocol": PROTOCOL, "household_id": profile.hid, "episode_id": int(episode_id), "seed": int(seed),
             "policy": policy.name, "policy_tier": policy.tier, "awareness": awareness,
             "cleanup_reaction": cleanup_reaction, "world_tier": world.tier,
             "observer_tier": observer.tier, "T_s": T, "epoch_s": dt, "intentions_sha": it["sha"],
             "intentions": it,                                   # private: evaluator output only
             "time_model": tm.__dict__, "effort": effort(res.records, T), "burden": {k: v for k, v in b.items()
                                                                                     if k != "segments"},
             "completion": completion(res), "a4_analogue": a4_analogue(rec, b, res, moves, T), "moves": moves,
             "history_problems": hist.validate(), "wall_s": round(time.time() - t_wall, 3)}
    if post_move_observation:
        out_d["protocol"] = PROTOCOL + "+pmo"
    if ledger is not None:
        out_d["intervals"] = {"summary": ledger.summary(), "records": ledger.records()}
    if horizon_audit:
        out_d["horizon"] = horizon_in_progress(res, T)
    if resident_kw or feedback is not None or not setup_world or move_guard is not None:
        out_d["p4"] = {"resident_kw": {k: v for k, v in (resident_kw or {}).items() if k not in ("memory", "zone")},
                       "setup_world": setup_world, "blocked_moves": blocked,
                       "feedback": feedback.summary() if feedback is not None else None}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(out_d, indent=1, default=str))
        (out / "resident_actions.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in res.records) + "\n")
        (out / "resident_events.json").write_text(json.dumps({"events": res.events, "commit_log": res.commit_log,
                                                              "zone_track": res.zone_track}, default=str))
        (out / "burden_segments.json").write_text(json.dumps(b["segments"]))
        (out / "history.jsonl").write_text(hist.to_jsonl())
        (out / "public_events.json").write_text(json.dumps(hist.events, default=str))
        (out / "decisions.json").write_text(json.dumps(decisions, default=str))
        (out / "world_changes.json").write_text(json.dumps(world.change_log, default=str))
    out_d["_objects"] = {"resident": res, "history": hist, "recorder": rec, "decisions": decisions}
    return out_d
