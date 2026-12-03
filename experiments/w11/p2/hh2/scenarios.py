"""W11 Phase III WP5 — CANDIDATE benchmark extension (not an approved benchmark): sequential activities sharing the
worktop. Additive: registers new programs in activity.PROGRAMS; the frozen programs, draw_intentions and the W07 meter
are unchanged (eq. 1-5; habitual tidy stays out of C_H).

Mechanisms (GO §7.1): A delayed / omitted habitual self-cleanup (the household's EXISTING cleanup_prob and
cleanup_delay_min, unchanged) + B sequential activities sharing one limited preparation surface + C objects left by an
earlier activity obstruct later necessary work.
Physical requirement (one sentence): a later task needs free space on the worktop for its own objects; if leftovers
fill it, the resident must first take leftovers away to their place, and that time is CLEAR effort (task-required),
not tidy (habitual). The robot sees only the worktop state; it never learns the second activity in advance.

Programs:
  cooking_seq   make_room(2 worktop slots for spice + bowl) then the unchanged Interrupted Cooking program.
Exogenous intentions (draw_sequence_intentions; separate RNG stream so P2 draws are untouched): activity 1 = reading
(variant from the household's own reading probabilities), activity 2 = cooking_seq (future from the household's own
future_A_prob) with onset = onset1 + U(gap_min) minutes; cleanup decisions per activity from the household's own
cleanup_prob / cleanup_delay_min. Frequencies DECLARED here before any run: gap_min = [25, 45].
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .activity import PROGRAMS, cooking
from .profile import _u

GAP_MIN = (25.0, 45.0)


def free_slots(world, placement: str) -> list[str]:
    from .binding import footprint, rect_overlap
    p = world.b.placements[placement]
    occ = world.resting_footprints(placement)
    return [s for s, xy in p.slots.items() if not any(rect_overlap(footprint(xy, world.b.half), f) > 0
                                                      for f in occ.values())]


def make_room(r, act: str, n_needed: int):
    """Resident at the workspace: while fewer than n_needed slots are free, take one leftover (resting there, not held,
    not required by any unfinished activity) to its acceptable placement theta[0] (category clear)."""
    WS, WZ = r.b.roles["workspace"], r.b.roles["workspace_zone"]
    yield from r.go(WZ, "activity", act)
    cleared = []
    for _ in range(6):
        if len(free_slots(r.w, WS)) >= n_needed:
            break
        left = [o for o in sorted(r.w.objects) if r.w.placement_of(o) == WS and o not in r.holding
                and not r.needed(o)]
        if not left:
            break
        o = left[0]
        t = yield from r.take(o, WS, "clear", act)
        if not t.get("ok"):
            break
        dest = r.p.theta(o, r.context())[0]
        yield from r.go(r.b.placement_zone(dest), "clear", act)
        yield from r.put(o, dest, "clear", act)
        yield from r.go(WZ, "clear", act)
        cleared.append(o)
    r._event(act, "step", "make room: " + (",".join(cleared) or "worktop already has space"))
    return {"cleared": cleared}


def cooking_seq(r, act: str, v: dict):
    r._event(act, "start", "make room on the worktop")
    yield from make_room(r, act, 2)
    yield from cooking(r, act, v)


PROGRAMS.setdefault("cooking_seq", cooking_seq)


def draw_sequence_intentions(p, seed: int, gap_min=GAP_MIN) -> dict:
    tm = p.timing
    h = int(hashlib.sha256(p.hid.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), h, 0x5E0]))      # WP5-only stream
    on1 = _u(rng, tm["onset_min"])
    r_int, r_mug, r_res = rng.random(), rng.random(), rng.random()
    variant = ("finish" if r_int >= tm["interrupt_prob"] else "mug" if r_mug < tm["mug_prob"] else
               "pause_resume" if r_res < tm["resume_prob"] else "pause_abandon")
    rd = {"variant": variant, "read1_s": _u(rng, tm["read_min"]), "read2_s": _u(rng, tm["read_min"]),
          "pause_s": _u(rng, tm["pause_min"])}
    fut = "A" if rng.random() < tm["future_A_prob"] else "B"
    ck = {"variant": f"future_{fut}", "cook1_s": _u(rng, tm["cook1_min"]), "away_s": _u(rng, tm["cook_away_min"]),
          "cook2_s": _u(rng, tm["cook2_min"])}
    on2 = on1 + float(rng.uniform(*gap_min)) * 60.0
    cl = [{"do": bool(rng.random() < tm["cleanup_prob"]), "delay_s": round(_u(rng, tm["cleanup_delay_min"]), 3)}
          for _ in range(2)]
    rnd = lambda d: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items()}  # noqa: E731
    acts = [{"id": "reading#1", "program": "reading", "onset_s": round(on1, 3), "params": rnd(rd), "cleanup": cl[0]},
            {"id": "cooking_seq#2", "program": "cooking_seq", "onset_s": round(on2, 3), "params": rnd(ck),
             "cleanup": cl[1]}]
    it = {"household": p.hid, "activities": acts, "forced": False, "scenario": "seq_reading_then_cooking_v1"}
    it["sha"] = hashlib.sha256(json.dumps(it, sort_keys=True).encode()).hexdigest()[:16]
    return it
