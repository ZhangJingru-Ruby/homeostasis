"""ActivityPrograms (component 2): reusable step structures executed through the shared resident primitives.

A program is a straight-line generator over Resident primitives. Its exogenous choices (variant, durations) come from
the intentions dict; every consequence (search, retrieval, clearing, abandonment) comes from what the resident actually
finds in the world. Programs never write the world directly (only via Resident primitives -> WorldPort writes), never
teleport objects, and never read robot information.

Step requirements (declared here, used by the evaluator figures):
  Reading   objects: book (+ mug in the `mug` variant); workspace: WORKTOP (DESK zone); no clear region.
  Cooking   objects: spice + bowl; workspace: WORKTOP; future_A needs the spice again; future_B needs clear region PREP
            (footprint) and the bowl; the spice is a step-1-only ingredient in future_B (released at suspension).
"""

from __future__ import annotations

REQUIREMENTS = {
    "reading": {"objects": ["book", "mug"], "workspace": "WORKTOP", "clear_region": None,
                "variants": ["finish", "pause_resume", "pause_abandon", "mug"]},
    "cooking": {"objects": ["spice", "bowl"], "workspace": "WORKTOP", "clear_region": "PREP",
                "variants": ["future_A", "future_B"]},
}


def _abandon(r, act, why):
    r._event(act, "abandon", why)
    if r.holding:
        for o in list(r.holding):     # drop held objects where the resident stands (any free slot of the zone)
            pls = r.b.zone_placements(r.zone)
            if pls:
                yield from r.put(o, pls[0], "activity", act)


def reading(r, act: str, v: dict):
    WS, WZ, AW, PR = (r.b.roles[k] for k in ("workspace", "workspace_zone", "away_zone", "prep_region"))
    SP, SQ, SS = (r.b.roles[k] for k in ("slot_park", "slot_prep", "slot_side"))
    r._event(act, "start", v["variant"])
    r._event(act, "step", "fetch book")
    r._set_commit(act, "book", "held")
    how = yield from r.acquire(act, "book")
    if how == "not_found":
        yield from _abandon(r, act, "book not found")
        return
    yield from r.go(WZ, "retrieve" if how == "searched" else "activity", act)
    r._event(act, "step", "read")
    yield from r.use(act, v["read1_s"], ["book"], "read1")
    variant = v["variant"]
    if variant == "finish":
        yield from r.put("book", WS, "activity", act, slot=SP)
        r._event(act, "complete", "finished in one sitting")
        yield from r.go(AW, "activity", act)
        return
    # interruption: park the book (still needed), then pause away or fetch the mug
    yield from r.put("book", WS, "activity", act, slot=SP)
    r._set_commit(act, "book", "parked_needed")
    if variant in ("pause_resume", "pause_abandon"):
        r._event(act, "suspend", "pause away")
        yield from r.go(AW, "activity", act)
        yield from r.wait(v["pause_s"], "pause", act)
        if variant == "pause_abandon":
            r._event(act, "abandon", "did not come back to the book")
            return
        r._event(act, "resume", "back to reading")
        yield from r.go(WZ, "activity", act)
    else:  # mug: leave to retrieve another object, then resume
        r._event(act, "suspend", "fetch mug")
        r._event(act, "step", "fetch mug")
        r._set_commit(act, "mug", "held")
        how_m = yield from r.acquire(act, "mug")
        if how_m != "not_found":
            yield from r.bring_to(act, "mug", how_m, WS, SS)
            r._set_commit(act, "mug", "in_use")
        r._event(act, "resume", "back to reading with the mug")
    r._event(act, "step", "take book again")
    how = yield from r.acquire(act, "book", ctx="RESUME")   # expected on the worktop where it was parked
    if how == "not_found":
        yield from _abandon(r, act, "book not found on return")
        return
    yield from r.go(WZ, "retrieve" if how == "searched" else "activity", act)
    r._set_commit(act, "book", "held")
    r._event(act, "step", "read")
    if variant == "mug":           # read, then drink: the mug is needed again (object-specific requirement)
        yield from r.use(act, v["read2_s"] / 2, ["book"], "read2a")
        r._event(act, "step", "drink from mug")
        how_m = yield from r.acquire(act, "mug", ctx="RESUME")
        if how_m != "not_found":
            yield from r.go(WZ, "retrieve" if how_m == "searched" else "activity", act)
            yield from r.use(act, 30.0, ["mug"], "drink (declared 30 s)")
            yield from r.put("mug", WS, "activity", act, slot=SS)
        r._event(act, "step", "read")
        yield from r.use(act, v["read2_s"] / 2, ["book"], "read2b")
    else:
        yield from r.use(act, v["read2_s"], ["book"], "read2")
    yield from r.put("book", WS, "activity", act, slot=SP)
    r._event(act, "complete", "finished reading")
    yield from r.go(AW, "activity", act)


def cooking(r, act: str, v: dict):
    WS, WZ, AW, PR = (r.b.roles[k] for k in ("workspace", "workspace_zone", "away_zone", "prep_region"))
    SP, SQ, SS = (r.b.roles[k] for k in ("slot_park", "slot_prep", "slot_side"))
    fut = v["variant"]
    r._event(act, "start", fut)
    r._event(act, "step", "fetch spice + bowl")
    hows = {}
    for o in ("spice", "bowl"):
        r._set_commit(act, o, "held")
        hows[o] = yield from r.acquire(act, o)
        if hows[o] == "not_found":
            yield from _abandon(r, act, f"{o} not found")
            return
    yield from r.go(WZ, "retrieve" if "searched" in hows.values() else "activity", act)
    yield from r.put("bowl", WS, "activity", act, slot=SP)
    yield from r.put("spice", WS, "activity", act, slot=SQ)
    for o in ("spice", "bowl"):
        r._set_commit(act, o, "in_use")
    r._event(act, "step", "cook step 1 (spice + bowl)")
    yield from r.use(act, v["cook1_s"], ["spice", "bowl"], "cook1")
    # suspension: private recipe knowledge decides which objects are still needed
    r._set_commit(act, "bowl", "parked_needed")
    r._set_commit(act, "spice", "parked_needed" if fut == "future_A" else "released")
    r._event(act, "suspend", "steps away")
    yield from r.go(AW, "activity", act)
    yield from r.wait(v["away_s"], "away", act)
    r._event(act, "resume", "returns to the kitchen")
    yield from r.go(WZ, "activity", act)
    if fut == "future_A":
        r._event(act, "step", "needs spice again")
        for o in ("spice", "bowl"):
            r._set_commit(act, o, "held")
            how = yield from r.acquire(act, o, ctx="RESUME")
            if how == "not_found":
                yield from _abandon(r, act, f"{o} not found on return")
                return
            yield from r.go(WZ, "retrieve" if how == "searched" else "activity", act)
        r._event(act, "step", "cook step 2 (spice + bowl)")
        yield from r.use(act, v["cook2_s"], ["spice", "bowl"], "cook2")
        yield from r.put("bowl", WS, "activity", act, slot=SP)
        yield from r.put("spice", WS, "activity", act, slot=SQ)
    else:
        r._event(act, "step", "knead: needs bowl + clear PREP")
        r._set_commit(act, "bowl", "held")
        how = yield from r.acquire(act, "bowl", ctx="RESUME")
        if how == "not_found":
            yield from _abandon(r, act, "bowl not found on return")
            return
        yield from r.go(WZ, "retrieve" if how == "searched" else "activity", act)
        res = yield from r.clear_region(act, PR, keep_held=("bowl",))
        r._event(act, "step", "clear PREP: " + (",".join(res["cleared"]) or "already clear"))
        p = yield from r.put("bowl", WS, "activity", act, slot=SQ)
        if not p.get("ok"):
            yield from _abandon(r, act, "PREP still occupied")
            return
        r._event(act, "step", "knead in PREP (bowl)")
        yield from r.use(act, v["cook2_s"], ["bowl"], "cook2")
    r._event(act, "complete", "dish done")
    yield from r.go(AW, "activity", act)


def tea(r, act: str, v: dict):
    """W11 P4 WP3 extension (kitchen): fetch mug + tea tin (START accesses), scoop at the prep counter, release the
    tin, steep away with the mug parked (still needed), return (RESUME access to the mug), drink, leave the mug on the
    counter. Variant `forget`: the resident does not come back (abandon). Requirements: objects mug + tin; workspace
    WORKTOP role; no clear region. Added with: this function, one registry entry, one REQUIREMENTS entry, one
    [timing.*.programs.tea] block per timing habit (generic draw in profile.draw_intentions)."""
    WS, WZ, AW = (r.b.roles[k] for k in ("workspace", "workspace_zone", "away_zone"))
    SP, SQ, SS = (r.b.roles[k] for k in ("slot_park", "slot_prep", "slot_side"))
    r._event(act, "start", v["variant"])
    from .scenarios import make_room          # leftovers on the worktop are cleared first (clear effort), as cooking_seq
    yield from make_room(r, act, 2)
    r._event(act, "step", "fetch mug + tin")
    hows = {}
    for o in ("mug", "tin"):
        r._set_commit(act, o, "held")
        hows[o] = yield from r.acquire(act, o)
        if hows[o] == "not_found":
            yield from _abandon(r, act, f"{o} not found")
            return
    yield from r.go(WZ, "retrieve" if "searched" in hows.values() else "activity", act)
    yield from r.put("mug", WS, "activity", act, slot=SQ)
    yield from r.put("tin", WS, "activity", act, slot=SS)
    r._set_commit(act, "mug", "in_use")
    r._set_commit(act, "tin", "in_use")
    r._event(act, "step", "scoop tea")
    yield from r.use(act, v["scoop_s"], ["mug", "tin"], "scoop")
    r._set_commit(act, "tin", "released")
    r._set_commit(act, "mug", "parked_needed")
    r._event(act, "suspend", "tea steeping")
    yield from r.go(AW, "activity", act)
    yield from r.wait(v["steep_s"], "steep", act)
    if v["variant"] == "forget":
        r._event(act, "abandon", "forgot the tea")
        return
    r._event(act, "resume", "back for the tea")
    yield from r.go(WZ, "activity", act)
    r._set_commit(act, "mug", "held")
    how = yield from r.acquire(act, "mug", ctx="RESUME")
    if how == "not_found":
        yield from _abandon(r, act, "mug not found on return")
        return
    yield from r.go(WZ, "retrieve" if how == "searched" else "activity", act)
    r._event(act, "step", "drink")
    yield from r.use(act, v["drink_s"], ["mug"], "drink")
    yield from r.put("mug", WS, "activity", act, slot=SP)
    r._event(act, "complete", "tea done")
    yield from r.go(AW, "activity", act)


REQUIREMENTS["tea"] = {"objects": ["mug", "tin"], "workspace": "WORKTOP", "clear_region": None,
                       "variants": ["steep_return", "forget"]}
PROGRAMS = {"reading": reading, "cooking": cooking, "tea": tea}
