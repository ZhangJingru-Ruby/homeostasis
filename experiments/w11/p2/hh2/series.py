"""EpisodeSeries (component 14): repeated experiences with the SAME household and a persistent robot memory.

Reset semantics: every episode starts from the household's shared public reset arrangement S0 (third-party reset),
resident at the start zone; robot memory (HouseholdBelief from the BeliefStore, keyed by household id) is NOT reset.
Each episode has its own seed -> independent exogenous variation (onsets, durations, variants, cleanup) drawn from the
household's stable timing habit. Household id and episode id are separate fields of every record.
"""

from __future__ import annotations

from pathlib import Path

from .episode import run_episode


def run_series(profile, binding, world_factory, policy_factory, store, seeds: list[int], out: Path | None = None,
               **kw) -> list[dict]:
    belief = store.get(profile.hid)
    rows = []
    for k, s in enumerate(seeds):
        pol = policy_factory()
        r = run_episode(profile, binding, world_factory(), pol, belief, seed=s, episode_id=k,
                        out=(out / f"{profile.hid}_e{k}_s{s}") if out else None, **kw)
        r["belief_after"] = belief.summary()
        rows.append(r)
    return rows
