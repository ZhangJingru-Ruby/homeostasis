"""E1 evaluation cases `e1_eval_v1` (E0/eval_distribution_proposal.md). Held-out seeds 10-19 only.
Per (seed, family): durations drawn from U{lo..hi} with numpy default_rng([seed, family_index, 7]); u1 = u2 = 2 (E0);
env / planner seed = seed; household H0 (theta(cube1) = L4 = WHERE: the declared true-WHERE condition); Unaware.
Ranges = the E0 dev-grid ranges, fixed before any E0 outcome was seen (DESIGN §3), extended to every integer.
"""

from __future__ import annotations

import numpy as np

HELDOUT_SEEDS = tuple(range(10, 20))
FAMILIES = ("S-Finish", "S-Finish-linger", "S-Pause-visible", "S-Pause-away", "S-Away-Release")
RANGES = {"S-Finish": {"c": (1, 6)}, "S-Finish-linger": {"c": (2, 6), "l": (1, 3)},
          "S-Pause-visible": {"p": (1, 6), "c": (2, 4)}, "S-Pause-away": {"p": (1, 6), "c": (2, 4)},
          "S-Away-Release": {"s": (1, 3), "c": (2, 4)}}
ORDER = ("p", "s", "c", "l")


def draw_params(seed: int, family: str) -> dict:
    rng = np.random.default_rng([seed, FAMILIES.index(family), 7])
    r = RANGES[family]
    return {k: int(rng.integers(r[k][0], r[k][1] + 1)) for k in ORDER if k in r}


def heldout_cases(e0: dict, seeds=HELDOUT_SEEDS) -> list[dict]:
    from e0core.cases import case_name, make_case
    out = []
    for s in seeds:
        for f in FAMILIES:
            c = make_case(e0, "H0", case_name(f, draw_params(s, f)))
            c = dict(c, case_id=f"H0:e1s{s}:{c['case_id'].split(':', 1)[1]}", kind="grid", env_seed=s, e1_seed=s,
                     e1_eval="e1_eval_v1")
            out.append(c)
    return out


ONSET_SEEDS = tuple(range(20, 30))      # e1_eval_v2_onset: fresh held-out seeds (spec 2026-12-02_spec_e1-onset-control.md)
ONSET_RANGE = (0, 6)


def heldout_cases_onset(e0: dict, seeds=ONSET_SEEDS) -> list[dict]:
    """e1_eval_v1 with ONE change: the activity onset a0 ~ U{0..6} (resident idles AWAY before it)."""
    from e0core.cases import _activity, case_name
    u = int(e0["resident_e0"]["use_ticks"])
    out = []
    for s in seeds:
        for f in FAMILIES:
            params = draw_params(s, f)
            a0 = int(np.random.default_rng([s, FAMILIES.index(f), 11]).integers(ONSET_RANGE[0], ONSET_RANGE[1] + 1))
            act = _activity("cube1#1", f, params, u, a0)
            name = case_name(f, params)
            out.append({"case_id": f"H0:e1o{s}:{name}:a{a0}", "kind": "grid", "household": "H0", "family": f,
                        "params": params, "activities": [act], "intervention_start": 0,
                        "T": act["timeline"]["cleanup_put"] + 7, "env_seed": s, "object": "cube1", "e1_seed": s,
                        "onset": a0, "e1_eval": "e1_eval_v2_onset"})
    return out
