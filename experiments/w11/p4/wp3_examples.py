"""W11 Phase IV WP3: matched examples of distinct failure mechanisms + effort-attribution audit (SYMBOLIC tier T1).

Each example = (Never, intervention) on the SAME intentions (sha) with the resident's actual endogenous actions; the
intervention is an evaluator-specified probe (probes.py), never a policy claim. For every arm the complete access chains
are written (expected location, inspections in order, found location, walk, per-role / per-category seconds) and C_H
under the frozen p2-v1 convention next to the candidate attr_v2 diagnostic (failed expected-location access -> find).
Two-session example (dep-v1, 2 execution days): a WHERE that is ACCEPTABLE to the household but not its habitual place
costs search effort at the next day's START access only under the context_v1 search hypothesis.
  python experiments/w11/p4/wp3_examples.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE)]
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.deployment import Deployment  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402
from probes import Probe  # noqa: E402
from wp6_metrics import B, CFG, attr_v2  # noqa: E402

KEEP = ("prim", "category", "obj", "placement", "zone_from", "zone_to", "t_start", "t_end", "duration_s", "distance_m",
        "success", "meta")


def arm(hid, seed, probe, aware, search, react):
    from hh2.episode import run_episode
    from hh2.profile import draw_intentions, rng_streams
    p = HouseholdProfile.from_config(CFG, hid)
    it = draw_intentions(p, rng_streams(hid, seed)["intentions"], program="cooking")
    w = SymbolicWorld(B, p.objects)
    pol = POLICIES["Never"](B.robot["destinations"], B.robot["default_where"]) if probe is None else \
        Probe(*probe, "spice", B.robot["destinations"], B.roles["workspace"], B.roles["workspace_zone"])
    r = run_episode(p, B, w, pol, None, seed=seed, intentions=it, awareness=aware, cleanup_reaction=react,
                    resident_kw={"search_model": search, "trace_chains": True})
    res = r["_objects"]["resident"]
    v2 = attr_v2(res)
    return {"arm": "Never" if probe is None else f"{probe[0]}|{probe[1]}", "future": it["activities"][0]["params"]["variant"],
            "intentions_sha": it["sha"], "C_H_p2v1": r["effort"]["C_H_s"], "C_H_attr_v2": round(r["effort"]["C_H_s"] +
            v2["extra_s"], 3), "by_category_s": r["effort"]["by_category_s"], "M_h": r["burden"]["M_h"],
            "completion": {k: v["status"] for k, v in r["completion"].items()},
            "moves": [{k: m.get(k) for k in ("t", "target", "dest", "placed")} for m in r["moves"]],
            "witness": res.witness_log, "chains": res.chains,
            "spice_actions": [{k: x.get(k) for k in KEEP} for x in res.records if x.get("obj") and "spice" in x["obj"]
                              or (x["prim"] == "navigate" and (x.get("meta") or {}).get("chain") is not None)],
            "memory_log_spice": [m for m in res.mem_log if m["obj"] == "spice"]}


EXAMPLES = [
    ("wrong_WHEN", "premature MOVE to the habitual (acceptable) place while the activity is suspended; resident resumes",
     "K_AA", ("premature", "habitual"), "unaware", "context_v1", "search", "future_A"),
    ("shared_knowledge", "timely MOVE to the habitual place after release; resident unaware -> verification search",
     "K_AA", ("timely", "habitual"), "unaware", "context_v1", "search", "future_A"),
    ("shared_knowledge_informed", "same MOVE, resident informed (diagnostic condition)",
     "K_AA", ("timely", "habitual"), "informed", "context_v1", "search", "future_A"),
    ("combined_WHEN_WHERE", "premature MOVE to a non-acceptable place",
     "K_AA", ("premature", "non_acceptable"), "unaware", "context_v1", "search", "future_A"),
    ("no_added_effort", "timely habitual MOVE, resident trusts it was put away (no search) -> no effort change",
     "K_AA", ("timely", "habitual"), "unaware", "context_v1", "trust", "future_A"),
    ("helpful_clear_avoided", "timely habitual MOVE before a step that needs the prep region clear",
     "K_BA", ("timely", "habitual"), "informed", "context_v1", "search", "future_B"),
    ("WHERE_burden_vs_effort", "timely MOVE to a non-acceptable place before the clearing step (informed)",
     "K_BA", ("timely", "non_acceptable"), "informed", "context_v1", "search", "future_B"),
]


def first_seed(hid, future, lo=140, hi=180):
    from hh2.profile import draw_intentions, rng_streams
    p = HouseholdProfile.from_config(CFG, hid)
    for s in range(lo, hi):
        if draw_intentions(p, rng_streams(hid, s)["intentions"], program="cooking")["activities"][0]["params"]["variant"] == future:
            return s
    raise RuntimeError("no seed")


def two_session(hid: str, search: str, move: bool, seed: int = 150) -> dict:
    """dep-v1, 0 observation + 2 execution days, informed resident; day 0: timely MOVE of the spice to the household's
    ACCEPTABLE NON-HABITUAL place (K_*B: SIDE_COUNTER; habitual COUNTER_RIGHT); day 1: Never. Same day schedule."""
    p = HouseholdProfile.from_config(CFG, hid)
    w = SymbolicWorld(B, p.objects)
    k = {"day": -1}

    def pf():
        k["day"] += 1
        if k["day"] == 0 and move:
            return Probe("timely", "acceptable_nonhabitual", "spice", B.robot["destinations"], B.roles["workspace"],
                         B.roles["workspace_zone"])
        return POLICIES["Never"](B.robot["destinations"], B.robot["default_where"])
    sm = search
    d = Deployment(p, B, w, pf, lambda: SymbolicObserver(B), observation_days=0, execution_days=2,
                   schedule=[{"program": "cooking", "window_s": [600.0, 900.0]}], awareness="informed",
                   belief=HouseholdBelief(hid, B.roles["workspace"], B.roles["workspace_zone"]),
                   resident_kw={"search_model": sm, "trace_chains": True})
    rows = d.run(seed)
    return {"search": search, "move_day0": move, "days": [{"day": r["day"], "C_H_s": r["C_H_s"], "by_category_s": r["by_category_s"],
                                        "M_h": r["M_h"], "moves": r["episode"]["moves"] and
                                        [{k2: m.get(k2) for k2 in ("t", "target", "dest", "placed")} for m in r["episode"]["moves"]],
                                        "arrangement_start": r["arrangement_start"], "memory_end": r["memory_end"]}
                                       for r in rows]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = {"examples": [], "two_session": {}}
    for name, desc, hid, probe, aware, search, react, fut in EXAMPLES:
        s = first_seed(hid, fut)
        never, iv = arm(hid, s, None, aware, search, react), arm(hid, s, probe, aware, search, react)
        assert never["intentions_sha"] == iv["intentions_sha"]
        out["examples"].append({"name": name, "description": desc, "household": hid, "seed": s, "awareness": aware,
                                "search": search, "reaction": react, "future": fut,
                                "dE_p2v1": round(never["C_H_p2v1"] - iv["C_H_p2v1"], 3),
                                "dE_attr_v2": round(never["C_H_attr_v2"] - iv["C_H_attr_v2"], 3),
                                "dM_h": round(never["M_h"] - iv["M_h"], 6), "never": never, "intervention": iv})
        print(name, hid, s, "dE", out["examples"][-1]["dE_p2v1"], "dE_v2", out["examples"][-1]["dE_attr_v2"],
              "dM", out["examples"][-1]["dM_h"])
    for hid in ("K_AB",):
        out["two_session"][hid] = {f"{sm}|{'MOVE' if mv else 'Never'}": two_session(hid, sm, mv)
                                   for sm in ("memory_first", "context_v1") for mv in (False, True)}
        for sm, v in out["two_session"][hid].items():
            print(hid, sm, [(d["day"], d["C_H_s"], d["by_category_s"].get("find", 0.0), d["arrangement_start"]["spice"])
                            for d in v["days"]])
    (a.out / "wp3_examples.json").write_text(json.dumps(out, indent=1, default=str))
