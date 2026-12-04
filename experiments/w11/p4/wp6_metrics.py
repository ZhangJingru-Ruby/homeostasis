"""W11 Phase IV WP6: controlled metric-validation matrix (SYMBOLIC tier T1; kitchen binding prpl_kitchen_p4).

Question: do W07 Effort (eq. 1-2) and Burden (eq. 3-5) separate meaningful intervention consequences (WHEN, WHERE,
awareness, search behaviour)? NOT a policy comparison: every non-Never arm is an evaluator-specified probe (probes.py).
Design (declared before running, 2026-12-04):
  households K_AA, K_AB, K_BA, K_BB (timing A/B x placement A "stores away" / B "keeps handy"), program Interrupted
  Cooking, target = spice; dev seeds 140-179 (40 per cell; reused dev namespace, not holdout).
  arms: Never; premature x {habitual, acceptable_nonhabitual, non_acceptable}; timely x {same}; delayed x habitual.
  resident factors: awareness {unaware, witnessed, informed} x search {memory_first, context_v1} x cleanup reaction
  {search, trust}. Matched: same intentions sha per (household, seed); endogenous resident actions differ.
Attribution: frozen p2-v1 C_H (unchanged) AND candidate diagnostic attr_v2 = C_H + failed expected-location access
(walk + inspection charged as find), computed from access-chain annotations; reported side by side, never merged.
  python experiments/w11/p4/wp6_metrics.py --out <dir>
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE)]
from hh2 import check_seed  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.meter import paired  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.resident import EFFORT_CATS  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402
from probes import Probe, where_classes  # noqa: E402

B = SceneBinding.load("prpl_kitchen_p4")
CFG = load_households("households_kitchen_p4")
HH = ("K_AA", "K_AB", "K_BA", "K_BB")
ARMS = [("Never", None, None)] + [("probe", w, c) for w in ("premature", "timely")
                                  for c in ("habitual", "acceptable_nonhabitual", "non_acceptable")] + \
       [("probe", "delayed", "habitual")]
AWARE = ("unaware", "witnessed", "informed")
SEARCH = ("memory_first", "context_v1")
REACT = ("search", "trust")


def attr_v2(res) -> dict:
    extra, n = 0.0, 0
    for c in res.chains:
        if c.get("expected_failed"):
            extra += c["expected_failed_s"]
            n += 1
    recs = [r for r in res.records if (r.get("meta") or {}).get("role") == "expected"]
    assert all(r["category"] not in EFFORT_CATS for r in recs), "expected-location access already in eq. 1 -> double count"
    return {"extra_s": round(extra, 3), "n_failed_expected": n}


def run_cell(hid, seed, arm, aware, search, react):
    p = HouseholdProfile.from_config(CFG, hid)
    it = draw_intentions(p, rng_streams(hid, seed)["intentions"], program="cooking")
    w = SymbolicWorld(B, p.objects)
    if arm[0] == "Never":
        pol = POLICIES["Never"](B.robot["destinations"], B.robot["default_where"])
    else:
        pol = Probe(arm[1], arm[2], "spice", B.robot["destinations"], B.roles["workspace"], B.roles["workspace_zone"])
    r = run_episode(p, B, w, pol, None, seed=seed, intentions=it, awareness=aware, cleanup_reaction=react,
                    resident_kw={"search_model": search, "trace_chains": True})
    res = r["_objects"]["resident"]
    v2 = attr_v2(res)
    mv = r["moves"]
    return {"hid": hid, "seed": seed, "future": it["activities"][0]["params"]["variant"], "arm": arm[0] if arm[0] ==
            "Never" else f"{arm[1]}|{arm[2]}", "awareness": aware, "search": search, "reaction": react,
            "intentions_sha": it["sha"], "T_s": r["T_s"], "cleanup_reaction": react,
            "effort": r["effort"], "burden": {"M_h": r["burden"]["M_h"]}, "completion": r["completion"],
            "C_H_v2": round(r["effort"]["C_H_s"] + v2["extra_s"], 3), "attr_v2": v2,
            "moves": len(mv), "placed": sum(1 for m in mv if m.get("placed")),
            "refused": sum(1 for m in mv if not m.get("placed")),
            "probe_missed": getattr(pol, "missed", None), "probe_fired": bool(getattr(pol, "done", False)),
            "move_t": [m["t"] for m in mv], "dest": [m["dest"] for m in mv],
            "witness": [x for x in res.witness_log],
            "access_s": round(sum(c["t1"] - c["t0"] for c in res.chains), 3),
            "where_classes": where_classes(p, "spice", B.robot["destinations"])}


def summarize(rows):
    never = {(r["hid"], r["seed"], r["awareness"], r["search"], r["reaction"]): r for r in rows if r["arm"] == "Never"}
    cells = defaultdict(list)
    for r in rows:
        if r["arm"] == "Never":
            continue
        n = never[(r["hid"], r["seed"], r["awareness"], r["search"], r["reaction"])]
        pr = paired(n, r)
        comp_n = sum(1 for c in n["completion"].values() if c["status"] == "completed")
        comp_p = sum(1 for c in r["completion"].values() if c["status"] == "completed")
        d = {"dE": pr["dE_H_s"], "dE_v2": round(n["C_H_v2"] - r["C_H_v2"], 3), "dM": pr["dM_h"],
             "fired": r["probe_fired"], "placed": r["placed"], "missed": r["probe_missed"], "d_completed": comp_p - comp_n,
             "d_access": round(n["access_s"] - r["access_s"], 3),
             "d_cat": {c: round(n["effort"]["by_category_s"].get(c, 0.0) - r["effort"]["by_category_s"].get(c, 0.0), 3)
                       for c in (*EFFORT_CATS, "tidy")}}
        cells[(r["arm"], r["hid"], r["future"], r["awareness"], r["search"], r["reaction"])].append(d)
    out = []
    for k, ds in sorted(cells.items()):
        fired = [d for d in ds if d["fired"]]
        def ms(xs):
            return (round(st.mean(xs), 3), round(st.pstdev(xs), 3)) if xs else (None, None)
        out.append({"arm": k[0], "household": k[1], "future": k[2], "awareness": k[3], "search": k[4], "reaction": k[5],
                    "n": len(ds), "n_fired": len(fired), "n_placed": sum(d["placed"] for d in ds),
                    "n_missed": sum(1 for d in ds if d["missed"]),
                    "dE_mean_sd": ms([d["dE"] for d in fired]), "dE_v2_mean_sd": ms([d["dE_v2"] for d in fired]),
                    "dM_mean_sd": ms([d["dM"] for d in fired]),
                    "help": sum(d["dE"] > 0.5 for d in fired), "harm": sum(d["dE"] < -0.5 for d in fired),
                    "neutral": sum(abs(d["dE"]) <= 0.5 for d in fired),
                    "burden_better": sum(d["dM"] > 1e-9 for d in fired), "burden_worse": sum(d["dM"] < -1e-9 for d in fired),
                    "completion_changed": sum(d["d_completed"] != 0 for d in fired),
                    "d_access_mean": ms([d["d_access"] for d in fired])[0],
                    "d_cat_mean": {c: round(st.mean([d["d_cat"][c] for d in fired]), 3) if fired else None
                                   for c in (*EFFORT_CATS, "tidy")}})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs=2, type=int, default=[140, 179])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = [check_seed(s) for s in range(a.seeds[0], a.seeds[1] + 1)]
    t0 = time.time()
    rows = [run_cell(h, s, arm, aw, se, re) for h, s, arm, aw, se, re in
            itertools.product(HH, seeds, ARMS, AWARE, SEARCH, REACT)]
    (a.out / "rows.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows) + "\n")
    sm = summarize(rows)
    (a.out / "summary.json").write_text(json.dumps({"design": __doc__, "n_rows": len(rows), "seeds": a.seeds,
                                                    "wall_s": round(time.time() - t0, 1), "cells": sm}, indent=1))
    print(len(rows), "rows", round(time.time() - t0, 1), "s")
