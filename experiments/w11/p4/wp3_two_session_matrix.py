"""W11 Phase IV WP3/WP6 audit repair: the two-session WHERE × search-hypothesis effect across seeds (was n = 1).
dep-v1, 0 observation + 2 execution days, one cooking per day; day 0: timely MOVE of the spice to the household's
ACCEPTABLE NON-HABITUAL destination (B households: SIDE_COUNTER; habitual COUNTER_RIGHT) vs Never; day 1: Never in both.
Households K_AB, K_BB × dev seeds 140-179 × search {memory_first, context_v1} × awareness {informed, unaware}; T1.
Reports the paired day-1 ΔE_H (the MOVE's next-day consequence) per cell: n, mean, sd, help/harm/neutral, and how often
the day-0 probe actually fired.
  python experiments/w11/p4/wp3_two_session_matrix.py --out <dir>
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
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
from wp6_metrics import B, CFG  # noqa: E402


def run(hid, seed, search, aware, move):
    p = HouseholdProfile.from_config(CFG, hid)
    k = {"day": -1, "fired": False}

    def pf():
        k["day"] += 1
        if k["day"] == 0 and move:
            pr = Probe("timely", "acceptable_nonhabitual", "spice", B.robot["destinations"], B.roles["workspace"],
                       B.roles["workspace_zone"])
            k["probe"] = pr
            return pr
        return POLICIES["Never"](B.robot["destinations"], B.robot["default_where"])
    d = Deployment(p, B, SymbolicWorld(B, p.objects), pf, lambda: SymbolicObserver(B), observation_days=0,
                   execution_days=2, schedule=[{"program": "cooking", "window_s": [600.0, 900.0]}], awareness=aware,
                   belief=HouseholdBelief(hid, B.roles["workspace"], B.roles["workspace_zone"]),
                   resident_kw={"search_model": search})
    rows = d.run(seed)
    fired = bool(getattr(k.get("probe"), "done", False))
    return rows, fired


def main(out: Path):
    res = []
    for hid, seed, search, aware in itertools.product(("K_AB", "K_BB"), range(140, 180), ("memory_first", "context_v1"),
                                                      ("informed", "unaware")):
        n, _ = run(hid, seed, search, aware, False)
        m, fired = run(hid, seed, search, aware, True)
        assert [x["intentions_sha"] for x in n] == [x["intentions_sha"] for x in m]
        res.append({"hid": hid, "seed": seed, "search": search, "awareness": aware, "fired": fired,
                    "dE_day0": round(n[0]["C_H_s"] - m[0]["C_H_s"], 3), "dE_day1": round(n[1]["C_H_s"] - m[1]["C_H_s"], 3),
                    "dM_day0": round(n[0]["M_h"] - m[0]["M_h"], 6), "dM_day1": round(n[1]["M_h"] - m[1]["M_h"], 6)})
    cells = {}
    for search, aware in itertools.product(("memory_first", "context_v1"), ("informed", "unaware")):
        v = [r for r in res if r["search"] == search and r["awareness"] == aware and r["fired"]]
        d1 = [r["dE_day1"] for r in v]
        cells[f"{search}|{aware}"] = {"n_fired": len(v), "n_total": sum(1 for r in res if r["search"] == search and
                                                                         r["awareness"] == aware),
                                      "dE_day1_mean": round(st.mean(d1), 2) if d1 else None,
                                      "dE_day1_sd": round(st.pstdev(d1), 2) if d1 else None,
                                      "help": sum(x > 0.5 for x in d1), "harm": sum(x < -0.5 for x in d1),
                                      "neutral": sum(abs(x) <= 0.5 for x in d1),
                                      "dE_day0_mean": round(st.mean(r["dE_day0"] for r in v), 2) if v else None,
                                      "dM_day1_mean": round(st.mean(r["dM_day1"] for r in v), 4) if v else None}
    (out / "two_session_matrix.json").write_text(json.dumps({"doc": __doc__, "cells": cells, "rows": res}, indent=1))
    for k_, c in cells.items():
        print(k_, c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    main(a.out)
