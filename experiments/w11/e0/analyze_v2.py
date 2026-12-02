"""E0 v2 (e0_dev_v2) H4 initialization-swap analysis. Predeclared in sessions/2026-12-02_spec_e0-completion-h4.md:
H2~H4 Never public histories identical for ticks 0..5, first divergence at tick 6 (observation-phase cleanup put-back).
Reads v1 runs (E0/runs, H0/H2/H3) and v2 runs (E0/runs_v2, H4); v1 results are not rerun.
  E0_CONFIG=e0_dev_v2 python experiments/w11/e0/analyze_v2.py --e0dir <E0>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401
from analyze import hist_of, load_runs, sig, t_info, t_matched  # noqa: E402
from e0core.config import load_e0  # noqa: E402
from e0core.evaluator import pareto_vector  # noqa: E402

PRED_DIV_H2_H4 = 6


def first_div(a: list, b: list) -> int:
    for t in range(min(len(a), len(b))):
        if sig(a[t]) != sig(b[t]):
            return t
    return min(len(a), len(b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0dir", type=Path, required=True)
    a = ap.parse_args()
    assert os.environ.get("E0_CONFIG") == "e0_dev_v2", "run with E0_CONFIG=e0_dev_v2"
    e0 = load_e0()
    v1, v2 = load_runs(a.e0dir / "runs"), load_runs(a.e0dir / "runs_v2")
    allr = v1 | v2
    names = list(e0["subset8"]["cases"])
    never = {rid: s for rid, s in allr.items() if s["policy"] == "Never" and s["awareness"] == "unaware"}
    pairs = []
    for n in names:
        h = {hh: hist_of(never[f"{hh}:{n}|Never|unaware"]) for hh in ("H2", "H3", "H4")}
        pairs.append({"case": n, "div_H2_H4": first_div(h["H2"], h["H4"]), "div_H3_H4": first_div(h["H3"], h["H4"]),
                      "div_H2_H3": first_div(h["H2"], h["H3"]),
                      "H3_H4_identical_full_history": first_div(h["H3"], h["H4"]) == min(len(h["H3"]), len(h["H4"]))})
    ok = all(p["div_H2_H4"] == PRED_DIV_H2_H4 for p in pairs)
    # first public observation of each household (tick 0 entry): which placements are visible
    first_obs = {hh: json.loads(sig(hist_of(never[f"{hh}:{names[0]}|Never|unaware"])[0])) for hh in ("H2", "H3", "H4")}
    hh = e0["households"]
    # offline T1 estimators of theta(cube1) at intervention_start (abstract WHERE; never executed)
    rows = []
    for rid, s in never.items():
        if s["case_kind"] != "grid":
            continue
        h = hist_of(s)
        seen = [e["objects"]["cube1"]["detected"] for e in h[: s["intervention_start"]]]
        last = next((p for p in reversed(seen) if p in ("L2", "L3", "L4")), None)
        rows.append({"household": s["household"], "theta": hh[s["household"]]["theta"]["cube1"],
                     "remember_initial": hh[s["household"]]["initial"]["cube1"], "last_observed": last, "fixed_L4": "L4"})

    def acc(key, H):
        rs = [r for r in rows if r["household"] == H and r[key] is not None]
        return round(sum(r[key] == r["theta"] for r in rs) / len(rs), 3) if rs else None

    est = {k: {H: acc(k, H) for H in ("H0", "H2", "H3", "H4")} for k in ("remember_initial", "last_observed", "fixed_L4")}
    # contender outcomes, H2 vs H4 (same initial state, different theta): descriptive only
    outc = {}
    for n in names:
        for pol in ("Never", "Immediate", "History-v0"):
            for aw in ("unaware", "witnessed", "informed"):
                ra, rb = allr.get(f"H2:{n}|{pol}|{aw}"), allr.get(f"H4:{n}|{pol}|{aw}")
                if ra and rb:
                    outc[f"{n}|{pol}|{aw}"] = {"H2": {"a4_G4": ra["e0"]["a4"]["4"]["metrics"], "effort": pareto_vector(ra["e0"])},
                                               "H4": {"a4_G4": rb["e0"]["a4"]["4"]["metrics"], "effort": pareto_vector(rb["e0"])},
                                               "move_ticks_equal": [m["tick"] for m in ra["moves"]] == [m["tick"] for m in rb["moves"]]}
    res = {"version": e0["version"], "predicted_div_H2_H4": PRED_DIV_H2_H4, "all_as_predicted": ok, "pairs": pairs,
           "first_public_entry": first_obs,
           "theta_estimators_T1_offline": est,
           "note": "remember_initial uses the DECLARED initial state (A4 x0 analogue); any function of the initial state "
                   "is correct on exactly one of H2/H4 because they share it and differ in theta",
           "T-matched_v2": t_matched(v2), "T-info_v2": {k: v for k, v in t_info(v2).items() if k != "static_tests"},
           "contender_outcomes_H2_vs_H4": outc}
    out = a.e0dir / "tests_v2"
    out.mkdir(exist_ok=True)
    (out / "T-H4-swap.json").write_text(json.dumps(res, indent=1, default=str))
    print("all H2~H4 divergences as predicted:", ok)
    for p in pairs:
        print(p)
    print("estimators", est)
    print("T-matched v2", res["T-matched_v2"]["mismatched_cases"], "T-info v2 problems",
          len(res["T-info_v2"]["runs_with_problems"]), "writes", res["T-info_v2"]["robot_side_writes"])
    print("move ticks equal H2 vs H4:", sum(v["move_ticks_equal"] for v in outc.values()), "/", len(outc))


if __name__ == "__main__":
    main()
