"""A6 analysis: stale-belief decisions, glances, cancels, harness-blocked stale executions; budget cost vs full obs.
  python experiments/w11/a6/analyze_a6.py --runs <A6>/runs --e1dev <E1>/runs_dev --out <A6>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import e0core  # noqa: E402,F401
from analyze import load_runs  # noqa: E402
from e0core.evaluator import PARETO_KEYS, pareto_vector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--e1dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = load_runs(a.runs)
    E = load_runs(a.e1dev)
    per = defaultdict(Counter)
    vec = defaultdict(lambda: Counter())
    cases_with_cancel = defaultdict(list)
    for s in R.values():
        pol = s["policy"]
        c = per[pol]
        c["runs"] += 1
        for r in s["a6_log"]:
            c["move_decisions"] += 1
            c[f"belief_{r['belief_status']}"] += 1
            c["glances"] += r["glance"]
            c[f"decision_{r['decision']}"] += 1
            if r.get("harness_prevented_stale_execution"):
                c["harness_blocked_stale_execution"] += 1
            if r["decision"] == "cancel":
                cases_with_cancel[pol].append((s["case_id"].split(":", 1)[1], r["tick"], r.get("reason")))
        c["moves_executed"] += len(s["moves"])
        c["full_move_ok"] += sum(bool(m["full_move_strict"]) for m in s["moves"])
        c["history_problems"] += bool(s["history_problems"])
        c["robot_side_writes"] += s["state_writes"]["robot_side_writes"]
        for k, v in pareto_vector(s["e0"]).items():
            vec[pol][k] += v
    for k in (2, 3):
        for s in E.values():
            if s["policy"] == f"E1-C{k}":
                for kk, v in pareto_vector(s["e0"]).items():
                    vec[f"full-obs E1-C{k}"][kk] += v
                per[f"full-obs E1-C{k}"]["runs"] += 1
                per[f"full-obs E1-C{k}"]["moves_executed"] += len(s["moves"])
    res = {"per_policy": {p: dict(c) for p, c in sorted(per.items())}, "effort_totals": {p: dict(v) for p, v in sorted(vec.items())},
           "cancel_cases": {p: v for p, v in cases_with_cancel.items()}}
    (a.out / "a6_results.json").write_text(json.dumps(res, indent=1))
    for p, c in sorted(per.items()):
        print(p, dict(c))
    for p, v in sorted(vec.items()):
        print("  totals", p, {k: v[k] for k in PARETO_KEYS})
    for p, v in cases_with_cancel.items():
        print("cancels", p, v[:12])


if __name__ == "__main__":
    main()
