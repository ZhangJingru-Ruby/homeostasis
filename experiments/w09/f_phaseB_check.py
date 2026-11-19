"""W09 final Phase B analysis: BASE vs GDR0 vs GDR3 under MC-v1 (reads run dirs only; writes --report json).

Checks (spec v1.1): (1) GDR0 plan sha == BASE plan sha per episode (GDR changes execution only); (2) pre-registered
per-cell predictions for the privileged dev cells (gap0 = g0 + dz + r; BASE clean iff 0 <= dz < 4.55, GDR0 iff
-0.45 <= dz <= 44.55, GDR3 iff -3.45 <= dz <= 41.55); (3) strict_clean / official / category counts per group.
Usage: f_phaseB_check.py --runs <dir with BASE/ GDR0/ GDR3/> --report <json> [--split dev|heldout]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ARMS = ("BASE", "GDR0", "GDR3")
WINDOW = {"BASE": (0.0, 4.55, True), "GDR0": (-0.45, 44.55, False), "GDR3": (-3.45, 41.55, False)}  # (lo, hi, hi_open)
DZ = {"ctrl": 0.0, "z+3": 3.0, "z+6": 6.0, "z+10": 10.0, "z+20": 20.0, "z-2": -2.0, "z-4": -4.0, "hx+3": 3.0,
      "hx-2": -2.0}


def load(runs: Path) -> dict:
    out = {}
    for arm in ARMS:
        for f in sorted((runs / arm).glob("*/result.json")):
            out[(arm, f.parent.name)] = json.loads(f.read_text())
    return out


def row_of(r: dict) -> dict:
    c = r.get("contract") or {}
    g = r.get("gdr") or {}
    cat = c.get("failure_category") or ("no_plan" if r.get("plan_found") is False else r.get("outcome"))
    return {"official": bool(r.get("success")), "strict": bool(c.get("strict_clean")), "cat": cat,
            "gap": (c.get("final") or {}).get("bottom_minus_board2_top_mm") if c.get("release_success") else None,
            "reverts": c.get("n_reverts_manip"), "gdr_triggered": bool(g.get("triggered")),
            "descent_mm": g.get("total_descent_mm"), "gdr_end": g.get("end"), "sha": r.get("plan_actions_sha256"),
            "steps": r.get("steps"), "plan_time_s": r.get("planning_time_s")}


def group_of(name: str) -> str:
    return re.sub(r"_seed\d+$", "", name).replace("_n0", "").replace("_n1", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    res = load(a.runs)
    rows = {k: row_of(v) for k, v in res.items()}
    groups: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for (arm, name), r in rows.items():
        groups[group_of(name)][arm].append((name, r))
    table, pred = {}, {"n": 0, "match": 0, "mismatch": []}
    for g in sorted(groups):
        table[g] = {}
        for arm in ARMS:
            rs = [r for _, r in groups[g][arm]]
            if not rs:
                continue
            table[g][arm] = {"n": len(rs), "strict": sum(r["strict"] for r in rs), "official": sum(r["official"] for r in rs),
                             "cats": dict(collections.Counter(r["cat"] for r in rs)),
                             "gaps": [r["gap"] for r in rs], "descent_mm": [r["descent_mm"] for r in rs]}
            if g in DZ:
                lo, hi, open_hi = WINDOW[arm]
                dz = DZ[g]
                want = lo <= dz < hi if open_hi else lo <= dz <= hi
                for name, r in groups[g][arm]:
                    if r["cat"] == "no_plan":
                        continue
                    pred["n"] += 1
                    if r["strict"] == want:
                        pred["match"] += 1
                    else:
                        pred["mismatch"].append({"arm": arm, "run": name, "pred": want, "got": r["cat"]})
    same_sha = {"n": 0, "equal": 0, "diff": []}
    for (arm, name), r in rows.items():
        if arm == "GDR0" and ("BASE", name) in rows:
            same_sha["n"] += 1
            if r["sha"] == rows[("BASE", name)]["sha"]:
                same_sha["equal"] += 1
            else:
                same_sha["diff"].append(name)
    totals = {arm: {"n": sum(1 for (a2, _) in rows if a2 == arm),
                    "strict": sum(r["strict"] for (a2, _), r in rows.items() if a2 == arm),
                    "official": sum(r["official"] for (a2, _), r in rows.items() if a2 == arm),
                    "no_plan": sum(r["cat"] == "no_plan" for (a2, _), r in rows.items() if a2 == arm),
                    "reverts_any": sum(bool(r["reverts"]) for (a2, _), r in rows.items() if a2 == arm),
                    "gdr_triggered": sum(r["gdr_triggered"] for (a2, _), r in rows.items() if a2 == arm)} for arm in ARMS}
    out = {"totals": totals, "table": table, "predictions": pred, "gdr0_plan_sha_equals_base": same_sha,
           "rows": {f"{a2}/{n}": r for (a2, n), r in rows.items()}}
    a.report.write_text(json.dumps(out, indent=1, default=str))
    print("totals", json.dumps(totals))
    print("GDR0 sha == BASE:", same_sha["equal"], "/", same_sha["n"], same_sha["diff"][:5])
    print("predictions", pred["match"], "/", pred["n"], pred["mismatch"][:6])
    for g, t in table.items():
        print(g.ljust(12), "  ".join(f"{arm} {v['strict']}/{v['n']} (off {v['official']}) {v['cats']}" for arm, v in t.items()))


if __name__ == "__main__":
    main()
