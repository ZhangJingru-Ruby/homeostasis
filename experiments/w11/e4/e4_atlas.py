"""E4 failure attribution by matched single-component replacement (no new rollouts; every pair shares intentions).
Replacements available in the W11 evidence:
  true commitment   E1 public policy run  vs  E1-E (privileged commitment) on the same held-out case
  true WHERE        E0 H2 (theta L3 != WHERE)  vs  H4 (theta L4 = WHERE), same actions (56/56)
  resident knows    E0 unaware  vs  witnessed / informed (same MOVE schedule for Immediate)
  clear view        E1 robust sg_human+occluder_desk  vs  sg_human (same policy, same case)
  verification      A6 no-glance  vs  glance
  idealized manip.  not needed: MOVE execution failures counted over every run set
  python experiments/w11/e4/e4_atlas.py --w11 <weeks/W11_.../experiments> --out <E4>
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import e0core  # noqa: E402,F401
from analyze import load_runs  # noqa: E402
from e0core.evaluator import pareto_vector  # noqa: E402


def af(s):
    return s["e0"]["a4"]["4"]["metrics"]["access_failures"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    X = a.w11
    res = {}
    # ---- execution outcomes over every run set
    sets = {"E0 v1": X / "E0/runs", "E0 v2 (H4)": X / "E0/runs_v2", "A5 Stage 3": X / "A5/integration/runs",
            "A6": X / "A6/runs", "E1 dev": X / "E1/runs_dev", "E1 held-out": X / "E1/runs_heldout",
            "E1 robust": X / "E1/runs_robust", "RECON in-loop": X / "RECON/loop_runs"}
    ex = {}
    for name, d in sets.items():
        if not d.exists():
            continue
        R = load_runs(d)
        mv = [m for s in R.values() for m in s["moves"]]
        ex[name] = {"runs": len(R), "moves": len(mv), "plan_completed": sum(m["completion"] == "plan_completed" for m in mv),
                    "full_move": sum(bool(m["full_move_strict"]) for m in mv),
                    "failures": Counter(m.get("outcome") for m in mv if not m["full_move_strict"])}
    res["execution"] = ex
    # ---- true commitment replacement on E1 held-out
    H = load_runs(X / "E1/runs_heldout") if (X / "E1/runs_heldout").exists() else {}
    byc = defaultdict(dict)
    for s in H.values():
        byc[s["case_id"]][s["policy"]] = s
    rows = Counter()
    fam = defaultdict(Counter)
    for cid, ps in byc.items():
        e = ps.get("E1-E1")
        for pol, s in ps.items():
            if pol in ("E1-E1", "Never") or af(s) == 0:
                continue
            rows["public runs with AF>0"] += 1
            rows["... of which E (true commitment) has AF 0"] += int(e is not None and af(e) == 0)
            fam[s["family"]][pol[3]] += 1
    res["true_commitment_E1_heldout"] = {"counts": dict(rows), "af_runs_by_family_and_condition": {f: dict(c) for f, c in fam.items()}}
    # ---- clear view (robust arm)
    Rb = load_runs(X / "E1/runs_robust") if (X / "E1/runs_robust").exists() else {}
    cv = defaultdict(lambda: Counter())
    for s in Rb.values():
        if s["observer_mode"].endswith("occluder_desk"):
            base = Rb.get(s["run_id"].replace("+occluder_desk", ""))
            if base:
                d = {k: pareto_vector(s["e0"])[k] - pareto_vector(base["e0"])[k] for k in ("access_failures", "mess_ticks", "search_inspections")}
                for k, v in d.items():
                    cv[s["policy"]][k] += v
                cv[s["policy"]]["pairs"] += 1
                cv[s["policy"]]["moves_changed"] += int([m["tick"] for m in s["moves"]] != [m["tick"] for m in base["moves"]])
    res["clear_view_robust"] = {p: dict(c) for p, c in cv.items()}
    # ---- references to already-computed replacements
    res["true_where"] = json.loads((X / "E2/e2_results.json").read_text())["c_embodied_wrong_where"] if (X / "E2/e2_results.json").exists() else None
    res["awareness"] = json.loads((X / "E3/e3_probe_deltas.json").read_text()) if (X / "E3/e3_probe_deltas.json").exists() else None
    res["verification_A6"] = json.loads((X / "A6/a6_results.json").read_text())["per_policy"] if (X / "A6/a6_results.json").exists() else None
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e4_atlas.json").write_text(json.dumps(res, indent=1, default=str))
    for k, v in ex.items():
        print("exec", k, {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()})
    print("true commitment", res["true_commitment_E1_heldout"])
    print("clear view", res["clear_view_robust"])


if __name__ == "__main__":
    main()
