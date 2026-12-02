"""E1 robust arm (spec: weak / noisy human cue): C2, C4, D2, D4 x {sg_human, sg_human+occluder_desk} on the held-out
cases, compared with the same policies' held-out vf runs (identical intentions). Also: sg_human vs vf human values on the
same world state on held-out env seeds 10-19 (detector never calibrated there: A5 used seeds 200-219).
  python experiments/w11/e1/robust_analyze.py --e1 <E1>
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e0"))
import e0core  # noqa: E402,F401
from analyze import load_runs  # noqa: E402
from e0core.evaluator import pareto_vector  # noqa: E402

POLS = ("E1-C2", "E1-C4", "E1-D2", "E1-D4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", type=Path, required=True)
    a = ap.parse_args()
    R, H = load_runs(a.e1 / "runs_robust"), load_runs(a.e1 / "runs_heldout")
    tot, same, fam = defaultdict(Counter), Counter(), defaultdict(Counter)
    for s in list(R.values()) + [h for h in H.values() if h["policy"] in POLS]:
        mode = "vf" if s["observer_mode"] == "visibility_filtered" else s["observer_mode"]
        key = f"{s['policy']}|{mode}"
        v = pareto_vector(s["e0"])
        for k in ("access_failures", "mess_ticks", "search_inspections"):
            tot[key][k] += v[k]
        tot[key]["moves"] += len(s["moves"])
        tot[key]["n"] += 1
        if mode != "vf":
            base = H[s["run_id"].rsplit("|", 1)[0]]
            same[key] += [m["tick"] for m in s["moves"]] == [m["tick"] for m in base["moves"]]
            fam[key][s["family"]] += v["access_failures"] - pareto_vector(base["e0"])["access_failures"]
    agree = Counter()
    for s in R.values():
        if s["observer_mode"] != "sg_human":
            continue
        for line in Path(s["_dir"], "observations.jsonl").read_text().splitlines():
            o = json.loads(line)
            if o["tag"] != "obs":
                continue
            vh = o["_diag"]["sg_human"]["vf_human_for_eval_only"]
            for z, val in o["human"].items():
                agree[(val == vh[z], z, vh[z], val)] += 1
    res = {"totals": {k: dict(v) for k, v in sorted(tot.items())}, "same_move_ticks_as_vf": dict(same),
           "delta_AF_vs_vf_by_family": {k: dict(v) for k, v in fam.items()},
           "sg_vs_vf_human_heldout_env": {"agree": sum(v for k, v in agree.items() if k[0]),
                                          "disagree": sum(v for k, v in agree.items() if not k[0]),
                                          "disagreements": {f"{z}:{x}->{y}": v for (ok, z, x, y), v in agree.items() if not ok}}}
    (a.e1 / "results_heldout").mkdir(exist_ok=True)
    (a.e1 / "results_heldout" / "robust_results.json").write_text(json.dumps(res, indent=1))
    for k, v in res["totals"].items():
        print(k, v)
    print("same moves as vf", res["same_move_ticks_as_vf"])
    print("dAF by family", res["delta_AF_vs_vf_by_family"])
    print("human agreement (held-out env)", res["sg_vs_vf_human_heldout_env"])


if __name__ == "__main__":
    main()
