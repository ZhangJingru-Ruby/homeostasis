"""E3 intervention consequences from matched E0 probes (MoveAt(k) vs Never, identical intentions).
Per probe: delta of every effort / A4 component vs the matched Never run, grouped by (hidden commitment at k, awareness,
family). Also: does the resident still walk to clean up (task trips, self-cleanup ticks) after a helpful-looking MOVE?
  python experiments/w11/e3/e3_consequences.py --e0 <E0> --out <E3>
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import e0core  # noqa: E402,F401
from analyze import commitment, load_runs, rows_of  # noqa: E402
from e0core.evaluator import PARETO_KEYS, pareto_class, pareto_vector  # noqa: E402

KEYS = list(PARETO_KEYS) + ["corrective_relocations", "cleanup_skipped_believed_tidy", "zone_transitions"]


def vec(s):
    v = dict(pareto_vector(s["e0"]))
    ep = s["e0"]["effort"]["episode"]
    for k in ("corrective_relocations", "cleanup_skipped_believed_tidy", "zone_transitions"):
        v[k] = int(ep[k])
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = load_runs(a.e0 / "runs")
    never = {s["case_id"]: s for s in R.values() if s["policy"] == "Never" and s["awareness"] == "unaware"}
    groups = defaultdict(list)
    for s in R.values():
        if s["policy"] != "MoveAt":
            continue
        n = never[s["case_id"]]
        com = commitment(rows_of(n)[s["probe_k"]])
        fam = s["family"]
        resumes = fam in ("S-Pause-visible", "S-Pause-away")
        tag = "PARKED, will resume" if com == "PARKED" and resumes else ("PARKED, silently released later" if com == "PARKED"
                                                                         else "RELEASED")
        vs, vn = vec(s), vec(n)
        d = {k: vs[k] - vn[k] for k in KEYS}
        groups[(tag, s["awareness"])].append({"case": s["case_id"], "k": s["probe_k"], "family": fam, "delta": d,
                                              "class": pareto_class(pareto_vector(s["e0"]), pareto_vector(n["e0"]))})
    out = {}
    for (tag, aw), xs in sorted(groups.items()):
        cls = defaultdict(int)
        for x in xs:
            cls[x["class"]] += 1
        out[f"{tag}|{aw}"] = {"n_probes": len(xs), "classes": dict(cls),
                              "mean_delta": {k: round(float(np.mean([x["delta"][k] for x in xs])), 3) for k in KEYS},
                              "min_delta": {k: int(min(x["delta"][k] for x in xs)) for k in KEYS},
                              "max_delta": {k: int(max(x["delta"][k] for x in xs)) for k in KEYS},
                              "families": sorted({x["family"] for x in xs})}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e3_probe_deltas.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v["n_probes"], v["classes"])
        print("   mean", {kk: vv for kk, vv in v["mean_delta"].items() if vv})


if __name__ == "__main__":
    main()
