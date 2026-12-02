"""G0 regression: W09 S1 check A1 restricted to the dev split (seeds 0-2, all P3 arms).

Same per-episode criteria as experiments/w09/s1_check.py::a1 (outcome, plan_actions_sha256, steps,
planner_patch.patched_sha256 equal; R2/R2f scene.json max abs diff <= 1e-9 vs the cached scene),
compared against the frozen W09 reference <W09>/experiments/P3/dev/runs_v2.

  python experiments/w11/g0/regression_check.py --runs <G0>/regression/pre/runs --out <G0>/regression/pre/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "w09"))
from s1_check import ARMS, load, max_abs_diff  # noqa: E402

W09_P3_DEV = Path(__file__).resolve().parents[5] / "weeks/W09_2026-11-23_perception-integration/experiments/P3/dev"


def check(runs: Path, ref_root: Path = W09_P3_DEV) -> dict:
    rows = []
    for s in (0, 1, 2):
        for arm in ARMS:
            r = load(runs / f"seed{s}_{arm}" / "result.json")
            q = load(ref_root / "runs_v2" / f"seed{s}_{arm}" / "result.json")
            row = {"seed": s, "arm": arm, "present": r is not None, "ref_outcome": q["outcome"],
                   "ref_sha": q.get("plan_actions_sha256")}
            if r is not None:
                row.update(outcome=r["outcome"] == q["outcome"],
                           sha=r.get("plan_actions_sha256") == q.get("plan_actions_sha256"),
                           steps=r.get("steps") == q.get("steps"),
                           patch=(r.get("planner_patch") or {}).get("patched_sha256")
                           == (q.get("planner_patch") or {}).get("patched_sha256"))
                if arm in ("R2", "R2f"):
                    cached = ref_root / "data" / f"seed{s}" / ("scene.json" if arm == "R2" else "scene_v10.json")
                    row["scene_max_abs_diff"] = max_abs_diff(load(runs / f"seed{s}_{arm}" / "scene.json"), load(cached))
            row["pass"] = row["present"] and all(row.get(k, True) for k in ("outcome", "sha", "steps", "patch")) \
                and row.get("scene_max_abs_diff", 0.0) <= 1e-9
            rows.append(row)
    return {"reference": str(ref_root / "runs_v2"), "n": len(rows), "n_pass": sum(r["pass"] for r in rows),
            "byte_identical": all(r["pass"] for r in rows), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = check(a.runs)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    print("regression", res["n_pass"], "/", res["n"], "byte_identical", res["byte_identical"])
    for r in res["rows"]:
        if not r["pass"]:
            print("  FAIL", r)


if __name__ == "__main__":
    main()
