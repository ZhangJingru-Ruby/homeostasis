"""A6 matrix: budgeted one-pose observation + BeliefDwell(k) with / without pre-execution glance (resumable).
  python experiments/w11/a6/run_a6.py --out <A6>/runs [--jobs 4] [--dry]
Cases: the 31 H0 E0 dev-grid cases (env seed 0). k in {2, 3}. glance in {on, off}. Unaware. Tier: vf (one pose / tick).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
sys.path.insert(0, str(HERE))
KS = (2, 3)


def dirname(run_id: str) -> str:
    return run_id.replace(":", "_").replace("|", "__")


def job(item: dict) -> dict:
    import e0core  # noqa: F401
    from e0core.runner import run_case
    from tracker import BeliefDwell, make_glance_hook
    from sched_observer import GLANCE_POSE_FOR
    out = Path(item["out"]) / dirname(item["run_id"])
    try:
        k, g = item["k"], item["glance"]
        r = run_case(item["case"], f"BeliefDwell{k}{'' if g else '-noglance'}", "unaware", out, mode="vf_sched",
                     policy_factory=lambda w, cf: BeliefDwell(w, k),
                     pre_move_hook=make_glance_hook(GLANCE_POSE_FOR["DESK_FLOOR"], g))
        return {"run_id": item["run_id"], "moves": len(r["moves"]), "a6": len(r["a6_log"])}
    except BaseException as e:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        err = {"run_id": item["run_id"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        (out / "error.json").write_text(json.dumps(err, indent=1))
        return err


def main() -> None:
    import e0core  # noqa: F401
    from e0core.cases import all_cases
    from e0core.config import load_e0
    from e0core.runner import run_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    items = []
    for c in [c for c in all_cases(load_e0()) if c["household"] == "H0"]:
        for k in KS:
            for g in (True, False):
                pol = f"BeliefDwell{k}{'' if g else '-noglance'}"
                items.append({"case": c, "k": k, "glance": g, "run_id": run_id(c, pol, "unaware", None, "vf_sched")})
    todo = [i for i in items if not (a.out / dirname(i["run_id"]) / "summary.json").exists()]
    print(f"[a6] {len(items)} items, {len(todo)} to run", flush=True)
    if a.dry or not todo:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for i in todo:
        i["out"] = str(a.out)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.jobs, len(todo)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, todo):
            print(r["run_id"], "ERROR " + r["error"] if "error" in r else f"moves={r['moves']} a6={r['a6']}", flush=True)
    print(f"[a6] wall {round(time.time() - t0, 1)} s")


if __name__ == "__main__":
    main()
