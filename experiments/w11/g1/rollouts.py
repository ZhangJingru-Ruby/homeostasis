"""G1 T9 rollouts: matched WAIT/MOVE counterfactuals in ONE persistent env per rollout (fresh process per rollout).

  --pilot   (S-Pause-away, Immediate, seed 0)
  --matrix  3 scenarios x {Never, Immediate, History-v0} x seeds 0-2, observer = visibility_filtered (27)
  --diag    privileged observer, History-v0, seed 0 x 3 scenarios (3)
Seed-0 rollouts save robot-camera frames; (S-Pause-away|S-Finish, Immediate, 0) also save the end-to-end GIF.
  python experiments/w11/g1/rollouts.py --out <G1>/rollouts --matrix --diag
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import household  # noqa: E402,F401

GIF_RUNS = {("S-Pause-away", "Immediate", 0), ("S-Finish", "Immediate", 0)}


def job(item: dict) -> dict:
    from household.scene import load_config
    from household.scheduler import run_rollout
    cfg = load_config(item.get("config", "g1_v1"))
    sc, po, sd, mode = item["scenario"], item["policy"], item["seed"], item["mode"]
    name = f"{sc}_{po}_s{sd}" + ("" if mode == "visibility_filtered" else f"_{mode}")
    out = Path(item["out"]) / name
    try:
        r = run_rollout(cfg, sc, po, sd, mode, out, save_frames=(sd == 0), gif=(sc, po, sd) in GIF_RUNS
                        and mode == "visibility_filtered")
        r["name"] = name
        return r
    except BaseException as e:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        err = {"name": name, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        (out / "error.json").write_text(json.dumps(err, indent=1))
        return err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    from household.resident.behavior import SCENARIOS
    items = []
    if a.pilot:
        items.append({"scenario": "S-Pause-away", "policy": "Immediate", "seed": 0, "mode": "visibility_filtered"})
    if a.matrix:
        items += [{"scenario": s, "policy": p, "seed": d, "mode": "visibility_filtered"}
                  for s in SCENARIOS for p in ("Never", "Immediate", "History-v0") for d in a.seeds]
    if a.diag:
        items += [{"scenario": s, "policy": "History-v0", "seed": 0, "mode": "privileged"} for s in SCENARIOS]
    for it in items:
        it["out"] = str(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(min(a.workers, len(items)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            rows.append(r)
            m = r.get("metrics", {})
            print(r["name"], "ERROR " + r["error"] if "error" in r else
                  f"moves={m['moves']} af={m['access_failures']} search={m['search_inspections']} "
                  f"ret={m['retrievals']} cl_tr={m['cleanup_transports']} cl_unneeded={m['cleanup_unneeded']} "
                  f"off_theta={m['released_off_theta_ticks']} censored={m['censored']} "
                  f"cons={[mv['household_consequence'] for mv in r['moves']]} wall={r['wall_clock_s']}s", flush=True)
    idx = sorted([{k: r.get(k) for k in ("name", "scenario", "policy", "seed", "observer_mode", "intention_sha",
                                         "metrics", "moves", "history_problems", "state_writes", "env_flags",
                                         "unreached_poses", "wall_clock_s", "error")} for r in rows],
                 key=lambda r: r["name"])
    tag = "pilot" if a.pilot and not a.matrix else "matrix"
    (a.out / f"index_{tag}.json").write_text(json.dumps({"wall_clock_s": round(time.time() - t0, 1), "runs": idx},
                                                        indent=1, default=str))
    print("total wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
