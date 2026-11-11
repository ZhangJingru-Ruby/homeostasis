"""W08 experiment runner — perception-first vertical slice.

Usage:
    python experiments/w08/run.py --seed 0 --env KinematicShelf3D-o1-v0

This file is the single reproducible entrypoint for W08 runs. It is
intentionally minimal: only the adapters actually implemented in W08 are
wired in. Missing sensor modalities are reported explicitly rather than
silently substituted with ground truth.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W08 perception-first vertical slice")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env", type=str, default="KinematicShelf3D-o1-v0")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/w08"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "env": args.env,
        "seed": args.seed,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        # Provenance: update these when the actual checkout paths are confirmed.
        "kindergarden_commit": "3f57bb6",
        "kinder_baselines_commit": "0c13d8b",
        "bilevel_planning_version": "0.1.4",
    }

    # --- Stage 1: acquire sensor observation ---
    # TODO (E1): import EnvironmentAdapter, reset env, call acquire_sensor_observation()
    # Must record whether RGB, depth, base and wrist views actually exist;
    # do not assume RGB-D is available.
    observed_frame = None  # placeholder until E1 is implemented
    run_meta["e1_status"] = "not_implemented"

    # --- Stage 2: scene estimation ---
    # TODO (E2): import SceneEstimator, call estimate(observed_frame, public_history)
    # Must include explicit unobserved_object_ids rather than synthesising from GT.
    scene_estimate = None  # placeholder until E2 is implemented
    run_meta["e2_status"] = "not_implemented"

    # --- Stage 3: TAMP ---
    # TODO (E3): import TAMPAdapter, map scene_estimate + task_goal -> planning result
    # Record conversion failures explicitly; do not auto-fall-back to privileged state.
    tamp_result = None  # placeholder until E3 is implemented
    run_meta["e3_status"] = "not_implemented"

    # --- Write run record ---
    record_path = args.out_dir / f"run_seed{args.seed}.json"
    with open(record_path, "w") as f:
        json.dump(run_meta, f, indent=2)
    print(f"Run record written to {record_path}")


if __name__ == "__main__":
    main()
