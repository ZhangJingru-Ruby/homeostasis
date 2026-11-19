"""W09 final Phase B: frozen EpisodeConfig lists for BASE / GDR0 / GDR3 (spec 2026-11-19 v1.1).

dev:     R1 privileged + E1 belief deltas on dev seeds 0-2, and R2 perceived (P3 dev caches) iid sigma 0/1/2 mm (noise
         seed 0).  heldout: the E3 configs at iid sigma 0/1/2/5 mm (held-out seeds 10-19, noise seeds as in E3).
Usage: f_phaseB_configs.py --x <W09 experiments dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = {"BASE": None,
        "GDR0": {"step_mm": 4.0, "max_descent_mm": 40.0, "raise_mm": 0.0},
        "GDR3": {"step_mm": 4.0, "max_descent_mm": 40.0, "raise_mm": 3.0}}
DEV_CELLS = {"ctrl": {}, "z+3": {"z": 3.0}, "z+6": {"z": 6.0}, "z+10": {"z": 10.0}, "z+20": {"z": 20.0},
             "z-2": {"z": -2.0}, "z-4": {"z": -4.0}, "hx+3": {"hx": 3.0}, "hx-2": {"hx": -2.0}}
HELDOUT_LEVELS = ("iid0", "iid1", "iid2", "iid5")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = []
    for arm, pr in ARMS.items():
        for cell, d in DEV_CELLS.items():
            for s in (0, 1, 2):
                dev.append({"name": f"{arm}/{cell}_seed{s}", "config": {
                    "seed": s, "arm": "R1", "cache_root": str(a.x / "P3" / "dev"), "planner_belief_delta_mm": d,
                    "place_refinement": pr}})
        for sig in (0, 1, 2):
            for s in (0, 1, 2):
                cfg = {"seed": s, "arm": "R2", "cache_root": str(a.x / "P3" / "dev"), "place_refinement": pr}
                if sig:
                    cfg["depth_noise"] = {"model": "iid", "sigma_mm": float(sig), "seed": 0}
                dev.append({"name": f"{arm}/R2_iid{sig}_seed{s}", "config": cfg})
    e3 = json.loads((a.x / "E3" / "e3_configs.json").read_text())
    held = [{"name": f"{arm}/{it['name']}", "config": {**it["config"], "place_refinement": pr}}
            for arm, pr in ARMS.items() for it in e3 if it["name"].split("_")[0] in HELDOUT_LEVELS]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "dev_configs.json").write_text(json.dumps(dev, indent=1))
    (a.out / "heldout_configs.json").write_text(json.dumps(held, indent=1))
    print("dev", len(dev), "heldout", len(held))


if __name__ == "__main__":
    main()
