"""W09 S1 CLI for homeostasis.pipeline.run_episode (one episode per fresh process).

  # P3 arms from the cached scan + detections
  python experiments/w09/run_episode.py --out <dir> --preset P3 --cache-root <P3/dev> --seeds 0 1 2 --arms R0 R1 R2 R1u R2f
  # E1 belief cells (arm R1)
  python experiments/w09/run_episode.py --out <dir> --preset E1 --cache-root <P3/dev> --seeds 0 --cells ctrl z+5 hx-3
  # explicit configs: JSON list of {"name": ..., "config": {EpisodeConfig fields}}
  python experiments/w09/run_episode.py --out <dir> --config configs.json
  # live scans only (shared data for several arms): <out>/data/seed<N>/
  python experiments/w09/run_episode.py --out <root> --config scan_configs.json --scan-only
Episode directories: <out>/<seed><N>_<arm>[_<cell>]/result.json (+ scene.json for perceived arms, data/ for live scans).
Live detection (paid) is never enabled from this CLI.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]


def parse_cell(name: str) -> dict:
    """E1 cell names: ctrl, z+5, s-10, z-10_s+5, hx-3, ..."""
    if name == "ctrl":
        return {}
    out = {}
    for tok in name.split("_"):
        i = next(k for k, ch in enumerate(tok) if ch in "+-")
        out[tok[:i]] = float(tok[i:])
    return out


def job(item) -> dict:
    from homeostasis.eval.kinder_probe import camera_strip
    from homeostasis.pipeline.config import EpisodeConfig
    from homeostasis.pipeline.episode import run_episode
    cfg = EpisodeConfig.from_dict(item["config"])
    return run_episode(cfg, Path(item["out"]), frame_fn=camera_strip)


def job_scan(item) -> dict:
    """--scan-only: live D6r2 scan of the configured real env into <out>/data/seed<N>/ (shared by all arms)."""
    from homeostasis.pipeline.config import EpisodeConfig
    from homeostasis.pipeline.episode import live_scan
    cfg = EpisodeConfig.from_dict(item["config"]).resolved()
    d = Path(item["out"]) / "data" / f"seed{cfg.seed}"
    info = live_scan(cfg, d)
    (d / "scan_config.json").write_text(json.dumps({"config": cfg.to_dict(), **info}, indent=1))
    return {"seed": cfg.seed, "arm": "scan", "outcome": "scanned", "steps": info["n_actions"]}


def build_jobs(a) -> list[dict]:
    items = []
    if a.config:
        for e in json.loads(Path(a.config).read_text()):
            items.append({"config": e["config"], "out": str(a.out / e["name"])})
    elif a.preset == "P3":
        for s in a.seeds:
            for arm in a.arms:
                items.append({"config": {"seed": s, "arm": arm, "cache_root": str(a.cache_root), "video": a.video},
                              "out": str(a.out / f"seed{s}_{arm}")})
    elif a.preset == "E1":
        for c in a.cells:
            for s in a.seeds:
                items.append({"config": {"seed": s, "arm": "R1", "cache_root": str(a.cache_root),
                                         "planner_belief_delta_mm": parse_cell(c), "video": a.video},
                              "out": str(a.out / f"{c}_seed{s}")})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preset", choices=["P3", "E1"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--cache-root", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=["R0", "R1", "R2", "R1u", "R2f"])
    ap.add_argument("--cells", nargs="+", default=["ctrl"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--scan-only", action="store_true", help="with --config: live scans into <out>/data/seed<N>/")
    a = ap.parse_args()
    if not (a.preset or a.config):
        ap.error("need --preset or --config")
    items = build_jobs(a)
    if a.scan_only:
        items = [{"config": it["config"], "out": str(a.out)} for it in items]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(items)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job_scan if a.scan_only else job, items):
            m = r.get("metrics", {})
            print(r["seed"], r["arm"], r.get("outcome"), r.get("steps"), (r.get("plan_actions_sha256") or "-")[:12],
                  m.get("release_gap_mm"), m.get("n_reverts_plan_exec"), r.get("exception", "")[:120], flush=True)
    print(f"{len(items)} episodes in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
