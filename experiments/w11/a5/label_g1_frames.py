"""A5 Stage 1, task 1: eval-only labels for the saved G1 rollout frames (dev set; never read by the detector).

Frame name: t{tick:02d}_{tag}_{phase}-{k}_{cam}.png (320x180 RGB, downsampled from 640x360; no depth saved).
Label source: the same run's trace.jsonl (resident_zone, holding after resident.step at that tick; the observer runs
after resident.step, scheduler.py:124-136) and observations.jsonl `_diag.max_px.proxy` (max over ALL views of that
observation, so it is not a per-view label).

Usage: label_g1_frames.py --g1 <G1 dir> --out <A5>/labels/g1_frames.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NAME = re.compile(r"t(\d+)_(\w+?)_(S\d+b?)-(\d+)_(base|wrist)\.png$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, runs = [], 0
    for rd in sorted((Path(a.g1) / "rollouts").iterdir()):
        fd = rd / "frames"
        if not fd.is_dir():
            continue
        runs += 1
        trace = {r["tick"]: r for r in map(json.loads, (rd / "trace.jsonl").read_text().splitlines())}
        obs = {(o["tick"], o["tag"]): o for o in map(json.loads, (rd / "observations.jsonl").read_text().splitlines())}
        for f in sorted(fd.glob("*.png")):
            m = NAME.match(f.name)
            if not m:
                continue
            t, tag, ph, k, cam = int(m[1]), m[2], m[3], int(m[4]), m[5]
            tr, ob = trace[t], obs.get((t, tag))
            z = tr["resident_zone"]
            rows.append({"run": rd.name, "file": str(f.relative_to(Path(a.g1))), "tick": t, "tag": tag,
                         "pose": f"{ph}-{k}", "camera": cam, "true_zone": z, "proxy_in_room": z != "AWAY",
                         "holding": tr["holding"],
                         "max_px_proxy_all_views": None if ob is None else ob["_diag"]["max_px"].get("proxy"),
                         "image_hw": [180, 320], "depth": None})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    zc = {}
    for r in rows:
        zc[r["true_zone"]] = zc.get(r["true_zone"], 0) + 1
    print(json.dumps({"runs": runs, "frames": len(rows), "by_true_zone": zc}))


if __name__ == "__main__":
    main()
