"""W11 Phase III WP2 frame-level video QA (machine checks only; NOT human visual QA).
Decodes the MP4 (ffmpeg -> raw frames at 1/4 resolution for the diff statistics), and reports: container metadata
(ffprobe), decoded frame count, distinct-frame cadence (frames with > 25 pixels changing by > 6/255 vs their predecessor at 480x270
grayscale), longest static hold, fraction of static frames, and per-second distinct-frame histogram.
  python experiments/w11/p3/hdvideo/qa.py <video.mp4> [...] --out qa.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def probe(p: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames:format=duration,size",
                        "-of", "json", str(p)], capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    s = d["streams"][0]
    return {"codec": s["codec_name"], "width": s["width"], "height": s["height"], "pix_fmt": s.get("pix_fmt"),
            "r_frame_rate": s["r_frame_rate"], "avg_frame_rate": s["avg_frame_rate"], "nb_frames": int(s["nb_frames"]),
            "duration_s": float(d["format"]["duration"]), "size_MB": round(int(d["format"]["size"]) / 1e6, 2)}


def stats(p: Path, thr: float = 0.5) -> dict:
    w, h = 480, 270
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    prev, n, distinct, run, longest, per_s, fps = None, 0, 0, 0, 0, {}, 30
    while True:
        buf = proc.stdout.read(w * h)
        if len(buf) < w * h:
            break
        f = np.frombuffer(buf, np.uint8).astype(np.int16)
        if prev is None or int((np.abs(f - prev) > 6).sum()) > 25:     # >25 changed px of 480x270 (|d| > 6/255)
            distinct += 1
            per_s[n // fps] = per_s.get(n // fps, 0) + 1
            run = 0
        else:
            run += 1
            longest = max(longest, run)
        prev = f
        n += 1
    proc.wait()
    secs = [per_s.get(s, 0) for s in range(max(1, n // fps))]
    moving = [c for c in secs if c >= 5]
    return {"decoded_frames": n, "distinct_frames": distinct, "static_fraction": round(1 - distinct / max(1, n), 3),
            "longest_hold_s": round((longest + 1) / fps, 2), "seconds_with_motion": len(moving),
            "median_distinct_fps_in_motion": float(np.median(moving)) if moving else 0.0,
            "min_distinct_fps_in_motion": int(min(moving)) if moving else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {}
    for v in a.videos:
        r = {"probe": probe(v), "frames": stats(v), "sha256": hashlib.sha256(v.read_bytes()).hexdigest()}
        res[v.name] = r
        print(v.name, json.dumps(r))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
