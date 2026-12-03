"""W11 Phase III WP2: GIF06 v2 — the Phase I sensor-grounded reference loop (sg_full+recon, E0 case
H0:S-Pause-visible:p2:c4, Immediate) re-run with the UNCHANGED P2 script `p2/gif06_sg_loop.py`, but with
  * panel text WRAPPED to the panel width instead of cut at 52 characters (the truncated provenance in GIF06 v1);
  * output as MP4 at the script's native 1400x750 canvas (H.264 CRF 18, 30 fps by frame repetition; NOT upscaled, NOT
    claimed as HD) + a 1280-px GIF preview from the MP4. The v1 GIF is kept unchanged.
  python experiments/w11/p3/gif06_v2.py --out <dir>
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE / "hdvideo")]

from hh2 import render as R  # noqa: E402


def wrap(d, s, f, maxw):
    words, lines, cur = str(s).split(" "), [], ""
    for w in words:
        nxt = (cur + " " + w).strip()
        if d.textlength(nxt, font=f) <= maxw:
            cur = nxt
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def panel_wrapped(d, P: dict) -> None:
    x, y = R.SCENE_W + 30, 18
    d.text((x, y), P.get("clock", ""), font=R.font(30, True), fill=R.WHITE)
    y += 44
    d.text((x, y), P.get("activity_header", "RESIDENT ACTIVITY  (EVAL label)"), font=R.font(13, True), fill=R.MUTED)
    y += 20
    d.text((x, y), P.get("activity", ""), font=R.font(22, True), fill=R.WHITE)
    y += 32
    st = P.get("status", "IDLE")
    d.rounded_rectangle([x, y, x + 200, y + 34], radius=10, fill=R.STATUS_COLOR.get(st, R.IDLE))
    d.text((x + 12, y + 6), st, font=R.font(18, True), fill=R.BG)
    d.text((x + 214, y + 8), P.get("step", ""), font=R.font(14), fill=R.WHITE)
    y += 46
    f = R.font(13)
    for header, lines in P.get("sections", []):
        d.text((x, y), header, font=R.font(13, True), fill=R.MUTED)
        y += 18
        for ln in lines:
            txt, colr = (ln if isinstance(ln, tuple) else (ln, R.WHITE))
            for part in wrap(d, txt, f, R.PANEL_W - 50):
                d.text((x, y), part, font=f, fill=colr)
                y += 17
        y += 6


def save_mp4(frames, holds, path: Path, mp4=True, gif_scale=None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = path.with_name("GIF06_v2_sensor_grounded_loop.mp4")
    w, h = frames[0].size
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for fr, hd in zip(frames, holds):
        buf = np.asarray(fr.convert("RGB"), dtype=np.uint8).tobytes()
        for _ in range(3 * max(1, hd)):          # hold units of 100 ms -> 3 frames at 30 fps (durations unchanged)
            ff.stdin.write(buf)
    ff.stdin.close()
    ff.wait()
    from render import make_gif
    return {"mp4": str(out), "gif": make_gif(out), "native_size": [w, h], "frames": len(frames)}


R._panel = panel_wrapped
R.save_gif = save_mp4

if __name__ == "__main__":
    import gif06_sg_loop
    gif06_sg_loop.main()
