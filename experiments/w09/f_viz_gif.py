"""V9-B paired execution GIF from REAL execution videos (close-up renders written during execution; no re-planning).

Each panel = one executed episode (closeup.mp4 = [robot-tracking | board-2 close-up]); header = planner, input mode,
seed, target surface, MC-v1 outcome read from the episode's result. The shorter episode holds its last frame.
Usage: f_viz_gif.py --left <video> <label> --right <video> <label> --out <gif> [--stride 4] [--scale 0.5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def frames(path: Path, stride: int, scale: float) -> list[Image.Image]:
    r = imageio.get_reader(path)
    out = []
    for i, f in enumerate(r):
        if i % stride == 0:
            im = Image.fromarray(np.asarray(f))
            out.append(im.resize((int(im.width * scale), int(im.height * scale))))
    last = Image.fromarray(np.asarray(r.get_data(r.count_frames() - 1)))
    out.append(last.resize((int(last.width * scale), int(last.height * scale))))
    return out


def header(im: Image.Image, text: str, h: int = 44) -> Image.Image:
    c = Image.new("RGB", (im.width, im.height + h), (252, 252, 251))
    c.paste(im, (0, h))
    d = ImageDraw.Draw(c)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    d.multiline_text((8, 4), text, fill=(11, 11, 11), font=font, spacing=3)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", nargs=2, required=True)
    ap.add_argument("--right", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=10)
    a = ap.parse_args()
    L, R = frames(Path(a.left[0]), a.stride, a.scale), frames(Path(a.right[0]), a.stride, a.scale)
    n = max(len(L), len(R))
    out = []
    for i in range(n):
        lf, rf = header(L[min(i, len(L) - 1)], a.left[1]), header(R[min(i, len(R) - 1)], a.right[1])
        c = Image.new("RGB", (lf.width, lf.height + rf.height + 6), (210, 208, 203))
        c.paste(lf, (0, 0))
        c.paste(rf, (0, lf.height + 6))
        out.append(c)
    out += [out[-1]] * int(a.fps * 2)  # hold the end state 2 s
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(a.out, save_all=True, append_images=out[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(a.out, len(out), "frames")


if __name__ == "__main__":
    main()
