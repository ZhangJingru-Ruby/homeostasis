"""V9-B paired execution GIF from REAL execution videos (close-up renders written during execution; no re-planning).

Each panel = one executed episode (closeup.mp4 = [robot-tracking | board-2 close-up]); header = planner, input mode,
seed, target surface, MC-v1 outcome read from the episode's result. The shorter episode holds its last frame.
Usage: f_viz_gif.py --panel <video> <label> [--panel ...] --out <gif> [--stride 4] [--scale 0.5]  (panels stacked)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def frames(path: Path, stride: int, scale: float, crop_right: bool = False) -> list[Image.Image]:
    r = imageio.get_reader(path)

    def prep(f) -> Image.Image:
        im = Image.fromarray(np.asarray(f))
        if crop_right:  # keep only the board-2 close-up half of [tracking | close-up]
            im = im.crop((im.width // 2, 0, im.width, im.height))
        return im.resize((int(im.width * scale), int(im.height * scale)))

    out = [prep(f) for i, f in enumerate(r) if i % stride == 0]
    out.append(prep(r.get_data(r.count_frames() - 1)))
    return out


def header(im: Image.Image, text: str, h: int = 44) -> Image.Image:
    import textwrap
    width_chars = max(20, im.width // 8)
    text = "\n".join(textwrap.fill(line, width_chars) for line in text.split("\n"))
    h = max(h, 8 + 17 * (text.count("\n") + 1))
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
    ap.add_argument("--panel", nargs=2, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--crop-right", action="store_true")
    ap.add_argument("--horizontal", action="store_true")
    a = ap.parse_args()
    P = [(frames(Path(v), a.stride, a.scale, a.crop_right), lab.replace("\\n", "\n")) for v, lab in a.panel]
    n = max(len(f) for f, _ in P)
    out = []
    for i in range(n):
        ims = [header(f[min(i, len(f) - 1)], lab) for f, lab in P]
        hh = max(im.height for im in ims)
        ims = [header(f[min(i, len(f) - 1)], lab, h=hh - f[0].height) for f, lab in P]  # equal header heights
        if a.horizontal:
            c = Image.new("RGB", (sum(im.width for im in ims) + 6 * (len(ims) - 1), max(im.height for im in ims)),
                          (210, 208, 203))
            x = 0
            for im in ims:
                c.paste(im, (x, 0))
                x += im.width + 6
        else:
            c = Image.new("RGB", (ims[0].width, sum(im.height for im in ims) + 6 * (len(ims) - 1)), (210, 208, 203))
            y = 0
            for im in ims:
                c.paste(im, (0, y))
                y += im.height + 6
        out.append(c.quantize(colors=96, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    out += [out[-1]] * int(a.fps * 2)  # hold the end state 2 s
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(a.out, save_all=True, append_images=out[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(a.out, len(out), "frames")


if __name__ == "__main__":
    main()
