"""W11 Phase II G6.3: build demonstration GIFs 01-04 from actual embodied Shelf3D+ executions (hh2 engine).
Each segment = one embodied episode rendered live (demo_embodied.run_one); combined GIFs add title cards and, for
GIF 04, an end card with the paired W07 numbers of the SAME runs. Per-episode MP4s are full resolution.
  python experiments/w11/p2/make_gifs.py --out <dir> [--only GIF01 ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo_embodied import run_one  # noqa: E402
from hh2 import render as R  # noqa: E402

FOOT = "Shelf3D+ (KinDER) · hh2 p2-v1 · decision visibility_filtered · planning privileged · resident proxy visual-only"
PLAN = {
    "GIF01_human_mechanism": [("H_AA", "reading", "mug", "Never", 100,
                               "Reading with a mug: navigate · inspect · take · carry · use · park · fetch 2nd object")],
    "GIF02_reading": [("H_AA", "reading", "finish", "Never", 100, "Reading A: read and finish in one sitting"),
                      ("H_AA", "reading", "pause_resume", "Never", 101, "Reading B: park the book, pause away, resume"),
                      ("H_BA", "reading", "pause_abandon", "Never", 100, "Reading C: park the book, never come back")],
    "GIF03_cooking": [("H_AA", "cooking", "future_A", "Never", 100, "Cooking, future A: resident returns and needs the spice"),
                      ("H_AA", "cooking", "future_B", "Never", 100, "Cooking, future B: next step needs the PREP region clear")],
    "GIF04_consequences": [("H_AA", "cooking", "future_A", "ProbeMove", 100, "Same MOVE (spice -> L4), future A"),
                           ("H_AA", "cooking", "future_B", "ProbeMove", 100, "Same MOVE (spice -> L4), future B")],
}


def read_gif(path: Path):
    im = Image.open(path)
    frames, holds = [], []
    for i in range(im.n_frames):
        im.seek(i)
        frames.append(im.convert("RGB").copy())
        holds.append(max(1, int(im.info.get("duration", 100) // R.FRAME_MS)))
    return frames, holds


def card(title, lines, scale=0.5):
    c = R.title_card(title, lines, FOOT)
    return c.resize((int(R.CANVAS[0] * scale), int(R.CANVAS[1] * scale)), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    manifest = {}
    for name, segs in PLAN.items():
        if a.only and name not in a.only:
            continue
        frames, holds, rows = [], [], []
        for (h, prog, var, pol, seed, title) in segs:
            r, row = run_one(h, prog, var, pol, seed, a.out / "episodes")
            rows.append(row)
            print(json.dumps(row, default=str), flush=True)
            frames.append(card(title, [f"household {h} · seed {seed} · policy {pol}",
                                       f"intentions sha {r['intentions_sha']} (EVAL: variant {var})",
                                       f"outcome: C_H {row['C_H_s']} s · M_h {row['M_h']:.4f} · "
                                       f"{list(row['completion'].values())[0]['status']}"]))
            holds.append(30)
            f, hd = read_gif(Path(r["gif"]["gif"]))
            frames += f
            holds += hd
        if name == "GIF04_consequences":
            base = {}
            for (h, prog, var, _, seed, _) in segs:
                d = a.out / "episodes" / f"{h}_{prog}-{var}_Never_s{seed}" / "summary_embodied.json"
                if not d.exists():
                    run_one(h, prog, var, "Never", seed, a.out / "episodes", render=False)
                base[var] = json.loads(d.read_text())
            lines = []
            for row, (h, prog, var, *_r) in zip(rows, segs):
                nv = base[var]
                assert nv["intentions_sha"] == row["intentions_sha"]
                lines += [f"{var}: WAIT  C_H {nv['effort']['C_H_s']:5.1f} s  M_h {nv['burden']['M_h']:.4f}",
                          f"{var}: MOVE  C_H {row['C_H_s']:5.1f} s  M_h {row['M_h']:.4f}   "
                          f"dE_H {nv['effort']['C_H_s'] - row['C_H_s']:+.1f} s  dM_h {nv['burden']['M_h'] - row['M_h']:+.4f}"]
            frames.append(card("Same physical MOVE, different futures", lines +
                               ["", "dE_H = C_H(WAIT) - C_H(MOVE) (W07 eq. 2, one matched scenario);",
                                "dM_h = burden reduction (eq. 4). Reported as a pair, no scalar."]))
            holds.append(60)
        info = R.save_gif(frames, holds, a.out / f"{name}.gif", mp4=False, gif_scale=1.0)
        info["sha256"] = hashlib.sha256((a.out / f"{name}.gif").read_bytes()).hexdigest()
        info["segments"] = rows
        manifest[name] = info
        (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
