"""W11 Phase II G5.2: PrplLab3D vertical slice with the SHARED hh2 engine (Interrupted Cooking program) + GIF 05.
All attempted runs are reported (matrix: households x futures x policies x seeds 100-102), then GIF 05 is rendered.
  python experiments/w11/p2/run_prpl_slice.py --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo_embodied import run_one  # noqa: E402
from make_gifs import card, read_gif  # noqa: E402
from hh2 import render as R  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    rows = []
    for h in ("H_AA", "H_AB"):
        for var in ("future_A", "future_B"):
            for s in (100, 101, 102):
                for pol in ("Never", "WaitK", "ProbeMove"):
                    try:
                        r, row = run_one(h, "cooking", var, pol, s, a.out / "matrix", render=False, env="prpl")
                        row["move_eval"] = r["move_eval"]
                    except Exception as e:  # noqa: BLE001  report every attempted run, including crashes
                        row = {"tag": f"PRPL_{h}_cooking-{var}_{pol}_s{s}", "error": f"{type(e).__name__}: {e}"[:300]}
                    rows.append(row)
                    print(json.dumps(row, default=str)[:600], flush=True)
                    (a.out / "slice_rows.json").write_text(json.dumps(rows, indent=1, default=str))
    if a.no_gif:
        return
    frames, holds, segs = [], [], []
    for (h, var, pol, title) in (("H_AA", "future_B", "Never", "PrplLab3D · Cooking future B · robot WAITs"),
                                 ("H_AA", "future_A", "ProbeMove", "PrplLab3D · Cooking future A · same MOVE spice -> counter"),
                                 ("H_AA", "future_B", "ProbeMove", "PrplLab3D · Cooking future B · same MOVE spice -> counter")):
        r, row = run_one(h, "cooking", var, pol, 100, a.out / "gif_episodes", render=True, env="prpl")
        segs.append(row)
        frames.append(card(title, [f"household {h} · seed 100 · policy {pol}",
                                   "workspace = floor staging area (abstract proxy; counter-sourced robot picks unsupported)",
                                   f"outcome: C_H {row['C_H_s']} s · M_h {row['M_h']:.4f}"]))
        holds.append(30)
        f, hd = read_gif(Path(r["gif"]["gif"]))
        frames += f
        holds += hd
    info = R.save_gif(frames, holds, a.out / "GIF05_prpllab3d.gif", mp4=False, gif_scale=1.0)
    info["sha256"] = hashlib.sha256((a.out / "GIF05_prpllab3d.gif").read_bytes()).hexdigest()
    info["segments"] = segs
    (a.out / "gif05_manifest.json").write_text(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
