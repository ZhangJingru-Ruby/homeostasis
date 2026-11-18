"""W09 viz safety pack V3: Rerun screenshots of the P2c perceived-scene recordings (pixi env, needs a display).

For each .rrd, writes a blueprint (.rrb) with only a 3D view, panels collapsed, box labels off and a fixed eye,
then runs `rerun <rrd> <blueprint.rrd> --window-size WxH --screenshot-to <png>`. The viewer exits non-zero after the
screenshot (known 0.27 panic 'Failed to take store hub'); success = the PNG exists.

Usage: references/tiptop/.pixi/envs/default/bin/python experiments/w09/v3_rerun_shots.py --root <P2c> --out <dir>
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

SHOTS = {  # name: (eye position, look target); world frame, z up; shelf at (2.0, 2.4). Targets are offset to the
    # right of the objects so they land in the left ~60% of the window; the viewer's toasts cover the right side.
    "overview": ((-0.8, -2.6, 2.6), (2.6, 1.4, 0.2)),
    "shelf_closeup": ((1.0, 1.0, 1.2), (2.6, 2.6, 0.45)),
}
CROP = (0, 105, 1180, 950)  # left, top, right, bottom in screenshot px: drops top bar, time panel and toast column


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", nargs="+", default=["N_seed0", "S_corner_a"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rerun_bin = Path(sys.executable).parent / "rerun"  # same env as this interpreter
    for u in a.units:
        rrd = a.root / "viz" / f"{u}_scene.rrd"
        for name, (eye, target) in SHOTS.items():
            bp = rrb.Blueprint(
                rrb.Spatial3DView(origin="/world", name=f"{u} perceived scene",
                                  defaults=[rr.Boxes3D.from_fields(show_labels=False)],
                                  eye_controls=rrb.EyeControls3D(position=eye, look_target=target, eye_up=(0, 0, 1))),
                collapse_panels=True)
            rrb_path = a.out / f"{u}_{name}_blueprint.rrd"  # .rrb is not accepted by the 0.27 CLI loader
            bp.save(f"homeostasis_W09_P2c_{u}", rrb_path)
            png = a.out / f"V3_rerun_{u}_{name}.png"
            png.unlink(missing_ok=True)
            subprocess.run([str(rerun_bin), str(rrd), str(rrb_path), "--window-size", "1854x1011",
                            "--screenshot-to", str(png)], capture_output=True, timeout=120)
            rrb_path.unlink()
            if png.exists():
                from PIL import Image
                Image.open(png).crop(CROP).save(png)
            print(u, name, "ok" if png.exists() else "FAILED")


if __name__ == "__main__":
    main()
