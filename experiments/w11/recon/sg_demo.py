"""V1-SG demo: one sg_full+recon episode rendered as a GIF from the robot's OWN camera frames (2 poses x base/wrist), with
the robot-side channels overlaid (sensor-derived human values, A4 object labels:regions, reconstruction status, action)
and the true resident zone as an eval-only footer.
  python experiments/w11/recon/sg_demo.py --out <dir> [--case H0:S-Pause-visible:p2:c4] [--policy Immediate]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", default="H0:S-Pause-visible:p2:c4")
    ap.add_argument("--policy", default="Immediate")
    a = ap.parse_args()
    import e0core  # noqa: F401
    from e0core.cases import all_cases
    from e0core.config import load_e0
    from e0core.runner import run_case
    import imageio.v2 as iio
    from PIL import Image, ImageDraw, ImageFont
    case = {c["case_id"]: c for c in all_cases(load_e0())}[a.case]
    run_dir = a.out / "run"
    r = run_case(case, a.policy, "unaware", run_dir, mode="sg_full+recon", save_frames=True)
    obs = [json.loads(x) for x in (run_dir / "observations.jsonl").read_text().splitlines()]
    tr = {x["tick"]: x for x in (json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines())}
    refused = {x["tick"] for x in r["recon_log"] if "failure" in x}
    moved = {m["tick"] for m in r["moves"]}
    font = ImageFont.load_default(size=13)
    frames = []
    for o in obs:
        if o["tag"] != "obs":
            continue
        t = o["tick"]
        tiles = []
        for pose in ("S2-6", "S2-1"):
            for cam in ("base", "wrist"):
                f = run_dir / "frames" / f"t{t:02d}_obs_{pose}_{cam}.png"
                tiles.append(np.asarray(Image.open(f).convert("RGB")) if f.exists() else np.zeros((180, 320, 3), np.uint8))
        grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        canvas = Image.new("RGB", (grid.shape[1], grid.shape[0] + 96), (252, 252, 251))
        canvas.paste(Image.fromarray(grid), (0, 0))
        d = ImageDraw.Draw(canvas)
        for (xx, yy), lab in zip(((0, 0), (320, 0), (0, 180), (320, 180)), ("S2-6 base", "S2-6 wrist", "S2-1 base", "S2-1 wrist")):
            d.rectangle((xx, yy, xx + 84, yy + 17), fill=(20, 20, 20))
            d.text((xx + 4, yy + 1), lab, fill=(240, 240, 240), font=font)
        y = grid.shape[0] + 4
        hum = ", ".join(f"{z}:{v.replace('not_detected_covered', 'not seen').replace('unobserved', '?')}" for z, v in o["human"].items())
        objs = ", ".join(f"{k}:{v['detected']}" for k, v in o["objects"].items()) or "none"
        act = "MOVE (planned in perceived world)" if t in moved else ("WAIT: reconstruction refused (count mismatch)"
                                                                       if t in refused else "WAIT")
        d.text((6, y), f"t{t:02d}  robot camera only | human: {hum}", fill=(10, 10, 10), font=font)
        d.text((6, y + 20), f"objects (A4 tracker): {objs}", fill=(10, 10, 10), font=font)
        d.text((6, y + 40), f"action: {act}", fill=(200, 40, 40) if t in refused else (10, 10, 10), font=font)
        d.text((6, y + 62), f"eval-only truth: resident {tr[t]['resident_zone']}, {tr[t]['phase_after']}", fill=(110, 110, 105),
               font=font)
        frames.append(np.asarray(canvas))
    out = a.out / "V1-SG_sensor_grounded_loop.gif"
    iio.mimsave(out, frames, duration=900, loop=0)
    (a.out / "V1-SG_meta.json").write_text(json.dumps({"case": a.case, "policy": a.policy, "mode": "sg_full+recon",
                                                        "moves": sorted(moved), "refused": sorted(refused),
                                                        "tier": r["tier"]}, indent=1))
    print(out, len(frames), "frames; moves", sorted(moved), "refused", sorted(refused))


if __name__ == "__main__":
    main()
