"""W09 P3 V5: side-by-side execution videos (R1 privileged | R2 perceived) + results figure.

Usage: .venv/bin/python experiments/w09/p3_viz.py --root <P3/heldout> --seeds 10 11 [--runs runs_v2]
"""

import argparse
import json
from pathlib import Path

import numpy as np


def label(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(im)


def side_by_side(root: Path, runs: str, seed: int) -> Path:
    import imageio.v2 as imageio
    vids, texts = [], []
    for arm, name in (("R1", "R1 privileged-after-scan"), ("R2", "R2 perceived-after-scan")):
        r = json.loads((root / runs / f"seed{seed}_{arm}" / "result.json").read_text())
        vids.append([f for f in imageio.get_reader(root / runs / f"seed{seed}_{arm}" / "overview_base_wrist.mp4")])
        texts.append(f"seed {seed} | {name} | {r.get('outcome')} {r.get('steps', '')} steps")
    n = max(len(v) for v in vids)
    out = root / "viz" / f"V5_seed{seed}_R1_vs_R2.mp4"
    out.parent.mkdir(exist_ok=True)
    w = imageio.get_writer(out, fps=20, codec="libx264", quality=7, macro_block_size=8)
    for i in range(n):
        fr = [label(v[min(i, len(v) - 1)], t) for v, t in zip(vids, texts)]
        h = min(f.shape[0] for f in fr)
        w.append_data(np.concatenate([f[:h] for f in fr], axis=1))
    w.close()
    return out


def results_figure(root: Path, runs: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((root / f"results_{runs}.json").read_text())
    arms = ["R0", "R1", "R2", "R1u", "R2f"]
    names = {"R0": "R0 privileged\nfrom reset", "R1": "R1 privileged\nafter scan", "R2": "R2 PERCEIVED\nafter scan",
             "R1u": "R1u privileged\nunpatched planner", "R2f": "R2f perceived\nfrozen v1.0, unpatched"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    a = res["arms"]
    ks = [a[x]["success"] for x in arms]
    ns = [a[x]["n"] for x in arms]
    bars = ax[0].bar(range(len(arms)), ks, color=["#999", "#4a7", "#c33", "#999", "#e99"])
    for b, k, n in zip(bars, ks, ns):
        ax[0].text(b.get_x() + b.get_width() / 2, k + 0.15, f"{k}/{n}", ha="center")
    ax[0].set_xticks(range(len(arms)), [names[x] for x in arms], fontsize=8)
    ax[0].set_ylim(0, max(ns) + 1.5)
    ax[0].set_ylabel("env success (goal_reached)")
    ax[0].set_title("Held-out seeds 10-19: closed-loop success", fontsize=10)
    pe = res["perception_errors"]
    seeds = sorted(pe, key=int)
    ax[1].plot([int(s) for s in seeds], [pe[s]["cube_center_mm"] for s in seeds], "o-", label="cube center error (mm)")
    ax[1].plot([int(s) for s in seeds], [pe[s]["shelf_pos_mm"] for s in seeds], "s-", label="shelf position error (mm)")
    ax[1].plot([int(s) for s in seeds], [pe[s]["layer1_top_mm"] for s in seeds], "^-", label="layer-1 height error (mm)")
    ax[1].set_xlabel("held-out seed")
    ax[1].set_title("Perceived-scene errors (evaluator)", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "viz" / "V6_results.png", dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--runs", default="runs_v2")
    a = ap.parse_args()
    (a.root / "viz").mkdir(exist_ok=True)
    for s in a.seeds:
        print("wrote", side_by_side(a.root, a.runs, s))
    results_figure(a.root, a.runs)
    print("wrote V6_results.png")


if __name__ == "__main__":
    main()
