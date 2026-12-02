"""V3: A4 structural-suite outcome matrix (from a4_summary.json; counts over seeds 0-2)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
ap = argparse.ArgumentParser()
ap.add_argument("--a4", type=Path, required=True)
ap.add_argument("--sha", required=True)
a = ap.parse_args()
S = json.loads((a.a4 / "a4_summary.json").read_text())
cols = [("gt_visible", "GT objects visible"), ("instances", "instances reported"), ("dup", "duplicates"),
        ("miss", "misses"), ("fp", "false positives"), ("switch", "confident wrong identity"),
        ("amb_ok", "ambiguous, truth in set"), ("amb_bad", "ambiguous, truth NOT in set")]
bad = {"dup", "miss", "fp", "switch", "amb_bad"}
f, ax = plt.subplots(figsize=(13, 5.2), facecolor=SURF)
ax.set_facecolor(SURF)
cases = list(S)
for i, c in enumerate(cases):
    y = len(cases) - 1 - i
    for j, (k, _) in enumerate(cols):
        v = S[c][k]
        col = ("#d03b3b" if v else "#e8f4ec") if k in bad else ("#eda100" if k == "amb_ok" and v else "#eef0f3")
        ax.add_patch(plt.Rectangle((j, y), 0.95, 0.88, color=col, lw=0))
        ax.text(j + 0.47, y + 0.44, str(v), ha="center", va="center", fontsize=9, color=INK)
ax.set_xticks([j + 0.47 for j in range(len(cols))])
ax.set_xticklabels([l for _, l in cols], fontsize=8, rotation=15)
ax.set_yticks([len(cases) - 1 - i + 0.44 for i in range(len(cases))])
ax.set_yticklabels([c.replace("_", " ") for c in cases], fontsize=8)
ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(cases))
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
f.suptitle("V3  A4 multi-view instance correspondence: structural suite (counts over seeds 0-2, all ticks). "
           "Red = error; amber = honest ambiguity", fontsize=10.5, x=0.01, ha="left", color=INK)
f.text(0.01, 0.01, "Robot-side: background-depth subtraction + 3D clustering + multi-view fusion; identity by position only "
       "while watched, else by appearance, else an ambiguity set. GT (segmentation) used only for scoring. Shelf3D-o2, 4 fixed "
       f"poses, idealized depth. C5b shows the cost: unchanged identical objects are also reported ambiguous. C7: two adjacent "
       f"cubes form one oversized cluster -> silently missed (unsupported). App {a.sha}.", fontsize=7, color=INK2, wrap=True)
f.tight_layout(rect=(0, 0.06, 1, 0.94))
(a.a4 / "viz").mkdir(exist_ok=True)
f.savefig(a.a4 / "viz" / "V3_A4_correspondence_suite.png", dpi=130)
print("ok")
