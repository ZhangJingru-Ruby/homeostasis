"""V-E2: which evidence identifies the household's placement (abstract sweep + embodied replay + wrong-WHERE cost)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
EST = ("convention", "remember_initial", "frequency", "return_event")
ap = argparse.ArgumentParser()
ap.add_argument("--e2", type=Path, required=True)
ap.add_argument("--sha", required=True)
a = ap.parse_args()
R = json.loads((a.e2 / "e2_results.json").read_text())
rows = R["b_abstract_sweep"]["rows"]
f = plt.figure(figsize=(16, 8.4), facecolor=SURF)
gs = f.add_gridspec(2, 4, hspace=0.55, wspace=0.35)
for r_i, o in enumerate((1.0, 0.5)):
    for j, e in enumerate(EST):
        ax = f.add_subplot(gs[r_i, j])
        M = np.array([[next(x[e] for x in rows if x["o_obs"] == o and x["r_return"] == rr and x["dwell"] == d and
                            x["n_act"] == 3) for d in (1, 4, 8)] for rr in (0.0, 0.5, 1.0)])
        ax.imshow(M, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for y in range(3):
            for x in range(3):
                ax.text(x, y, f"{M[y, x]:.2f}", ha="center", va="center", fontsize=8, color=INK if M[y, x] < 0.6 else "white")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["dwell 1", "dwell 4", "dwell 8"], fontsize=7.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["return 0", "return .5", "return 1"], fontsize=7.5)
        ax.set_title(f"{e}  (obs prob {o}, 3 activities)", fontsize=8.5, loc="left", color=INK)
f.suptitle("V-E2  Which public evidence reveals the household's place for the object? Accuracy of θ estimate "
           "(abstract T1 generator, 300 households per cell; chance/convention ≈ 0.33)", fontsize=11, x=0.01, ha="left")
rep = R["a_offline_replay_embodied_histories"]["by_household"]
emb = R["c_embodied_wrong_where"]
txt = ("Embodied replay (E0 public histories): return-event correct H0 31/31, H2 8/8, H3 8/8, H4 8/8; remember-initial "
       f"H2 {rep['H2']['remember_initial']:.0%} vs H4 {rep['H4']['remember_initial']:.0%} (same initial state, different θ); "
       "frequency ties 2-2 (DESK_FLOOR vs θ) in the 8-tick window -> undetermined.\n"
       f"Embodied wrong WHERE (Immediate, Unaware): H2 θ=L3, MOVE->L4: hits {emb['H2|Immediate|unaware']['hits']}, Mess "
       f"{emb['H2|Immediate|unaware']['mess_ticks']} vs H4 θ=L4: hits {emb['H4|Immediate|unaware']['hits']}, Mess "
       f"{emb['H4|Immediate|unaware']['mess_ticks']}; Witnessed H2: {emb['H2|Immediate|witnessed']['corrective_relocations']} "
       "corrective relocations by the resident.")
f.text(0.01, 0.035, txt, fontsize=8, color=INK, wrap=True)
f.text(0.01, 0.005, f"Generator declared in the spec (not realistic household data). Embodied MOVEs only to L4. App {a.sha}.",
       fontsize=7, color=INK2)
(a.e2 / "viz").mkdir(exist_ok=True)
f.savefig(a.e2 / "viz" / "V-E2_preference_evidence.png", dpi=130, bbox_inches="tight")
print("ok")
