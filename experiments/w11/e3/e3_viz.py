"""V-E3: one physical action, different human consequences (mean per-component change of ONE MOVE vs matched WAIT)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
ap = argparse.ArgumentParser()
ap.add_argument("--e3", type=Path, required=True)
ap.add_argument("--sha", required=True)
a = ap.parse_args()
D = json.loads((a.e3 / "e3_probe_deltas.json").read_text())
order = ["RELEASED|unaware", "RELEASED|witnessed", "PARKED, silently released later|unaware", "PARKED, will resume|unaware",
         "PARKED, will resume|witnessed"]
comps = [("mess_ticks", "Mess ticks (A4)"), ("transports", "object transports"), ("search_inspections", "search inspections"),
         ("access_failures", "access failures"), ("task_trips", "task-specific trips"),
         ("self_cleanup_actions", "self-cleanup ticks"), ("resumption_delay", "resumption delay")]
f, axs = plt.subplots(1, len(order), figsize=(17, 5.6), sharey=True, facecolor=SURF)
for ax, g in zip(axs, order):
    ax.set_facecolor(SURF)
    d = D[g]
    vals = [d["mean_delta"][k] for k, _ in comps]
    cols = ["#1baf7a" if v < 0 else "#d03b3b" if v > 0 else "#c3c2b7" for v in vals]
    y = np.arange(len(comps))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yy, v in zip(y, vals):
        if v:
            ax.text(v + (0.08 if v > 0 else -0.08), yy, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-4.0, 2.6)
    ax.grid(axis="x", color=GRID, lw=0.6)
    tag, aw = g.split("|")
    cl = ", ".join(f"{k} {v}" for k, v in d["classes"].items())
    ax.set_title(f"{tag}\nresident {aw} · n = {d['n_probes']}\n({cl})", fontsize=8.5, loc="left", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
axs[0].set_yticks(np.arange(len(comps))[::-1])
axs[0].set_yticklabels([l for _, l in comps], fontsize=8.5)
f.suptitle("V-E3  One robot MOVE, different human consequences: mean change vs the matched WAIT run "
           "(green = less, red = more; components never summed)", fontsize=11.5, x=0.01, ha="left", color=INK)
f.text(0.01, 0.01, "Source: E0 MoveAt(k) probes (privileged schedule, diagnostic) vs matched Never on identical intentions; H0 dev "
       "grid, env seed 0; Witnessed subset = linger c4 + Pause-visible c4. Tier T2 (vf decision, privileged planning), scripted "
       f"resident, A4 G = 4. App {a.sha}.", fontsize=7, color=INK2)
f.tight_layout(rect=(0, 0.04, 1, 0.9))
(a.e3 / "viz").mkdir(exist_ok=True)
f.savefig(a.e3 / "viz" / "V-E3_one_action_two_outcomes.png", dpi=130)
print("ok")
