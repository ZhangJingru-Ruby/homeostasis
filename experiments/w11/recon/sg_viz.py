"""V-SG: the household loop with every robot input from its own sensors (sg_full+recon) vs the privileged tiers."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
HV = {"detected": "#1baf7a", "not_detected_covered": "#c3c2b7", "unobserved": "#eda100"}
RC = {"DESK_FLOOR": "#eda100", "L4": "#1baf7a", "L3": "#7fb2ea", "OTHER": "#e87ba4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    import e0core  # noqa: F401
    from analyze import load_runs
    from e0core.evaluator import pareto_class, pareto_vector
    X = a.w11
    F, L, V = load_runs(X / "RECON/sgfull_runs"), load_runs(X / "RECON/loop_runs"), load_runs(X / "E0/runs")
    f = plt.figure(figsize=(16, 7.6), facecolor=SURF)
    gs = f.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.42)
    ax = f.add_subplot(gs[0])
    ax.set_facecolor(SURF)
    case = "H0_S-Pause-visible_p2_c4__History-v0__unaware__sg_full+recon"
    d = X / "RECON/sgfull_runs" / case
    H = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines()]
    tr = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
    s = json.loads((d / "summary.json").read_text())
    refused = {r["tick"] for r in s["recon_log"] if "failure" in r}
    for e, r in zip(H, tr):
        t = e["tick"]
        ax.text(t + 0.45, 5.4, (r["resident_zone"] or "?")[0], ha="center", fontsize=7, color=INK2)
        ax.add_patch(plt.Rectangle((t, 4), 0.92, 0.8, color=HV[e["human"]["DESK"]], lw=0))
        labs = sorted(e["objects"].items())
        for j, (lab, ob) in enumerate(labs):
            ax.add_patch(plt.Rectangle((t, 2.6 - 0.75 * j), 0.92, 0.65, color=RC.get(ob["detected"], "#eee"), lw=0))
            ax.text(t + 0.46, 2.92 - 0.75 * j, f"{lab}:{ob['detected'][:4]}", ha="center", va="center", fontsize=5.6)
        if t in refused:
            ax.text(t + 0.46, 0.6, "refuse", ha="center", fontsize=6.5, color="#d03b3b", weight="bold")
        if e["robot"]["action"] == "MOVE":
            ax.add_patch(plt.Rectangle((t, 0.15), 0.92, 0.35, color=INK, lw=0))
            ax.text(t + 0.46, 0.32, "MOVE", ha="center", va="center", fontsize=6.5, color="white")
    ax.set_yticks([5.45, 4.4, 2.6, 0.45])
    ax.set_yticklabels(["true zone (eval only)", "robot camera: resident at DESK", "robot camera: objects\n(tracker label:region)",
                        "reconstruction / robot"], fontsize=8)
    ax.set_xlim(0, len(H))
    ax.set_ylim(0, 6)
    ax.set_xlabel("household tick", fontsize=8, color=INK2)
    ax.set_title("S-Pause-visible p2 c4, History-v0, sg_full+recon: human, objects and the planning world all from robot RGB-D\n"
                 "(the held cube is invisible in the hand and reappears as T2; the MOVE is planned in the perceived world)",
                 fontsize=8.5, loc="left", color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax2 = f.add_subplot(gs[1])
    ax2.set_facecolor(SURF)
    tiers = [("privileged\nobjects+human vf\nplanning truth", lambda rid: V.get(rid.rsplit("|", 1)[0])),
             ("sg_human\n+ reconstructed\nplanning", lambda rid: L.get(rid.replace("sg_full+recon", "sg_human+recon"))),
             ("sg_full\n(all robot-side)\n+ reconstructed", lambda rid: F.get(rid))]
    rids = sorted(F)
    for i, rid in enumerate(rids):
        y = len(rids) - 1 - i
        nev = V.get(rid.split("|")[0] + "|Never|unaware")
        for j, (_, get) in enumerate(tiers):
            r = get(rid)
            if r is None:
                continue
            cl = pareto_class(pareto_vector(r["e0"]), pareto_vector(nev["e0"])) if nev else "neutral"
            col = {"harmful": "#d03b3b", "trade-off": "#fab219", "neutral": "#c3c2b7", "helpful": "#0ca30c"}[cl]
            ax2.add_patch(plt.Rectangle((j, y), 0.94, 0.86, color=col, lw=0))
            ax2.text(j + 0.47, y + 0.43, ",".join(str(m["tick"]) for m in r["moves"]) or "–", ha="center", va="center",
                     fontsize=7)
    ax2.set_xticks([j + 0.47 for j in range(3)])
    ax2.set_xticklabels([t for t, _ in tiers], fontsize=7.5)
    ax2.set_yticks([len(rids) - 1 - i + 0.43 for i in range(len(rids))])
    ax2.set_yticklabels([r.split("|")[0].split(":", 1)[1] + " · " + r.split("|")[1] for r in rids], fontsize=7)
    ax2.set_xlim(0, 3)
    ax2.set_ylim(0, len(rids))
    ax2.set_title("MOVE ticks per tier (colour = class vs matched Never; red harmful, amber trade-off, grey neutral)",
                  fontsize=8.5, loc="left", color=INK)
    for sp in ("top", "right", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    f.suptitle("V-SG  Closing the loop on the robot's own sensors: human (A5) + objects (A4) + planning world (reconstructed)",
               fontsize=11.5, x=0.01, ha="left", color=INK)
    f.text(0.01, 0.01, "Declared priors: empty-scene depth per view (calibration), DESK_FLOOR spot, shelf pose/boards, cube size, "
           "number of household objects. Truth used only by the evaluator. Idealized simulated RGB-D, proxy resident, 9 dev cases, "
           f"env seed 0, Unaware. 15/15 MOVEs full-MOVE; 18/18 runs identical to the sg_human+recon tier. App {a.sha}.",
           fontsize=7, color=INK2)
    a.out.mkdir(parents=True, exist_ok=True)
    f.savefig(a.out / "V-SG_sensor_grounded_loop.png", dpi=130, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
