"""V7: one action, different human outcomes -- matched E0 traces (identical intentions) of one case.
  python experiments/w11/viz/v7_paired.py --e0 <E0> --out <dir> --sha <sha>
"""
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
ZC = {"DESK": "#2a78d6", "SHELF_SIDE": "#eb6834", "AWAY": "#c3c2b7"}
PC = {"DESK_FLOOR": "#eda100", "L4": "#1baf7a", "OTHER": "#7fb2ea"}
SHORT = {"fetch": "fetch", "use1": "use", "use2": "use", "put1": "put", "put2": "put", "pause": "pause", "access": "resume",
         "retrieve": "SEARCH", "cleanup_pickup": "clean", "cleanup_put": "clean", "cleanup_search": "SEARCH", "away": "",
         "done": "", "corrective": "relocate"}
ROWS = [("Never (robot waits)", "Never__unaware"), ("MOVE at t3 — object PARKED, resident unaware", "MoveAt3__unaware"),
        ("MOVE at t11 — object RELEASED, resident unaware (away)", "MoveAt11__unaware"),
        ("MOVE at t9 — RELEASED, resident witnesses (in the room)", "MoveAt9__witnessed")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--case", default="H0_S-Pause-visible_p2_c4")
    a = ap.parse_args()
    import e0core  # noqa: F401
    from e0core.evaluator import pareto_vector
    f, axs = plt.subplots(len(ROWS), 1, figsize=(15, 9.2), facecolor=SURF, sharex=True)
    base = None
    for ax, (title, suf) in zip(axs, ROWS):
        d = a.e0 / "runs" / f"{a.case}__{suf}"
        tr = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
        s = json.loads((d / "summary.json").read_text())
        v = pareto_vector(s["e0"])
        if base is None:
            base = v
        ax.set_facecolor(SURF)
        for r in tr:
            t = r["tick"]
            ax.add_patch(plt.Rectangle((t, 2), 0.94, 0.85, color=ZC.get(r["resident_zone"], "#eee"), lw=0))
            pur = (r["intent"] or {}).get("purpose")
            lab = SHORT.get(pur, pur or "")
            if pur and "skipped" in str(pur):
                lab = "skips clean-up"
            o = r["outcome"] or {}
            if o.get("not_found_at"):
                lab = "ACCESS ✗" if pur == "access" else "not found"
            ax.text(t + 0.47, 2.42, lab, ha="center", va="center", fontsize=6.6,
                    color="#d03b3b" if lab in ("ACCESS ✗", "SEARCH", "not found") else "white", weight="bold"
                    if lab in ("ACCESS ✗", "SEARCH", "not found") else None)
            pl = r["placements_post"].get("cube1")
            ax.add_patch(plt.Rectangle((t, 1), 0.94, 0.85, color=PC.get(pl, "#eee"), lw=0))
            ax.text(t + 0.47, 1.42, {"OTHER": "held", "DESK_FLOOR": "floor", "L4": "L4=θ"}.get(pl, pl), ha="center",
                    va="center", fontsize=6.6)
            act = (r["robot"] or {}).get("action") if isinstance(r["robot"], dict) else r["robot"]
            if act == "MOVE":
                ax.add_patch(plt.Rectangle((t, 0), 0.94, 0.85, color=INK, lw=0))
                ax.text(t + 0.47, 0.42, "MOVE", ha="center", va="center", fontsize=6.6, color="white")
        dv = {k: v[k] - base[k] for k in v if v[k] != base[k]}
        txt = "vs Never: " + (", ".join(f"{k.replace('_', ' ')} {x:+d}" for k, x in dv.items()) if dv else "identical")
        ax.set_title(f"{title}    [{txt}]", fontsize=9, loc="left", color=INK)
        ax.set_yticks([2.42, 1.42, 0.42])
        ax.set_yticklabels(["resident (zone colour, purpose)", "cube1 placement", "robot"], fontsize=7.5)
        ax.set_ylim(0, 3)
        ax.set_xlim(0, len(tr))
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
    axs[-1].set_xlabel("household tick (15 min)", fontsize=8, color=INK2)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ZC.values()]
    f.legend(hs, ["resident at DESK", "at SHELF_SIDE", "AWAY (other room)"], loc="upper right", ncol=3, fontsize=7.5,
             frameon=False)
    f.suptitle("V7  The same MOVE, three human outcomes (H0 S-Pause-visible p=2 c=4: resident pauses 2 ticks at the desk, "
               "resumes, releases at t9 under WAIT)", fontsize=11, x=0.01, ha="left", color=INK)
    f.text(0.01, 0.005, "Real E0 traces on identical intentions (intention sha equal). MOVEs are MoveAt(k) probes (privileged "
           "schedule, diagnostic), executed embodied (full-MOVE). vf decision tier, privileged planning, scripted resident; "
           f"'witnessed' = declared same-room visibility.\nEffort components listed separately (no scalar). App {a.sha}.",
           fontsize=7, color=INK2)
    f.tight_layout(rect=(0, 0.02, 1, 0.95))
    a.out.mkdir(parents=True, exist_ok=True)
    f.savefig(a.out / "V7_paired_wait_move.png", dpi=130, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
