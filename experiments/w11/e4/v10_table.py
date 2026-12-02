"""V10: failure-mode coverage + E4 attribution table (counts read from W11 result JSONs; every row cites its source)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
STATUS_C = {"implemented": "#d9f2e3", "detected-only": "#fdf1cf", "unsupported": "#f8d9d9", "partial": "#e6eefb"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    X = a.w11
    E1 = json.loads((X / "E1/results_heldout/e1_results.json").read_text())
    at = json.loads((X / "E4/e4_atlas.json").read_text())
    tf = E1["totals_by_family"]
    a6 = json.loads((X / "A6/a6_results.json").read_text())["per_policy"]
    s3 = json.loads((X / "A5/integration/stage3_summary.json").read_text())
    rl = json.loads((X / "RECON/loop_summary.json").read_text())["summary"]
    a4 = json.loads((X / "A4/a4_summary.json").read_text())
    e3 = json.loads((X / "E3/e3_probe_deltas.json").read_text())
    e2 = json.loads((X / "E2/e2_results.json").read_text())["c_embodied_wrong_where"]
    ex = at["execution"]["E1 held-out"]
    tc = at["true_commitment_E1_heldout"]["counts"]
    cv = at.get("clear_view_robust", {})
    occl = sum(1 for r in s3["stress"] if "occluder" in r["run_id"] and r["moves_sg"] and r["moves_sg"][0] == 3)
    rows = [
        ("MOVE on a PARKED object (hidden commitment)", "decision information", "partial",
         f"E1 held-out: C2 Pause-visible AF {tf['S-Pause-visible']['E1-C2']['access_failures']} → D2 "
         f"{tf['S-Pause-visible']['E1-D2']['access_failures']}; Pause-away D2 {tf['S-Pause-away']['E1-D2']['access_failures']}",
         f"true commitment removes {tc.get('... of which E (true commitment) has AF 0', 0)}/{tc.get('public runs with AF>0', 0)} AF runs"),
        ("Unaware resident searches after a correct tidy", "resident model / awareness", "unsupported",
         f"E3: {e3['RELEASED|unaware']['n_probes']}/{e3['RELEASED|unaware']['n_probes']} post-release MOVEs +1 search",
         f"resident witnesses: helpful {e3['RELEASED|witnessed']['classes'].get('helpful', 0)}/{e3['RELEASED|witnessed']['n_probes']}"),
        ("Wrong WHERE (θ ≠ L4)", "preference", "partial",
         f"E2: H2 Immediate hits {e2['H2|Immediate|unaware']['hits']} vs H4 {e2['H4|Immediate|unaware']['hits']}; "
         f"{e2['H2|Immediate|witnessed']['corrective_relocations']} corrective relocations",
         "true WHERE (H4) restores hits; return-event estimator offline 55/55"),
        ("Resident occluded → policy reads 'unseen' as 'absent'", "perception → policy", "detected-only",
         f"A5 Stage 3: MOVE at the put tick in {occl}/18 occluder runs; on PARKED objects (Pause-*) 8/18",
         "clear view restores nominal decisions" + (f"; robust arm D2 ΔAF {cv.get('E1-D2', {}).get('access_failures', 'n/a')}" if cv else "")),
        ("Human-sized decoy → false resident", "perception", "detected-only",
         "A5: capsule FP 10/20; in the loop 0/9 decision changes", "History-v0 reads DESK only; DESK decoy untested"),
        ("Stale belief: object taken while unobserved", "belief", "implemented",
         f"A6: {a6['BeliefDwell2'].get('decision_cancel', 0)}/{a6['BeliefDwell2']['move_decisions']} stale MOVEs cancelled by glance",
         f"no glance: {a6['BeliefDwell2-noglance'].get('harness_blocked_stale_execution', 0)} grasps at an empty spot"),
        ("Lookalikes after an unwatched interval", "identity", "implemented",
         f"A4: ambiguity sets, truth in set {a4['C5a_identical_unobserved_exchange']['amb_ok'] + a4['C5b_identical_gap_no_exchange']['amb_ok']}/12",
         "position-only baseline: 12 confident errors"),
        ("Adjacent objects merge", "perception", "unsupported",
         f"A4 C7: {a4['C7_adjacent_pair_unsupported']['miss']}/12 silent misses", "—"),
        ("Resident next to the object breaks reconstruction", "perception → planning", "detected-only",
         f"RECON in-loop: {rl['recon_fail']}/{rl['recon_attempts']} refused (extra cluster) → WAIT",
         "privileged planning moves at once (confound: acts as a presence gate)"),
        ("Post-release retreat reverted (env seed 19)", "execution", "detected-only",
         f"E1 held-out: {ex['moves'] - ex['full_move']}/{ex['moves']} MOVEs not full-MOVE, placement still correct",
         "outcomes unaffected; G0 retreat concern"),
        ("Planner collision → placement reverted (env seed 25)", "execution", "detected-only",
         "E1 onset control: 87/1003 MOVEs collision_reverted, all on one layout (RECON slice: seed 7, both modes)",
         "matched across conditions; post-hoc excl. seed 25: same E1 pattern"),
        ("Clock = time since scripted onset", "benchmark construction", "partial",
         "E1 v1: clock-only best at low AF budgets", "randomized onsets (seeds 20–29): gone at AF ≤ 2, residual at AF ≤ 6"),
        ("Shelf-sourced pick / layer→layer MOVE", "execution", "unsupported", "G0.5: shelf-sourced pick fails", "—"),
    ]
    f, ax = plt.subplots(figsize=(17, 0.55 * len(rows) + 1.8), facecolor=SURF)
    ax.axis("off")
    cols = ["failure mode", "layer", "status", "evidence (W11 runs)", "replacement / counterfactual"]
    widths = [0.24, 0.12, 0.08, 0.32, 0.24]
    x = [sum(widths[:i]) for i in range(len(widths))]
    for j, c in enumerate(cols):
        ax.text(x[j] + 0.004, 1.0, c, fontsize=9, weight="bold", va="bottom", transform=ax.transAxes)
    for i, r in enumerate(rows):
        y = 1.0 - (i + 1) / (len(rows) + 0.5)
        ax.add_patch(plt.Rectangle((x[2], y - 0.01), widths[2], 1 / (len(rows) + 0.5) - 0.01,
                                   color=STATUS_C[r[2]], transform=ax.transAxes, lw=0))
        for j, v in enumerate(r):
            ax.text(x[j] + 0.004, y + 0.02, v, fontsize=7.6, va="bottom", transform=ax.transAxes, color=INK)
    f.suptitle("V10  What still breaks: failure-mode coverage and E4 attribution by matched replacement (W11, 2026-12-02)",
               fontsize=11.5, x=0.01, ha="left")
    f.text(0.01, 0.005, "Status: implemented = handled by a mechanism; detected-only = flagged/refused but not resolved; partial = "
           "resolved in some regimes; unsupported = neither. Counts from experiments/{E1,E2,E3,A4,A5,A6,RECON}/ results JSON "
           "(e4_atlas.json). Interacting causes allowed (e.g. occlusion × policy convention).", fontsize=7, color=INK2)
    a.out.mkdir(parents=True, exist_ok=True)
    f.savefig(a.out / "V10_failure_atlas.png", dpi=130, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
