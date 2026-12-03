"""W11 Phase II G7: render the Monday engineering deck (16:9 PDF + PNG pages) from verified assets only.
Every slide: one assertion headline, one primary visual (figure or a frame of an ACTUAL execution), <= 4 bullets,
footer = source + tier + claim scope. Storyboard / speaker notes live in slides/2026-12-07_phase2_storyboard.md.
  python experiments/w11/p2/make_deck.py --w11 <weeks/W11_*> --out <weeks/W11_*/slides/phase2_deck>
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

INK, INK2, ACC, SURF = "#0b0b0b", "#52514e", "#2a78d6", "#fcfcfb"


def slides(P2: Path):
    F, E, PR = P2 / "figures", P2 / "G6" / "gifs" / "episodes", P2 / "G5_prpl" / "gif_episodes"
    return [
        {"h": "Learner-ready Homeostasis: an activity-grounded household testbed",
         "s": "W11 Phase II engineering update · Ruby · 2026-12-07 · all numbers are simulated ($0), dev seeds only",
         "img": [E / "H_AA_cooking-future_A_ProbeMove_s100" / "frame_037.png"],
         "b": ["Goal of record (Tom, W07): a robot that puts things away WHEN and WHERE the resident wants, learned from limited observation",
               "This week: build the substrate such a learner needs — not the learner",
               "Human activities with real requirements · measurable human effort and preference burden · repeated households · PrplLab3D path"],
         "f": "Frame: actual embodied Shelf3D+ execution (P2/G6/gifs/episodes/H_AA_cooking-future_A_ProbeMove_s100)"},
        {"h": "Why the W11 diagnostic testbed was not enough for a learner",
         "s": "E0–E4 established that information exists; they could not host learning",
         "img": [F / "fig7_env_capabilities.png"], "layout": "text_left",
         "b": ["One active object, one episode per run, activities = durations, effort in counts (A4 + E0 components)",
               "No persistent household, no object/space requirements, no time model, no multi-object attribution",
               "Kept: frozen E0–E4 evidence and A4 evaluator (untouched); new protocol p2-v1 runs alongside",
               "Right: what each environment can physically do (verified only)"],
         "f": "Gap map: docs/2026-12-03_learner-ready_decision_brief.md §2 · capabilities: P2/G1A/REPORT.md, P2/REPORT.md §2"},
        {"h": "One engine, three worlds: private household → shared world → public robot memory → measurement",
         "s": "Every arrow is implemented code; the policy and belief never read the household column",
         "img": [F / "fig1_architecture_provenance.png"], "layout": "full",
         "b": [], "f": "CONCEPTUAL map of hh2 (experiments/w11/p2/hh2) · leakage: import + token tests (pytest 273/273)"},
        {"h": "The resident is a program over primitives; its reactions come from what it actually finds",
         "s": "Intentions are drawn once per household × episode (matched across robot policies); consequences are endogenous",
         "img": [F / "fig2_human_mechanism.png", E / "H_AA_reading-mug_Never_s100" / "frame_014.png"], "layout": "two",
         "b": [], "f": "hh2/resident.py, hh2/activity.py · right: actual embodied frame, Reading with a mug (GIF 01)"},
        {"h": "Reading: finish, pause-and-resume, fetch-a-mug and abandon from the same program",
         "s": "Book and mug are both participating objects; the mug is needed again (drink) after it is fetched",
         "img": [E / "H_AA_reading-finish_Never_s100" / "frame_012.png", E / "H_AA_reading-pause_resume_Never_s101" / "frame_033.png",
                 E / "H_BA_reading-pause_abandon_Never_s100" / "frame_013.png"], "layout": "three",
         "b": [], "f": "GIF 02 (P2/demo/GIF02_reading.gif) · actual embodied Shelf3D+ episodes · resident = hh2 engine, robot WAITs"},
        {"h": "Interrupted Cooking: the next step needs the spice again (A) or a clear preparation region (B)",
         "s": "Spice + bowl participate; clear region PREP is a footprint test; moving the still-needed bowl is not help",
         "img": [F / "fig3_programs.png"], "layout": "full",
         "b": [], "f": "CONCEPTUAL from hh2/activity.py · WORKTOP = floor preparation-zone proxy in Shelf3D+ (not a countertop) · GIF 03"},
        {"h": "The same physical MOVE costs 15.8 s of search + retrieval in future A and removes the clearing in future B",
         "s": "Human effort = executed find / retrieve / clear / recover intervals (W07 eq. 1); tidy-up is reported separately",
         "img": [F / "fig4_effort_intervals.png"], "layout": "full",
         "b": [], "f": "ACTUAL embodied Shelf3D+ traces, household H_AA, seed 100, ProbeMove = experimenter-chosen object (design probe) · GIF 04"},
        {"h": "Preference burden integrates exposure over the executed arrangement, only when no activity needs the object",
         "s": "D_h(X_t, c_t) = 1/|O| Σ g_t(o)·1[ℓ_t(o) ∉ Θ_h(o, c_t)] — set-valued, context-dependent; g_t from private activity state",
         "img": [F / "fig5_burden.png"], "layout": "full",
         "b": [], "f": "ACTUAL traces · M_h future B: 0.064 (WAIT) → 0.023 (same MOVE) · never derived from robot actions"},
        {"h": "Whether a correct MOVE saves effort depends on how the resident reacts to a missing object",
         "s": "The reaction decides whether robot WHERE errors cost effort (resident searches and repairs) or burden (they stay)",
         "img": [F / "figR_reaction_sensitivity.png"], "layout": "full",
         "b": [], "f": "T1 symbolic, calibrated coverage · P2/G4_oracle_capable/{search,trust}/meter_summary.json · 80 matched "
                      "scenarios per policy · declared reaction variants, no human data · tidy not in C_H (decided 12-03)"},
        {"h": "Repeated experience: households that look identical leave different, legitimate evidence",
         "s": "Persistent memory; WHERE separates for the spice, the book's L3:a put-backs are unseen from fixed poses; "
              "acting censors WHEN",
         "img": [F / "fig6_series_belief.png"], "layout": "full",
         "b": [], "f": "T1 symbolic, calibrated coverage = default (P2/G3_v2; = embodied 12/12); declared v1 in P2/G3 · "
                      "reference counts, not a learning method"},
        {"h": "PrplLab3D: the same engine runs in the simulated PRPL-lab kitchen with 29/29 strict robot MOVEs",
         "s": "Floor staging → counter LEFT / RIGHT verified; counter-sourced picks unsupported after two repairs",
         "img": [PR / "PRPL_H_AA_cooking-future_B_ProbeMove_s100" / "frame_031.png"], "layout": "img_left",
         "b": ["Capability audit first: floor→counter 9/9 strict; counter→counter 0/18 strict (non-selective plans, reverted steps)",
               "Slice: 36/36 episodes, 29/29 MOVEs strict (only target grasped, 0 mm others, 0 reverts)",
               "Same probe MOVE: future A −9.9…−13.9 s; future B ±0.5 s with burden −0.011…−0.085",
               "Limits: floor staging proxy; observation privileged; not a countertop cooking loop"],
         "f": "T2-prpl · P2/G1A/REPORT.md, P2/G5_prpl/slice_rows.json · GIF 05"},
        {"h": "Sensor-grounded reference: the W11 loop already decides from robot cameras alone",
         "s": "Re-rendered in the standard layout; reproduced byte-identically from the frozen run",
         "img": [P2 / "G6" / "gif06" / "frame_025.png"], "layout": "img_left",
         "b": ["Human from the A5 detector, objects from the A4 tracker on robot RGB-D; planning in the reconstructed world",
               "Reconstruction refuses on count mismatch → WAIT (ticks 3, 4, 5, 9): an engineering refusal, not a social decision",
               "Not yet integrated with the hh2 activity engine (next step)"],
         "f": "sg_full+recon, H0 S-Pause-visible, Immediate · P2/G6/gif06/receipt.json · GIF 06"},
        {"h": "What is verified, what is not, and the decisions we need",
         "s": "Engineering success ≠ scientific validation",
         "img": [F / "fig8_failure_modes.png"], "layout": "text_left",
         "b": ["Verified: activity engine, multi-object consequences, W07 meter, persistent households, Shelf3D+ loop, PrplLab3D slice",
               "Decided 12-03: tidy-up not in C_H; calibrated coverage = default symbolic tier; capability-aware privileged oracle",
               "Open: WHEN censoring as exploration? resident reaction model as a household dimension? PrplLab3D pick skill?",
               "Next: learner study on the reserved partition; sensor-grounded objects in hh2; PrplLab3D countertop pick skill",
               "Seconds are simulated and uncalibrated; resident is scripted; proxy has no collision model"],
         "f": "P2/REPORT.md §3–6 · docs/2026-12-03_phase2_evidence_dossier.md"},
        {"h": "Backup — tests, reproducibility and provenance", "s": "", "img": [], "layout": "text_only",
         "b": ["pytest 278/278 (251 legacy incl. G1/E0/E1/A5/sg-loop leakage + 27 Phase II) at app 7f9372e",
               "Frozen code untouched (diff vs f0974f1 outside p2 empty); GIF 00 and GIF 06 reproduce frozen runs byte-identically",
               "Embodied = symbolic for matched Cooking-B runs (C_H and M_h equal); reserved seeds 1000–1099 never opened",
               "Evaluator fix: MOVE baseline refreshed before each MOVE (bookkeeping; frozen evidence unaffected)"],
         "f": "P2/G6/pytest_full_7f9372e.txt, P2/G1B/receipt.json, P2/G6/gif06/receipt.json"},
        {"h": "Backup — meter detail (search resident): per-episode pairs and effort by category",
         "s": "Oracle here = original privileged oracle (also moves the bowl, which has no acceptable robot destination)",
         "img": [F / "figM_meter_pairs.png"], "layout": "full",
         "b": [], "f": "T1 · P2/G4/meter_rows.jsonl (= G4_v2, calibrated) · C_H+tidy diagnostic: Never 33.6 s vs oracle 29.0 s"},
        {"h": "Backup — TimeModel sensitivity and coverage calibration", "s": "", "img": [], "layout": "text_only",
         "b": ["ΔE_H(WaitK) = −18.1 s base; v_walk 0.7 → −21.0, 1.4 → −16.4; t_inspect 2 → −12.8, 8 → −28.3; handling 5 s → −20.4",
               "ΔM_h(WaitK) 0.049–0.050 in every variant; sign pattern unchanged",
               "Slot coverage (max seg px over 2 poses, τ 50): L3:a 39, L4:a 0 (not visible); L2 a/b/c 156/284/119 (visible)",
               "Declared v1 coverage was optimistic for slot a and pessimistic for L2; calibrated v2 = default since 12-03, v1 kept",
               "Trust resident: WaitK ΔE_H −6.5 … −14.9 s across the same TimeModel variants (sign unchanged)"],
         "f": "P2/G4/meter_summary.json · P2/G4_reaction_trust · configs/shelf3d_plus_p2_coverage.json (app) · P2/G3_v2"},
        {"h": "Backup — E0–E4 (Phase I) as motivation", "s": "", "img": [], "layout": "text_only",
         "b": ["E0: with an unaware resident no MOVE timing Pareto-helps (count-based) — Phase II reproduces the pattern in seconds",
               "E1: human-observation history removes premature MOVEs only in visible pauses (clock confound noted)",
               "E2/E3: put-backs reveal θ; awareness flips the sign of consequences",
               "Status: delegated overnight evidence, not yet reviewed by Ruby"],
         "f": "sessions/2026-12-02_overnight-final-report.md"},
    ]


def render(sl, k, n):
    fig = plt.figure(figsize=(13.333, 7.5), dpi=110)
    fig.patch.set_facecolor(SURF)
    fig.text(0.035, 0.925, "\n".join(textwrap.wrap(sl["h"], 78)), fontsize=21, fontweight="bold", color=INK, va="top")
    if sl.get("s"):
        fig.text(0.035, 0.80 if len(sl["h"]) > 78 else 0.85, sl["s"], fontsize=11.5, color=INK2, va="top")
    lay, imgs = sl.get("layout", "img_left"), [p for p in sl["img"] if Path(p).exists()]
    top = 0.76 if len(sl["h"]) > 78 else 0.81
    boxes = {"full": [(0.03, 0.08, 0.94, top - 0.10)], "img_left": [(0.03, 0.08, 0.58, top - 0.10)],
             "text_left": [(0.36, 0.06, 0.63, top - 0.05)], "two": [(0.0, 0.06, 0.60, top - 0.06), (0.60, 0.18, 0.39, top - 0.22)],
             "three": [(0.01 + i * 0.33, 0.2, 0.32, top - 0.3) for i in range(3)], "text_only": []}[lay]
    for (x, y, w, h), p in zip(boxes, imgs):
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(mpimg.imread(str(p)))
        ax.axis("off")
    if sl["b"]:
        x0, w = {"img_left": (0.64, 40), "text_left": (0.035, 34), "text_only": (0.06, 110)}.get(lay, (0.64, 40))
        y = top - 0.03
        for b in sl["b"]:
            lines = textwrap.wrap(b, w)
            fig.text(x0, y, "•  " + "\n    ".join(lines), fontsize=13 if lay == "text_only" else 12, color=INK, va="top")
            y -= 0.032 * len(lines) + 0.035
    fig.text(0.035, 0.025, "\n".join(textwrap.wrap(sl["f"], 175)), fontsize=8.5, color=INK2)
    fig.text(0.965, 0.025, f"{k}/{n}", fontsize=9, color=INK2, ha="right")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    S = slides(a.w11 / "experiments" / "P2")
    a.out.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for s in S for p in s["img"] if not Path(p).exists()]
    with PdfPages(a.out / "2026-12-07_phase2_deck.pdf") as pdf:
        for k, s in enumerate(S, 1):
            fig = render(s, k, len(S))
            pdf.savefig(fig)
            fig.savefig(a.out / f"slide_{k:02d}.png", dpi=80)
            plt.close(fig)
    print("slides", len(S), "missing assets", missing)


if __name__ == "__main__":
    main()
