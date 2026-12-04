"""W11 Phase IV media manifest: one record per asset (path, sha256, size, source, code SHA, seed, tier, supported claim,
limits, encoding / playback transformation, machine-QA result, human visual QA status) + copy of the pushed subset.
  python experiments/w11/p4/media_manifest_p4.py --media experiments/w11/p4/runs/media --dest <weeks/W11_*/experiments/P4/media>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ENC = "libx264 preset slow CRF 18, yuv420p, constant 30 fps, native 1920x1080; holds by frame repetition (no interpolation)"
A = {
    "V1_observation_comparison.mp4": dict(
        source="obs_study timeline trace H_AA_s100_future_A (hh2 T1 run, Never) replayed in PrplLab3D; media_p4.py",
        seed=100, tier="REPLAY T3-prpl-sg sensor images (TinyRenderer, as calibrated) + EGL evaluator overview",
        claim="the same instant seen by onboard P_back/P_left wrist, external corner and ceiling cameras; per-frame "
              "detector outcomes (person / object instances) differ by viewpoint",
        limits="replay (not concurrent); per-frame detectors without tracking; distinct object colours declared; proxy "
               "visual-only", playback="10 moments × 3 s holds"),
    "V2_observation_motion_missed_events.mp4": dict(
        source="O1 routine legs P_back→P_left→P_right→P_left with declared kinematics; declared use-and-return micro-trace",
        seed=100, tier="REPLAY (robot teleported along the declared path, 15 samples per household second)",
        claim="observation needs robot motion (13 s between O1 views); a 20 s use-and-return between 60 s captures leaves "
              "identical snapshots; a 5 s external stream sees it",
        limits="replay with declared kinematics, not executed motion; interference proxies only",
        playback="motion at 1x household time; micro panel 9 s hold"),
    "V3_kitchen_scope.png": dict(source="PrplLab3D geometry + binding prpl_kitchen_p4 projected into an EGL view", seed=None,
                                 tier="geometry (declared regions)", claim="tested regions vs concepts; robot poses; "
                                 "declared external mounts; island candidate (render-only)",
                                 limits="island is a visibility concept, not manipulated", playback="still"),
    "V4_human_search_chains.png": dict(source="wp3_examples (K_AA s141), re-run T1", seed=141, tier="T1 symbolic",
                                       claim="complete action chains after a MOVE: wrong WHEN vs shared knowledge; frozen "
                                             "p2-v1 vs attr_v2", limits="resident memory evaluator-only; declared TimeModel",
                                       playback="still"),
    "V5_human_mechanism_card.png": dict(source="households_kitchen_p4.toml, hh2/activity.tea, Resident.expected_order "
                                               "(read at render time)", seed=None, tier="source code",
                                        claim="profile / program / search-context mechanism as implemented",
                                        limits="authored, not learned", playback="still"),
    "V6_pipeline_card.png": dict(source="wp2_controls P1 scene (spice prep, bowl park; distinct; seed 103), actual MOVE",
                                 seed=103, tier="T3-prpl-sg", claim="RGB-D → instances → local look → NaN-built vector "
                                 "ledger → BilevelPlanningAgent + CounterPick → strict MOVE", limits="privileged: "
                                 "background calibration, S0 identity, declared geometry; strict scoring on truth",
                                 playback="still"),
    "V6_sensor_prpl_clip.mp4": dict(source="pipeline card + runs/wp2/sens_distinct_cont_v1/sensor/prpl_counter_H_AA_cooking-future_B_ProbeMove_s100/trace.pkl (14–44 s); rendered from the identity-continuity v1 run; the final v2.2 run reproduces the same MOVE epoch, strict outcome, C_H and M_h (15/15 rows identical)",
                                    seed=100, tier="T3-prpl-sg sensor-derived (distinct appearance)",
                                    claim="sensor-derived MOVE executed strictly in the hh2 cooking loop; resident "
                                          "consequence", limits="see V6 card; P3 renderer idle compression",
                                    playback="card 6 s + 30 s presentation segment"),
    "V6_sensor_prpl_full.mp4": dict(source="pipeline card + full presentation render of the same (continuity v1) trace; outcome identical under v2.2", seed=100,
                                    tier="T3-prpl-sg", claim="complete episode", limits="as above",
                                    playback="card 8 s + full presentation (idle household time compressed, labelled)"),
    "V7_sparse_feedback_trace.png": dict(source="wp4 example trace (K_AA s140, Immediate, unaware, occasional)", seed=140,
                                         tier="T1 symbolic", claim="resident experience → explicit message → public event "
                                         "→ evidence record; implicit events kept apart", limits="candidate protocol fb-v1; "
                                         "declared probabilities", playback="still"),
    "V9_matched_pairs_grid.mp4": dict(source="runs/wp2/priv Never + runs/wp2/sens_distinct_cont_v1 ProbeMove traces, H_AA s100 futures A/B (outcomes identical under continuity v2.2)",
                                      seed=100, tier="Never: privileged run (no MOVE); MOVE: T3-prpl-sg",
                                      claim="same physical MOVE, opposite effort consequence (future A −7.0 s, B +2.0 s)",
                                      limits="quadrants not time-synchronised (independent idle compression, stated in the "
                                             "card)", playback="2×2 at 960×540 each + 6 s outcome card"),
}
# V8 (deployment) = figP4_6; V9 plots = figP4_5 (+ V9 grid video above)
FIGS = ["figP4_1_static_observability.png", "figP4_2_observability_ladder_lookalike.png",
        "figP4_2_observability_ladder_distinct.png", "figP4_3_observation_cost_lookalike.png",
        "figP4_3_observation_cost_distinct.png", "figP4_4_search_hypothesis_two_session.png",
        "figP4_5_effort_burden_probes.png", "figP4_6_deployment_days.png", "figP4_7_feedback_funnel.png"]


def main(media: Path, dest: Path, figs: Path):
    code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    qa = {}
    if (media / "qa_p4.json").exists():
        qa = json.loads((media / "qa_p4.json").read_text())        # {file name: {probe, frames, sha256}} (p3 qa.py)
    dest.mkdir(parents=True, exist_ok=True)
    recs = []
    for name, meta in A.items():
        p = media / name
        if not p.exists():
            recs.append({"asset": name, "status": "MISSING"})
            continue
        shutil.copy(p, dest / name)
        recs.append({"asset": name, "path": f"experiments/P4/media/{name}", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "bytes": p.stat().st_size, "code_sha": code, **meta,
                     "encoding": ENC if name.endswith(".mp4") else "PNG 1920x1080",
                     "machine_qa": qa.get(name, "see qa_p4.json" if name.endswith(".mp4") else "rendered + inspected by "
                                          "the agent"), "human_visual_qa": "NOT DONE (Ruby has not reviewed)"})
    kf = media / "keyframes"
    if kf.exists():
        (dest / "keyframes").mkdir(exist_ok=True)
        for f in sorted(kf.glob("V*.png")):
            shutil.copy(f, dest / "keyframes" / f.name)
    for f in FIGS:
        if (figs / f).exists():
            recs.append({"asset": f, "path": f"experiments/P4/figures/{f}", "sha256": hashlib.sha256((figs / f).read_bytes()).hexdigest(),
                         "code_sha": code, "tier": "figure from run outputs (figures_p4.py)", "human_visual_qa": "NOT DONE"})
    local = [f.name for f in media.glob("*.mp4") if f.name not in A]
    (dest / "MEDIA_MANIFEST.json").write_text(json.dumps({"code_sha": code, "assets": recs,
                                                          "local_only_complete_videos": sorted(local),
                                                          "local_dir": str(media)}, indent=1))
    print(len(recs), "records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--figs", type=Path, default=Path("experiments/w11/p4/runs/figures"))
    a = ap.parse_args()
    main(a.media, a.dest, a.figs)
