"""W11 Phase III WP2: media inventory. Runs frame-level QA on every final MP4, records sha256 / size / format / cadence,
source traces, code SHA, tier, claim and limits, copies the pushed subset (presentation MP4s, selected inspection MP4s,
GIF06 v2, keyframes) into the workspace media folder, and lists local-only assets (GIF previews, other inspection
MP4s) with stable paths + checksums.
  python experiments/w11/p3/hdvideo/media_manifest.py --dest <weeks/W11_*/experiments/P3/media>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qa import probe, stats  # noqa: E402

RUNS = HERE.parents[0] / "runs"
META = {
    "V01_human_mechanism": ("T2 Shelf3D+ vf observation · privileged planning", "resident primitives (navigate, inspect, take, carry, use, park, fetch 2nd object) from actual execution", "scripted resident; visual-only proxy; simulated seconds"),
    "V02_reading": ("T2 vf · privileged planning", "three Reading timelines (finish, pause-resume, abandon) with a passive robot", "scripted; 3 episodes"),
    "V03_cooking": ("T2 vf · privileged planning", "Interrupted Cooking futures A/B with a passive robot", "scripted futures"),
    "V04_consequences": ("T2 vf · privileged planning", "the same MOVE (spice → shelf) costs retrieval in future A and saves clearing in future B", "probe policy (experimenter-chosen object)"),
    "V05_prpl_countertop": ("T2-prpl-counter · privileged observation + planning", "cooking on the real PrplLab3D countertop; strict counter→counter MOVEs", "privileged; cube proxies"),
    "V06_sensor_loop": ("T3-sg (sensor-derived observation, reconstructed planning) vs T2 vf/privileged", "complete sensor-derived observation → reconstructed planning → strict MOVE → resident reaction", "one case; lookalike cubes; calibration step privileged"),
    "V07_wp5_sequential": ("T2 vf · privileged reference policy", "candidate scenario: leftovers cost 29.5 s clearing; the reference avoids it", "candidate scenario; reaction trust; privileged oracle"),
    "V08_countertop_move": ("T2-prpl-counter · privileged", "one strict counter→counter MOVE inside the hh2 loop", "privileged planning"),
    "GIF06_v2_sensor_grounded_loop": ("T2 sg_full+recon (Phase I)", "Phase I reference sensor loop, provenance text no longer truncated", "native 1400×750; sparse source frames"),
}
PUSH_INSPECTION = {"V06_sensor_loop", "V08_countertop_move"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    (a.dest / "keyframes").mkdir(exist_ok=True)
    suite = json.loads((RUNS / "suite" / "manifest.json").read_text())
    extras = {}
    for f in (RUNS / "extra").glob("manifest_*.json"):
        extras.update(json.loads(f.read_text())["videos"])
    vids = []
    for name in META:
        for mode in ("presentation", "inspection"):
            if name.startswith("GIF06"):
                if mode != "presentation":
                    continue
                p = RUNS / "gif06_v2" / "GIF06_v2_sensor_grounded_loop.mp4"
                traces, sha_code = ["re-run of Phase I case H0:S-Pause-visible:p2:c4 (Immediate), sg_full+recon"], "dc4d540"
            elif name in suite["videos"]:
                p = RUNS / "suite" / f"{name}_{mode}.mp4"
                segs = suite["videos"][name]["segments"]
                traces = [s["trace"] for s in segs]
                sha_code = suite["code_sha"]
                repro = [{"tag": s["tag"], **({"identical_to_frozen_P2": s["repro"].get("identical")} if s["repro"].get(
                    "frozen_reference") else {"vs_stageF": s["repro"].get("vs_stageF_matrix")})} for s in segs]
            elif name in extras and mode in extras[name]:
                p = Path(extras[name][mode]["mp4"])
                traces, sha_code, repro = extras[name][mode]["traces"], None, None
            else:
                continue
            if not p.exists():
                continue
            q = {"probe": probe(p), "frames": stats(p)}
            push = mode == "presentation" or name in PUSH_INSPECTION
            rec = {"name": name, "mode": mode, "path_local": str(p), "sha256": sha(p), "pushed": push,
                   "source_traces": traces, "code_sha_render": sha_code, "tier": META[name][0], "claim": META[name][1],
                   "limits": META[name][2], "qa": q,
                   "qa_status": "machine QA (decoded: format, cadence, holds) + agent frame inspection; no human visual QA"}
            if name in suite["videos"]:
                rec["reproduction"] = repro
            gif = p.with_suffix(".gif")
            if gif.exists():
                rec["gif_preview_local"] = {"path": str(gif), "sha256": sha(gif), "MB": round(gif.stat().st_size / 1e6, 2)}
            if push:
                shutil.copy2(p, a.dest / p.name)
                rec["path_pushed"] = f"media/{p.name}"
            vids.append(rec)
            print(name, mode, q["probe"]["width"], q["probe"]["height"], round(q["probe"]["duration_s"], 1),
                  q["frames"]["median_distinct_fps_in_motion"], q["frames"]["longest_hold_s"], push, flush=True)
    g06 = RUNS / "gif06_v2" / "GIF06_v2_sensor_grounded_loop.gif"
    if g06.exists():
        shutil.copy2(g06, a.dest / g06.name)
    keys = sorted((RUNS / "suite" / "segments").glob("*presentation_key*.png")) + \
        sorted((RUNS / "extra" / "segments").glob("*_key*.png"))
    picked = [k for k in keys if any(s in k.name for s in ("future_B_ProbeMove_s100_presentation_key3",
                                                             "prpl_counter_H_AA_cooking-future_B_ProbeMove_s100_presentation_key2",
                                                             "sg_H_AA_cooking-future_B_WaitK_s100_inspection_key2",
                                                             "reading-mug_Never_s100_presentation_key1",
                                                             "seq-reading_then_cooking_Never_s107_presentation_key1",
                                                             "future_A_ProbeMove_s100_presentation_key3"))]
    for k in picked:
        shutil.copy2(k, a.dest / "keyframes" / k.name)
    man = {"generated_by": "experiments/w11/p3/hdvideo/media_manifest.py", "encoder": "libx264 preset slow CRF 18, "
           "yuv420p, constant 30 fps, +faststart; GIF previews 1280 px / 15 fps palettegen(diff)+paletteuse(bayer 4)",
           "videos": vids, "keyframes_pushed": [f"media/keyframes/{k.name}" for k in picked],
           "local_only_policy": "GIF previews (6-23 MB) and inspection MP4s except V06/V08 stay local (paths + sha256)"}
    (a.dest / "MEDIA_MANIFEST.json").write_text(json.dumps(man, indent=1, default=str))
    print("pushed MB", round(sum((a.dest / Path(v["path_pushed"]).name).stat().st_size for v in vids if v["pushed"]) / 1e6, 1))


if __name__ == "__main__":
    main()
