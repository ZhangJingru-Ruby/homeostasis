"""W11 Phase III WP2: extra HD videos from EXISTING Phase III traces (no re-run): V06 sensor-derived hh2 loop (matched
vf/privileged vs sg/reconstructed), V07 WP5 paired consequence (Never vs privileged reference), V08 countertop MOVE
(PrplLab3D, stage F). Same encoder settings as make_suite (concat by stream copy).
  python experiments/w11/p3/hdvideo/make_extra.py --out <dir> --spec V06|V07|V08 ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_suite import APP, PY, card, sh  # noqa: E402
from render import make_gif  # noqa: E402

RUNS = APP / "experiments" / "w11" / "p3" / "runs"
SPECS = {
    "V06_sensor_loop": ("Sensor-derived observation → reconstructed planning → MOVE", [
        (RUNS / "wp3_sg/vf/shelf3d_H_AA_cooking-future_B_WaitK_s100/trace.pkl",
         "reference: vf observation (sim identity) + PRIVILEGED planning", ["presentation"]),
        (RUNS / "wp3_sg/sg/shelf3d_sg_H_AA_cooking-future_B_WaitK_s100/trace.pkl",
         "same household + intentions: SENSOR-DERIVED observation + RECONSTRUCTED planning", ["presentation", "inspection"])]),
    "V07_wp5_sequential": ("Leftovers on the worktop: who clears them? (candidate scenario)", [
        (RUNS / "wp5_demo/shelf3d_H_BB_seq-reading_then_cooking_Never_s107/trace.pkl",
         "robot WAITs: the resident clears two leftovers before cooking (29.5 s clear)", ["presentation"]),
        (RUNS / "wp5_demo/shelf3d_H_BB_seq-reading_then_cooking_OracleRelease-capable_s107/trace.pkl",
         "privileged reference puts leftovers away earlier: no clearing (reaction: trust)", ["presentation"])]),
    "V08_countertop_move": ("PrplLab3D: counter → counter MOVE inside the cooking loop", [
        (RUNS / "wp1_F_matrix/prpl_counter_H_AA_cooking-future_B_ProbeMove_s101/trace.pkl",
         "spice: prep counter → side counter (CounterPick + region place, strict)", ["presentation", "inspection"])]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec", nargs="+", default=list(SPECS))
    a = ap.parse_args()
    for sub in ("segments", "logs", "cards"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", str(APP), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = {}
    for name in a.spec:
        title, segs = SPECS[name]
        modes = sorted({m for *_, ms in segs for m in ms})
        for m in modes:
            parts = []
            c0 = a.out / "cards" / f"{name}_title_{m}.mp4"
            card(c0, title, [f"app {sha} · traces from Phase III runs (no re-run)"],
                 "simulated household seconds · scripted resident · labels: ROBOT = robot-visible, EVAL = evaluator-only")
            parts.append(c0)
            for k, (tr, desc, ms) in enumerate(segs):
                if m not in ms:
                    continue
                summ = json.loads((tr.parent / "summary_trace.json").read_text())
                ck = a.out / "cards" / f"{name}_{k}_{m}.mp4"
                card(ck, desc, [f"{tr.parent.name}",
                                f"outcome: C_H {summ['effort']['C_H_s']} s · M_h {summ['burden']['M_h']:.4f} · "
                                f"MOVEs {[(x['target'], x['dest'], x.get('full_move_strict')) for x in summ['moves']] or 'none'}"],
                     f"observer: {summ['observer_tier'][:110]}", secs=3.0)
                seg = a.out / "segments" / f"{tr.parent.name}_{m}.mp4"
                if not seg.exists():
                    sh([PY, str(HERE / "render.py"), "--trace", str(tr), "--mode", m, "--out", str(seg)],
                       a.out / "logs" / f"{name}.log")
                parts += [ck, seg]
            lst = a.out / "cards" / f"{name}_{m}.txt"
            lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
            mp4 = a.out / f"{name}_{m}.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c",
                            "copy", "-movflags", "+faststart", str(mp4)], check=True)
            if m == "presentation":
                make_gif(mp4)
            man.setdefault(name, {})[m] = {"mp4": str(mp4), "traces": [str(t) for t, _, ms in segs if m in ms]}
        print(name, json.dumps(man[name]), flush=True)
    (a.out / f"manifest_{'_'.join(a.spec)}.json").write_text(json.dumps({"code_sha": sha, "videos": man}, indent=1))


if __name__ == "__main__":
    main()
