"""W11 Phase III WP2: regenerate the demonstration suite as HD MP4 (+ GIF previews) from re-run development rollouts.
Each segment = one embodied hh2 episode re-run under the CURRENT code with the recorded P2 configuration (household,
program, variant, policy, seed); its outcome is checked against the frozen P2 episode summary when one exists
(C_H, M_h, intentions sha, MOVE list) -> `repro` field. Episodes run in their own processes WITHOUT the EGL plugin;
rendering runs in separate processes WITH it (record-then-render). Title cards use the same encoder settings, so the
segments are joined with the concat demuxer (stream copy, no re-encode).
  python experiments/w11/p3/hdvideo/make_suite.py --out <dir> [--only V03 ...] [--jobs 3]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
APP = HERE.parents[3]
PY = sys.executable
P2DEMO = Path("/home/robin/Ruby/homeostasis-workspace/weeks/W11_2026-12-07_closing-the-human-loop/experiments/P2/G6/gifs/"
              "episodes")
sys.path.insert(0, str(HERE))
from render import BG, MUTED, WHITE, font  # noqa: E402

S3 = ("shelf3d", None, None)
PC = ("prpl_counter", "prpl_lab3d_p3_counter", "households_prpl_p3_counter")
SUITE = {
    "V01_human_mechanism": ("Human mechanism: Reading with a mug", [
        (S3, "H_AA", "reading", "mug", "Never", 100, "navigate · inspect · take · carry · use · park · fetch a 2nd object")]),
    "V02_reading": ("Reading: three household timelines", [
        (S3, "H_AA", "reading", "finish", "Never", 100, "A: read and finish in one sitting"),
        (S3, "H_AA", "reading", "pause_resume", "Never", 101, "B: park the book, pause away, resume"),
        (S3, "H_BA", "reading", "pause_abandon", "Never", 100, "C: park the book, never come back")]),
    "V03_cooking": ("Interrupted Cooking: two futures, robot waits", [
        (S3, "H_AA", "cooking", "future_A", "Never", 100, "future A: the resident returns and needs the spice"),
        (S3, "H_AA", "cooking", "future_B", "Never", 100, "future B: the next step needs the PREP region clear")]),
    "V04_consequences": ("Same robot MOVE, two futures", [
        (S3, "H_AA", "cooking", "future_A", "ProbeMove", 100, "MOVE spice -> shelf, future A (spice needed again)"),
        (S3, "H_AA", "cooking", "future_B", "ProbeMove", 100, "MOVE spice -> shelf, future B (PREP must be clear)")]),
    "V05_prpl_countertop": ("PrplLab3D: cooking on the real countertop", [
        (PC, "H_AA", "cooking", "future_B", "Never", 100, "robot WAITs; resident clears the prep counter herself"),
        (PC, "H_AA", "cooking", "future_B", "ProbeMove", 100, "robot moves the spice prep counter -> side counter"),
        (PC, "H_AA", "cooking", "future_A", "ProbeMove", 100, "same MOVE when the spice is needed again")]),
}


def sh(cmd, log):
    with open(log, "a") as f:
        import os
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=APP,
                           env={**os.environ, "PYTHONPATH": str(APP / "src")})
    return r.returncode


def card(path: Path, title: str, lines: list[str], foot: str, secs=3.0):
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    d.text((120, 300), title, font=font(60, True), fill=WHITE)
    y = 420
    for ln in lines:
        d.text((120, y), ln, font=font(34), fill=WHITE)
        y += 58
    d.text((120, 960), foot, font=font(24), fill=MUTED)
    png = path.with_suffix(".png")
    im.save(png)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", str(secs), "-i", str(png), "-r", "30",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", str(path)], check=True)
    png.unlink()


def repro(summary: dict, tag_p2: str) -> dict:
    f = P2DEMO / tag_p2 / "summary_embodied.json"
    if not f.exists():
        return {"frozen_reference": None}
    ref = json.loads(f.read_text())
    keys = {"C_H_s": (summary["effort"]["C_H_s"], ref["effort"]["C_H_s"]),
            "M_h": (summary["burden"]["M_h"], ref["burden"]["M_h"]),
            "intentions_sha": (summary["intentions_sha"], ref["intentions_sha"]),
            "moves": ([(m["target"], m["dest"], m["completion"]) for m in summary["moves"]],
                      [(m["target"], m["dest"], m["completion"]) for m in ref["moves"]])}
    return {"frozen_reference": str(f), "identical": all(a == b for a, b in keys.values()),
            "fields": {k: {"now": a, "frozen": b} for k, (a, b) in keys.items()}}


def segment(out: Path, spec, modes):
    (env, binding, hh), h, prog, var, pol, seed, desc = spec
    tag = f"{env}_{h}_{prog}-{var}_{pol}_s{seed}"
    d = out / "episodes"
    tr = d / tag / "trace.pkl"
    log = out / "logs" / f"{tag}.log"
    if not tr.exists():
        cmd = [PY, str(HERE / "run_trace.py"), "--env", env, "--household", h, "--program", prog, "--variant", var,
               "--policy", pol, "--seed", str(seed), "--out", str(d)]
        sh(cmd, log)
    summ = json.loads((d / tag / "summary_trace.json").read_text())
    res = {"tag": tag, "trace": str(tr), "desc": desc, "repro": repro(summ, f"{h}_{prog}-{var}_{pol}_s{seed}"),
           "C_H_s": summ["effort"]["C_H_s"], "M_h": summ["burden"]["M_h"],
           "moves": [(m["target"], m["dest"], m["completion"], m.get("full_move_strict")) for m in summ["moves"]]}
    for m in modes:
        mp4 = out / "segments" / f"{tag}_{m}.mp4"
        if not mp4.exists():
            sh([PY, str(HERE / "render.py"), "--trace", str(tr), "--mode", m, "--out", str(mp4)], log)
        res[m] = str(mp4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["presentation", "inspection"])
    a = ap.parse_args()
    for sub in ("episodes", "segments", "logs", "cards"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", str(APP), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    todo = [(name, k, spec) for name, (_, specs) in SUITE.items() if not a.only or name in a.only
            for k, spec in enumerate(specs)]
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda x: (x[0], x[1], segment(a.out, x[2], a.modes)), todo))
    manifest = {"code_sha": sha, "videos": {}}
    for name, (title, specs) in SUITE.items():
        segs = [r for (n, k, r) in sorted(results, key=lambda z: (z[0], z[1])) if n == name]
        if not segs:
            continue
        for m in a.modes:
            parts = []
            c0 = a.out / "cards" / f"{name}_title_{m}.mp4"
            card(c0, title, [f"{len(segs)} episode(s) · hh2 p2-v1 · app {sha}"],
                 "simulated household seconds (declared TimeModel) · scripted resident · planning privileged")
            parts.append(c0)
            for k, (spec, r) in enumerate(zip(specs, segs)):
                (env, *_), h, prog, var, pol, seed, desc = spec
                ck = a.out / "cards" / f"{name}_{k}_{m}.mp4"
                card(ck, desc, [f"household {h} · seed {seed} · policy {pol} · env {env}",
                                f"outcome: C_H {r['C_H_s']} s · M_h {r['M_h']:.4f} · MOVEs {r['moves'] or 'none'}"],
                     f"trace {Path(r['trace']).parent.name}", secs=2.5)
                parts += [ck, Path(r[m])]
            lst = a.out / "cards" / f"{name}_{m}.txt"
            lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
            mp4 = a.out / f"{name}_{m}.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c",
                            "copy", "-movflags", "+faststart", str(mp4)], check=True)
            if m == "presentation":
                sys.path.insert(0, str(HERE))
                from render import make_gif
                make_gif(mp4)
        manifest["videos"][name] = {"title": title, "segments": segs,
                                    "files": {m: str(a.out / f"{name}_{m}.mp4") for m in a.modes}}
        print(name, json.dumps({"segments": [(s["tag"], s["repro"].get("identical")) for s in segs]}), flush=True)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
