"""W11 Phase IV media: V1 observation comparison, V2 observation motion + missed events, V3 kitchen scope (REPLAY renders).

Two render passes in separate processes (EGL hardware rendering changes the images, so the robot-side panels must use
the same TinyRenderer images the observer was calibrated on):
  sensor    TinyRenderer: the robot's / external sensor images at each moment + PER-FRAME detector overlays (A4 instance
            boxes from depth-background clusters, A5 person decision for this single view; no tracking)
  overview  EGL: evaluator third-person views (1280x720 native) at the same moments; V3 annotated scope view
  compose   PIL canvas 1920x1080 -> H.264 (libx264, CRF 18, yuv420p, constant 30 fps; durations by frame repetition,
            no interpolation); keyframes saved as PNG
All moments come from the recorded hh2 trace (timeline JSON of obs_study.py) or the declared micro-trace; robot motion in
V2 is REPLAY with declared kinematics (teleported per frame), not executed motion. Proxy is visual only.
  python experiments/w11/p4/media_p4.py --runs experiments/w11/p4/runs --out <media dir> --part sensor|overview|compose
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kitchen_rig as kr  # noqa: E402
import obs_configs as oc  # noqa: E402
from obs_study import (BINDING, OBJECTS, Rig, apply, micro_use_and_return, recolour, world_at)  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402

W, H, FPS = 1920, 1080, 30
TRACE = "timeline_H_AA_s100_future_A.json"
SENSOR_VIEWS = [("P_back", "wrist", "onboard P_back wrist (O0/O2/O4)"), ("P_left", "wrist", "onboard P_left wrist (O1/O2)"),
                ("ext", "corner", "external corner (O3/O4)"), ("ext", "ceiling", "external ceiling (alt.)")]
OVER = {"eye": (1.55, -0.55, 2.35), "target": (0.30, 1.30, 0.75), "fov": 58}
WIDE = {"eye": (1.2, -2.2, 3.4), "target": (0.9, 0.9, 0.5), "fov": 62}


def load_trace(runs: Path, ap="distinct"):
    """The resident trace is a deterministic hh2 run (same in every replay run); if the current replay has not written it
    yet, the archived pre-tracker-fix replay file is used for the TRACE only (V1/V2 detector overlays are recomputed
    per frame here; only the O1 cost box reads that run, and O1 cost does not depend on the tracker)."""
    p = runs / f"tl_{ap}" / TRACE
    if not p.exists():
        p = runs / "prefix_tracker" / f"tl_{ap}" / TRACE
    d = json.loads(p.read_text())
    return d["trace"], d["runs"]


def moments(tr) -> list[tuple[float, str]]:
    """Declared selection rule: one moment inside each resident action interval of a distinct kind (first occurrence),
    plus 'resident away' moments; capped at 10."""
    out, seen = [], set()
    for r in tr["records"]:
        key = (r["prim"], r["category"], r.get("placement"))
        if r["prim"] in ("take", "put_down", "use", "navigate", "inspect") and key not in seen and len(out) < 9:
            seen.add(key)
            out.append((round((r["t_start"] + r["t_end"]) / 2, 1), f"{r['prim']} {r.get('obj') or ''} "
                        f"{r.get('placement') or r.get('zone_to') or ''} ({r['category']})"))
    out.append((tr["T"] - 30.0, "end of episode"))
    return sorted(out)


# ------------------------------------------------------------------ pass 1: sensor images + per-frame overlays
def sensor_pass(runs: Path, out: Path):
    import cv2
    import cube_tracker as ct
    import human_detector as hd
    from hh2.perception_core import A5_PARAMS, declared_zone_volumes
    b = SceneBinding.load(BINDING)
    sc = kr.KitchenScene(b, OBJECTS, seed=100, egl=False)
    recolour(sc, "distinct")
    rig = Rig(sc)
    rig.calibrate(list(oc.POSES), list(oc.EXTERNAL))
    zones = declared_zone_volumes(b, ["COUNTER_FRONT"])
    params = json.loads(A5_PARAMS.read_text())["params"]
    tr, _ = load_trace(runs)
    jobs = [("V1", tr, moments(tr))]
    micro = micro_use_and_return()
    jobs.append(("V2micro", micro, [(t, "") for t in (120.0, 135.0, 140.0, 150.0, 160.0, 180.0)]))
    res = {}
    for tag, trace, ms in jobs:
        frames = []
        for t, why in ms:
            st = world_at(trace, b, t)
            apply(sc, st)
            panels = []
            for pose, cam, lab in SENSOR_VIEWS:
                vs = rig.views(ext=cam) if pose == "ext" else [v for v in rig.views(pose=pose) if v["view"].endswith(cam)]
                v = vs[0]
                det = ct.detect_view(v, rig.bg[v["view"]])
                feats = hd.detect_view(v["rgb"], v["depth"], v["K"], v["T"], zones, params)
                agg = hd.aggregate([feats], zones, params)["COUNTER_FRONT"]
                img = v["rgb"].copy()
                for dd in det:
                    ys, xs = np.nonzero(dd["_mask"])
                    cv2.rectangle(img, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (20, 200, 60), 2)
                f = feats["COUNTER_FRONT"]
                if agg["value"] == "detected" and f.get("bbox"):
                    x, y, w_, h_ = f["bbox"]
                    cv2.rectangle(img, (x, y), (x + w_, y + h_), (255, 255, 255), 2)
                panels.append({"label": lab, "rgb": img, "n_inst": len(det), "person": agg["value"],
                               "person_reason": agg.get("sub_reason"), "eval_px": v["_eval_pixels"]})
            frames.append({"t": t, "why": why, "truth": {"zone": st["zone"], "objects": {o: v[0] for o, v in
                                                                                       st["objects"].items()}},
                           "state": st, "panels": panels})
        res[tag] = frames
    # V2 routine: wrist views at the O1 capture poses for 2 epochs (images for the inset)
    sc.close()
    (out / "sensor_pass.pkl").write_bytes(pickle.dumps(res))
    print("sensor pass", {k: len(v) for k, v in res.items()})


# ------------------------------------------------------------------ pass 2: EGL overview
def overview_pass(runs: Path, out: Path):
    b = SceneBinding.load(BINDING)
    sc = kr.KitchenScene(b, OBJECTS, seed=100, egl=True)
    recolour(sc, "distinct")
    sp = pickle.loads((out / "sensor_pass.pkl").read_bytes())
    res = {}
    base0, arm0 = oc.POSES["P_back"]
    for tag, frames in sp.items():
        imgs = []
        for fr in frames:
            sc.set_robot(base0, arm0)
            apply(sc, fr["state"])
            imgs.append(np.asarray(sc.overview(OVER, 1280, 720)))
        res[tag] = imgs
    # V2 routine motion (O1): P_left -> P_right -> P_left, robot teleported along the declared straight path, 1 frame /
    # household second, world frozen at the trace state of that second
    tr, _ = load_trace(runs)
    mot = []
    t = 120.0
    for a, c in (("P_back", "P_left"), ("P_left", "P_right"), ("P_right", "P_left")):
        (x0, y0, r0), q0 = oc.POSES[a]
        (x1, y1, r1), q1 = oc.POSES[c]
        cost = oc.travel_cost(a, c)
        n = max(2, int(round(15 * cost["t_s"])))          # 15 samples per household second, played at 1x
        for k in range(n + 1):
            f = k / n
            dr = (r1 - r0 + math.pi) % (2 * math.pi) - math.pi
            st = world_at(tr, b, t + f * cost["t_s"])
            apply(sc, st)
            sc.set_robot((x0 + f * (x1 - x0), y0 + f * (y1 - y0), r0 + f * dr), [u + f * (v - u) for u, v in zip(q0, q1)])
            mot.append({"t": t + f * cost["t_s"], "leg": f"{a} → {c}", "img": np.asarray(sc.overview(WIDE, 1280, 720)),
                        "base_m": cost["base_m"] * f, "rot": abs(dr) * f})
        t += cost["t_s"] + 0.5
        for k in range(8):                                  # 0.5 s capture at the pose
            mot.append({**mot[-1], "leg": f"capture at {c}"})
    res["V2motion"] = mot
    # V3 scope view with projected annotations
    for o in OBJECTS:
        sc.set_object(o, kr.HIDDEN)
    sc.set_object("spice", b.resting_pose("COUNTER_LEFT", "prep")[:3])
    sc.set_object("bowl", b.resting_pose("COUNTER_RIGHT", "a")[:3])
    sc.set_proxy((0.15, 1.02, math.pi / 2))
    sc.set_robot(*oc.POSES["P_back"])
    import render as hdr
    im, VP = hdr.cam(sc.cid, WIDE, 1920, 1080, with_vp=True)
    res["V3"] = {"img": np.asarray(im), "VP": VP}
    isl = {"center": (0.9, -0.75, 0.415), "half": (0.45, 0.3, 0.415)}
    sc.add_box("island", isl["center"], isl["half"])
    sc.set_object("spice", [0.80, -0.75, 0.855])
    sc.set_object("bowl", [1.00, -0.75, 0.855])
    sc.set_proxy((0.9, -1.25, math.pi / 2))
    sc.set_robot((0.9, -0.05, -math.pi / 2), oc.ARM_OBSERVE_BACK)
    res["V3island"] = np.asarray(sc.overview({"eye": (2.6, -2.4, 2.4), "target": (0.9, -0.7, 0.6), "fov": 55}, 960, 540))
    sc.close()
    (out / "overview_pass.pkl").write_bytes(pickle.dumps(res))
    print("overview pass", {k: len(v) if isinstance(v, list) else "img" for k, v in res.items()})


# ------------------------------------------------------------------ compose
def _font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)


BG, INK, MUTED, ACC = (18, 22, 30), (240, 239, 236), (170, 175, 185), (255, 196, 64)


class Enc:
    def __init__(self, path: Path):
        self.path = path
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                   f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf",
                                   "18", "-r", str(FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE)
        self.n = 0
        self.keys = []

    def hold(self, img, seconds: float, key: str | None = None):
        buf = np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes()
        for _ in range(max(1, int(round(seconds * FPS)))):
            self.p.stdin.write(buf)
            self.n += 1
        if key:
            kp = self.path.parent / "keyframes" / f"{self.path.stem}_{key}.png"
            kp.parent.mkdir(exist_ok=True)
            img.save(kp)
            self.keys.append(str(kp.name))

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        return {"file": self.path.name, "frames": self.n, "seconds": round(self.n / FPS, 2), "keyframes": self.keys}


def _panel(cv, d, pn, x, y, w, h):
    from PIL import Image
    im = Image.fromarray(pn["rgb"]).resize((w, h))
    cv.paste(im, (x, y))
    pc = {"detected": (60, 200, 90), "not_detected_covered": (200, 200, 200), "unobserved": (235, 150, 60)}[pn["person"]]
    ptxt = {"detected": "person DETECTED", "not_detected_covered": "no person (zone covered)",
            "unobserved": f"person UNKNOWN ({pn['person_reason']})"}[pn["person"]]
    d.rectangle([x, y + h, x + w, y + h + 62], fill=(28, 33, 44))
    d.text((x + 8, y + h + 4), pn["label"], font=_font(17, True), fill=INK)
    d.text((x + 8, y + h + 27), ptxt, font=_font(16), fill=pc)
    d.text((x + w - 8, y + h + 27), f"{pn['n_inst']} object instance(s)", font=_font(16), fill=INK, anchor="ra")


def compose(runs: Path, out: Path):
    from PIL import Image, ImageDraw
    sp = pickle.loads((out / "sensor_pass.pkl").read_bytes())
    ov = pickle.loads((out / "overview_pass.pkl").read_bytes())
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    tr, runs_ = load_trace(runs)
    manifest = {}
    # ---------------- V1
    e = Enc(out / "V1_observation_comparison.mp4")
    for i, (fr, ovi) in enumerate(zip(sp["V1"], ov["V1"])):
        cv = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(cv)
        d.text((24, 16), "V1 · What each camera can obtain at the same instant (REPLAY of an hh2 Interrupted-Cooking trace)",
               font=_font(28, True), fill=INK)
        d.text((24, 54), f"t = {fr['t'] / 60:5.1f} min · resident: {fr['why']} · truth zone {fr['truth']['zone']} · "
                         f"objects {fr['truth']['objects']}", font=_font(19), fill=MUTED)
        cv.paste(Image.fromarray(ovi), (0, 90))
        d.text((10, 96), "EVALUATOR overview (not a robot sensor)", font=_font(18, True), fill=ACC)
        x0 = 1296
        d.text((x0, 100), "Per-frame detector output in the robot's sensors", font=_font(20, True), fill=INK)
        lines = ["Boxes: green = A4 depth-instance cluster,", "white = A5 person decision (this view only).",
                 "", "Three different questions:", "  1  is a person there?", "  2  which object is where?",
                 "  3  did a person USE / MOVE an object?", "", "A camera answering 1 need not answer 2 or 3.",
                 "Event recognition needs identity + timing:", "see V2 (missed use-and-return).", "",
                 "Onboard P_back: close-range person is", "missed by the frozen A5 detector;",
                 "external views see over the resident."]
        for k, ln in enumerate(lines):
            d.text((x0, 140 + 27 * k), ln, font=_font(18), fill=MUTED if k > 0 else INK)
        for k, pn in enumerate(fr["panels"]):
            _panel(cv, d, pn, 8 + k * 478, 818, 470, 264 - 62 - 4)
        d.text((W - 16, H - 4), f"app {sha} · tier T3-prpl-sg replay · distinct object appearance (declared) · proxy visual-only",
               font=_font(13), fill=MUTED, anchor="rd")
        e.hold(cv, 3.0, key=f"m{i:02d}")
    manifest["V1"] = e.close()
    # ---------------- V2
    e = Enc(out / "V2_observation_motion_missed_events.mp4")
    for k, m in enumerate(ov["V2motion"]):
        cv = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(cv)
        d.text((24, 16), "V2a · Observation is physical motion: O1 two-view routine (REPLAY, declared kinematics)",
               font=_font(28, True), fill=INK)
        cv.paste(Image.fromarray(m["img"]), (0, 90))
        x0 = 1296
        rows = [("household time", f"{m['t']:.0f} s"), ("routine leg", m["leg"]), ("base travel this leg", f"{m['base_m']:.2f} m"),
                ("rotation this leg", f"{m['rot']:.2f} rad"), ("declared speeds", "0.5 m/s · 1.0 rad/s"),
                ("capture", "0.5 s per pose")]
        for i, (a, b_) in enumerate(rows):
            d.text((x0, 110 + 44 * i), a, font=_font(19), fill=MUTED)
            d.text((x0 + 300, 110 + 44 * i), b_, font=_font(21, True), fill=INK)
        d.text((x0, 380), "playback 1x household time", font=_font(16), fill=MUTED)
        c = runs_["O1"]["cost"] if "O1" in runs_ else {}
        d.text((x0, 410), "Whole 80-min episode, this trace:", font=_font(19, True), fill=INK)
        for i, (a, key) in enumerate((("base travel", "base_m"), ("viewpoint changes", "viewpoint_changes"),
                                      ("declared observation time", "declared_observation_s"),
                                      ("robot < 1 m from resident", "near_resident_any_s"))):
            d.text((x0, 446 + 36 * i), f"{a}: {c.get(key)}", font=_font(18), fill=MUTED)
        d.text((x0, 620), "The resident keeps acting while the", font=_font(18), fill=MUTED)
        d.text((x0, 646), "robot drives between viewpoints;", font=_font(18), fill=MUTED)
        d.text((x0, 672), "views 13 s apart are NOT one snapshot.", font=_font(18), fill=MUTED)
        d.text((24, 830), "Interference proxies only (distance / time near the resident); not a validated annoyance "
                          "measure and not part of W07 effort.", font=_font(19), fill=MUTED)
        e.hold(cv, 2 / FPS)
    # micro use-and-return
    mf = sp["V2micro"]
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    d.text((24, 16), "V2b · Identical snapshots ≠ no interaction (declared use-and-return micro-trace, REPLAY)",
           font=_font(28, True), fill=INK)
    tl_y, x_of = 150, (lambda t: 80 + (t - 100) / 120 * 1760)
    d.line([x_of(100), tl_y, x_of(220), tl_y], fill=MUTED, width=2)
    for (a, b_, lab, col) in ((133, 136, "take", (235, 150, 60)), (136, 156, "use (20 s)", (60, 160, 235)),
                              (156, 159, "put back, SAME slot", (235, 150, 60))):
        d.rectangle([x_of(a), tl_y - 14, x_of(b_), tl_y + 14], fill=col)
        d.text((x_of(a), tl_y - 40), lab, font=_font(17), fill=INK)
    for t in (120.5, 180.5):
        d.line([x_of(t), tl_y + 20, x_of(t), tl_y + 60], fill=ACC, width=4)
        d.text((x_of(t), tl_y + 64), f"60 s capture {t:.0f} s", font=_font(16), fill=ACC, anchor="ma")
    for t in range(105, 220, 5):
        d.line([x_of(t), tl_y + 20, x_of(t), tl_y + 34], fill=(120, 200, 140), width=2)
    d.text((x_of(105), tl_y + 96), "green ticks = 5 s external stream (O3-5s)", font=_font(16), fill=(120, 200, 140))
    for k, fr in enumerate(mf):
        pn = fr["panels"][2]
        _panel(cv, d, {**pn, "label": f"external corner · t = {fr['t']:.0f} s"}, 8 + (k % 3) * 640, 300 + (k // 3) * 390,
               628, 300)
    d.text((24, H - 36), "Captures at 120 s and 180 s look the same (spice on its prep slot); only the 5 s stream sees the "
                         "spice leave the counter. 60-s configurations: event not even geometrically observed.",
           font=_font(19), fill=INK)
    e.hold(cv, 9.0, key="micro")
    manifest["V2"] = e.close()
    # ---------------- V3 (still image, 1920x1080)
    v3 = ov["V3"]
    img = Image.fromarray(v3["img"])
    d = ImageDraw.Draw(img)
    VP = v3["VP"]

    def proj(p):
        q = VP @ np.array([p[0], p[1], p[2], 1.0])
        q = q[:3] / q[3]
        return ((q[0] + 1) / 2 * 1920, (1 - q[1]) / 2 * 1080)
    b = SceneBinding.load("prpl_kitchen_p4")
    cols = {"COUNTER_LEFT": (255, 196, 64), "COUNTER_RIGHT": (90, 200, 255), "SIDE_COUNTER": (120, 220, 140),
            "DRAWER": (230, 120, 170)}
    labs = {"COUNTER_LEFT": "prep region (workspace) · verified source", "COUNTER_RIGHT": "resting region · verified destination",
            "SIDE_COUNTER": "nearby open storage · geometric only (symbolic WHERE)", "DRAWER": "closed storage · no skill"}
    for n, p in b.placements.items():
        x0, x1, y0, y1 = p.rect
        z = p.z_top + 0.002
        pts = [proj((x0, y0, z)), proj((x1, y0, z)), proj((x1, y1, z)), proj((x0, y1, z))]
        d.polygon(pts, outline=cols[n], width=4)
        cx, cy = proj(((x0 + x1) / 2, (y0 + y1) / 2, z))
        lx, ly = {"COUNTER_LEFT": (40, 300), "COUNTER_RIGHT": (1120, 250), "SIDE_COUNTER": (1170, 470),
                  "DRAWER": (40, 520)}[n]
        tw = d.textlength(labs[n], font=_font(20, True))
        d.line([cx, cy, lx + (tw if lx < cx else 0), ly + 12], fill=cols[n], width=2)
        d.rectangle([lx - 6, ly - 4, lx + tw + 6, ly + 28], fill=(18, 22, 30))
        d.text((lx, ly), labs[n], font=_font(20, True), fill=cols[n])
    for n, ((x, y, r), _) in oc.POSES.items():
        px, py = proj((x, y, 0.02))
        d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 255, 255))
        d.text((px + 12, py), f"robot pose {n}", font=_font(18, True), fill=(255, 255, 255))
    for n, e3 in oc.EXTERNAL.items():
        px, py = proj(e3["eye"])
        tx, ty = proj(e3["target"])
        d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(255, 90, 90))
        d.line([px, py, tx, ty], fill=(255, 90, 90), width=2)
        d.text((px + 12, py - 10), f"external RGB-D '{n}' (declared mount)", font=_font(18, True), fill=(255, 120, 120))
    d.rectangle([0, 0, 1920, 60], fill=BG)
    d.text((20, 14), "V3 · Bounded kitchen setting on the actual PrplLab3D geometry (tested regions vs concepts)",
           font=_font(28, True), fill=INK)
    isl = Image.fromarray(ov["V3island"]).resize((640, 360))
    img.paste(isl, (1920 - 650, 1080 - 400))
    d.text((1920 - 650, 1080 - 430), "island candidate: render-only box, visibility study only", font=_font(18, True),
           fill=ACC)
    (out / "keyframes").mkdir(exist_ok=True)
    img.save(out / "V3_kitchen_scope.png")
    manifest["V3"] = {"file": "V3_kitchen_scope.png", "size": [1920, 1080]}
    (out / "media_p4_manifest_part1.json").write_text(json.dumps({"code_sha": sha, **manifest}, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"sensor": sensor_pass, "overview": overview_pass, "compose": compose}[a.part](a.runs, a.out)
