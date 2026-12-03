"""W11 Phase III WP2 — HD renderer (separate process; EGL hardware rendering) for traces from `record.py`.

Process-scoped runtime patch (declared): `pybullet.connect` is wrapped so the eglRenderer plugin is loaded on every new
physics client of THIS process before the KinDER scene is built (the plugin only sees bodies created after it loads).
It is used ONLY in this visualization process; scientific episodes never load it (their robot sensor renders are
unchanged).

Output: H.264 MP4, yuv420p, CRF 18, preset slow, constant 30 fps, 1920x1080 native (the scene is rendered at its panel
size, never upscaled). Durations are realised by frame repetition (no motion interpolation). Timing rules (declared):
  * robot motion (MOVE execution): every recorded env step = 1 output frame (0.1 s simulated per step -> 3x speed);
  * robot driving to observation poses: shown at stride 2 for the first epoch and the epoch preceding a MOVE decision;
    otherwise compressed (robot shown at the end pose) - marked by the compression badge;
  * resident walks: interpolated along the declared route at 30 fps, real time (1x) - visualization of the kinematic
    model, not validated locomotion;
  * keyframes (resident action results, decisions, MOVE results): holds of 0.5-3 s; idle household time between
    rendered items is skipped and marked "+N min compressed" when the household clock jumps by > 90 s.
Modes: presentation (large scene, two close-ups, concise status + caption, minimal timeline) and inspection (scene,
robot's own decision-time camera views, full provenance panel: ROBOT-visible vs EVAL fields, timeline).
  python experiments/w11/p3/hdvideo/render.py --trace t.pkl --mode presentation --out v.mp4 [--gif]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import pkgutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "p2"), str(HERE.parents[1] / "g0"), str(HERE.parents[1] / "g1"),
                str(HERE.parents[3] / "src")]

W, H, FPS = 1920, 1080, 30
BG, PANEL_BG, CARD = (16, 20, 27), (24, 30, 39), (30, 37, 48)
WHITE, MUTED, ROBOT_C, EVAL_C = (244, 247, 250), (160, 172, 186), (240, 220, 90), (190, 160, 255)
ACTIVE, SUSPENDED, RESUMED, COMPLETE = (74, 191, 145), (244, 170, 70), (89, 164, 245), (174, 137, 238)
STATUS_COLOR = {"ACTIVE": ACTIVE, "SUSPENDED": SUSPENDED, "RESUMED": RESUMED, "COMPLETE": COMPLETE,
                "ABANDONED": (226, 94, 94), "IDLE": (90, 100, 115)}
_F: dict = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _F:
        _F[k] = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)
    return _F[k]


def enable_egl():
    import pybullet as p
    if getattr(p, "_hh_egl", False):
        return
    orig = p.connect

    def conn(*a, **k):
        cid = orig(*a, **k)
        p.loadPlugin(pkgutil.get_loader("eglRenderer").get_filename(), "_eglRendererPlugin", physicsClientId=cid)
        return cid
    p.connect, p._hh_egl = conn, True


# ------------------------------------------------------------------ scene
def make_world(meta):
    from hh2.binding import SceneBinding
    if meta["env"] in ("prpl", "prpl_counter"):
        from hh2.prpl_env import PrplWorld
        b = SceneBinding.load(meta["binding"])
        return PrplWorld(b, meta["objects"], meta["seed"]), b
    from hh2.shelf_env import ShelfWorld
    b = SceneBinding.load(meta["binding"]) if meta.get("binding") else SceneBinding.load()
    return ShelfWorld(b, meta["objects"], meta["seed"]), b


SHELF3D_CAM_V2 = {"eye": (-1.9, -1.0, 2.4), "target": (0.5, 1.4, 0.3), "fov": 58}     # chosen from 3 candidates
PRPL_COUNTER_CAM = {"eye": (0.9, -0.2, 2.9), "target": (0.25, 1.4, 0.7), "fov": 55}   # chosen from 5 candidates
PRPL_COUNTER_CLOSEUPS = {"prep counter (workspace)": {"eye": (0.12, 0.95, 1.35), "target": (0.12, 1.6, 0.83), "fov": 55},
                         "side counter (storage)": {"eye": (0.48, 0.95, 1.35), "target": (0.48, 1.6, 0.83), "fov": 55}}
OBJ_COLOR = {"spice": (255, 140, 40), "bowl": (70, 150, 255), "book": (230, 70, 70), "mug": (90, 210, 120)}


def recolour(world, meta):
    """Visualization-only: distinct colour per household object proxy (render process only; never in an episode)."""
    import pybullet as p
    out = {}
    for o, cube in (meta.get("cube_of") or {}).items():
        col = OBJ_COLOR.get(o, (200, 200, 200))
        bid = world.inner._object_name_to_pybullet_id(cube)
        p.changeVisualShape(bid, -1, rgbaColor=[c / 255 for c in col] + [1.0], physicsClientId=world.cid)
        out[o] = (cube, col)
    return out


def labels(img, VP, size, world, objmap, ox=0, oy=0, scale=1.0, fsize=22):
    """Project 3D anchor points (objects, resident proxy, robot base) into the scene image and draw tags."""
    import pybullet as p
    d = ImageDraw.Draw(img)
    w, h = size
    pts = []
    for o, (cube, col) in objmap.items():
        pos, _ = p.getBasePositionAndOrientation(world.inner._object_name_to_pybullet_id(cube), physicsClientId=world.cid)
        pts.append((o, np.array(pos) + [0, 0, 0.06], col))
    pp, _ = p.getBasePositionAndOrientation(world.proxy.body, physicsClientId=world.cid)
    pts.append(("resident", np.array(pp) + [0, 0, 0.95], (240, 240, 240)))
    b = world.inner.robot.get_base()
    pts.append(("robot", np.array([b.x, b.y, 1.15]), ROBOT_C))
    placed = []
    for name, X, col in pts:
        c = VP @ np.array([*X, 1.0])
        if c[3] <= 1e-6:
            continue
        nx, ny = c[0] / c[3], c[1] / c[3]
        if abs(nx) > 1.05 or abs(ny) > 1.05:
            continue
        x, y = ox + (nx + 1) / 2 * w * scale, oy + (1 - ny) / 2 * h * scale
        f = font(fsize, True)
        tw = d.textlength(name, font=f)
        bx, by = x - tw / 2 - 8, y - fsize - 26
        for _ in range(8):                      # greedy de-overlap: lift the tag until it clears earlier tags
            box = (bx, by, bx + tw + 16, by + fsize + 10)
            if not any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in placed):
                break
            by -= fsize + 14
        placed.append((bx, by, bx + tw + 16, by + fsize + 10))
        d.line([x, y, x, by + fsize + 10], fill=col, width=3)
        d.rounded_rectangle([bx, by, bx + tw + 16, by + fsize + 10], radius=8, fill=(0, 0, 0), outline=col, width=2)
        d.text((bx + 8, by + 3), name, font=f, fill=col)


def apply_state(world, st, proxy_xyyaw=None, held_follow=None):
    import pybullet as p
    from pybullet_helpers.geometry import SE2Pose
    inner, cid = world.inner, world.cid
    inner._grasped_object = None
    inner._grasped_object_transform = None
    inner._set_robot_and_held_object(SE2Pose(*st["base"]), st["joints"], st["finger"])
    for n, v in st["objects"].items():
        p.resetBasePositionAndOrientation(inner._object_name_to_pybullet_id(n), v[:3], v[3:], physicsClientId=cid)
    if proxy_xyyaw is None:
        p.resetBasePositionAndOrientation(world.proxy.body, st["proxy"][:3], st["proxy"][3:], physicsClientId=cid)
    else:
        world.place_proxy_xy(*proxy_xyyaw)
    for n, xyz in (held_follow or {}).items():
        p.resetBasePositionAndOrientation(inner._object_name_to_pybullet_id(n), xyz, [0, 0, 0, 1], physicsClientId=cid)


def cam(cid, c, w, h, with_vp=False):
    import pybullet as p
    v = p.computeViewMatrix(list(c["eye"]), list(c["target"]), [0, 0, 1])
    pr = p.computeProjectionMatrixFOV(c["fov"], w / h, 0.05, 30)
    _, _, rgb, _, _ = p.getCameraImage(w, h, v, pr, physicsClientId=cid, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[..., :3])
    if with_vp:
        VP = np.array(pr, dtype=float).reshape(4, 4).T @ np.array(v, dtype=float).reshape(4, 4).T
        return im, VP
    return im


# ------------------------------------------------------------------ drawing helpers
def txt(d, xy, s, size=20, bold=False, fill=WHITE, maxw=None):
    s = str(s)
    f = font(size, bold)
    if maxw:
        while s and d.textlength(s, font=f) > maxw:
            s = s[:-2] + "…"
    d.text(xy, s, font=f, fill=fill)


def pill(d, x, y, label, col, size=22):
    f = font(size, True)
    w = d.textlength(label, font=f) + 28
    d.rounded_rectangle([x, y, x + w, y + size + 16], radius=12, fill=col)
    d.text((x + 14, y + 7), label, font=f, fill=BG)
    return w


def timeline(d, box, tl, t_now, compact=False):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=PANEL_BG)
    if not tl:
        return
    lab_w = 150 if not compact else 120
    sx0, sx1 = x0 + lab_w, x1 - 24
    tmax = max(1e-9, tl["t_max"])
    sx = lambda t: sx0 + (sx1 - sx0) * min(1.0, max(0.0, t / tmax))  # noqa: E731
    rows = tl.get("rows", [])
    rh = (y1 - y0 - 34) / max(1, len(rows))
    for i, (label, segs) in enumerate(rows):
        yy = y0 + 22 + int(rh * (i + 0.5))
        txt(d, (x0 + 14, yy - 10), label.replace(" (EVAL)", ""), 15 if compact else 17, True, MUTED)
        d.line([sx0, yy, sx1, yy], fill=(48, 56, 68), width=2)
        for a, b, colr, _ in segs:
            if b > a:
                d.rounded_rectangle([sx(a), yy - 9, max(sx(b), sx(a) + 4), yy + 9], radius=6, fill=colr)
    for k in range(0, int(tmax) + 1, 600):
        d.line([sx(k), y1 - 16, sx(k), y1 - 10], fill=MUTED)
        txt(d, (sx(k) - 10, y1 - 14), f"{k // 60}", 12, False, MUTED)
    tn = sx(t_now)
    d.line([tn, y0 + 8, tn, y1 - 18], fill=WHITE, width=3)


# ------------------------------------------------------------------ layouts
def compose_presentation(world, meta, it, t, scene_cam, closeups, caption, badge=None):
    img = Image.new("RGB", (W, H), BG)
    sc, VP = cam(world.cid, scene_cam, 1440, 810, with_vp=True)
    img.paste(sc, (0, 0))
    labels(img, VP, (1440, 810), world, meta.get("_objmap", {}))
    d = ImageDraw.Draw(img)
    ys = 0
    for name, c in list(closeups.items())[:2]:
        img.paste(cam(world.cid, c, 480, 270), (1440, ys))
        d.rectangle([1440, ys + 236, 1920, ys + 270], fill=(0, 0, 0))
        txt(d, (1452, ys + 241), f"close-up: {name}", 18, True)
        ys += 270
    # status card
    P = it.get("panel") or {}
    d.rectangle([1440, 540, 1920, 810], fill=CARD)
    txt(d, (1460, 552), "RESIDENT (scripted, EVAL label)", 15, True, EVAL_C)
    txt(d, (1460, 574), P.get("activity", ""), 22, True, WHITE, 440)
    pill(d, 1460, 608, P.get("status", "IDLE"), STATUS_COLOR.get(P.get("status", "IDLE"), (90, 100, 115)), 18)
    sec = dict(P.get("sections", []))
    rob = [ln for k, v in sec.items() if k.startswith("ROBOT") for ln in v]
    txt(d, (1460, 660), "ROBOT (its own decision)", 15, True, ROBOT_C)
    if rob:
        r0 = rob[0] if isinstance(rob[0], str) else rob[0][0]
        txt(d, (1460, 682), r0, 20, True, WHITE, 440)
    hum = [ln for k, v in sec.items() if k.startswith("HUMAN OUTCOMES") for ln in v]
    if hum:
        txt(d, (1460, 726), "human effort so far (W07, simulated s)", 15, True, EVAL_C)
        h0 = hum[0] if isinstance(hum[0], str) else hum[0][0]
        txt(d, (1460, 748), h0.split("(")[0].strip(), 22, True, WHITE, 440)
    # scene overlays
    d.rounded_rectangle([18, 18, 330, 74], radius=12, fill=(0, 0, 0))
    txt(d, (34, 26), f"t = {t / 60:5.1f} min", 32, True)
    if badge:
        d.rounded_rectangle([346, 18, 346 + 24 + d.textlength(badge, font=font(24, True)), 74], radius=12,
                            fill=(60, 70, 90))
        txt(d, (358, 31), badge, 24, True, (200, 215, 255))
    d.rectangle([0, 778, 1440, 810], fill=(0, 0, 0))
    txt(d, (12, 783), meta.get("footer", ""), 16, False, MUTED, 1410)
    # caption + timeline
    d.rectangle([0, 810, W, H], fill=BG)
    txt(d, (28, 824), caption, 30, True, WHITE, W - 56)
    timeline(d, (0, 876, W, H), it.get("timeline"), t)
    return img


def compose_inspection(world, meta, it, t, scene_cam, views, caption, badge=None):
    img = Image.new("RGB", (W, H), BG)
    sc, VP = cam(world.cid, scene_cam, 1280, 720, with_vp=True)
    img.paste(sc, (0, 0))
    labels(img, VP, (1280, 720), world, meta.get("_objmap", {}), fsize=18)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([14, 14, 300, 62], radius=10, fill=(0, 0, 0))
    txt(d, (26, 20), f"t = {t / 60:5.1f} min", 28, True)
    if badge:
        txt(d, (316, 26), badge, 20, True, (200, 215, 255))
    d.rectangle([0, 690, 1280, 720], fill=(0, 0, 0))
    txt(d, (10, 694), "scene: visualization camera (not a robot sensor)", 16, False, MUTED)
    # robot's own views (decision-time, recorded in the episode process)
    vt, vv = views
    x = 0
    for name, arr in list((vv or {}).items())[:2]:
        im = Image.fromarray(arr).resize((640, 360), Image.LANCZOS)
        img.paste(im, (x, 720))
        d.rectangle([x, 720, x + 640, 752], fill=(0, 0, 0))
        txt(d, (x + 10, 725), f"ROBOT {name} camera · as used at t={vt / 60:.1f} min" if vt is not None else name,
            17, True, ROBOT_C, 620)
        x += 640
    if not vv:
        txt(d, (20, 880), "robot camera views: not recorded for this tier (privileged observation)", 20, False, MUTED)
    # panel
    d.rectangle([1280, 0, W, H], fill=PANEL_BG)
    P = it.get("panel") or {}
    y = 16
    txt(d, (1300, y), caption, 20, True, WHITE, 600)
    y += 34
    txt(d, (1300, y), f"{P.get('activity', '')}  [{P.get('status', '')}]  (EVAL)", 17, True, EVAL_C, 600)
    y += 30
    for header, lines in P.get("sections", []):
        col = ROBOT_C if header.startswith("ROBOT") else EVAL_C if ("EVAL" in header or "RESIDENT" in header
                                                                    or "HUMAN" in header) else MUTED
        txt(d, (1300, y), header, 15, True, col, 600)
        y += 22
        for ln in lines:
            s, c = (ln if isinstance(ln, tuple) else (ln, WHITE))
            txt(d, (1310, y), s, 16, False, c if c != (164, 176, 190) else MUTED, 590)
            y += 21
        y += 8
        if y > 800:
            break
    rep = it.get("report")
    if rep:
        txt(d, (1300, y), "MOVE EXECUTION (evaluator, sim truth)", 15, True, EVAL_C)
        y += 22
        for k in ("completion", "full_move_strict", "grasped_sequence", "reverted_steps", "nontarget_displacement_mm",
                  "plan_length"):
            if k in rep:
                txt(d, (1310, y), f"{k}: {rep[k]}", 15, False, WHITE, 590)
                y += 20
    txt(d, (1300, 846), "yellow = robot-visible / robot's own  ·  purple = evaluator-only (EVAL)", 14, False, MUTED)
    timeline(d, (1280, 870, W, H), it.get("timeline"), t, compact=True)
    return img


# ------------------------------------------------------------------ sequencing
def build_sequence(tr):
    """Ordered list of frame specs: (kind, payload, n_frames, t, item, badge)."""
    items, seq = tr["items"], []
    keys = [i for i, it in enumerate(items) if it["type"] == "key"]
    for i, it in enumerate(items):
        nxt = next((items[j] for j in range(i + 1, len(items)) if items[j]["type"] == "key"), None)
        if it["type"] == "motion":
            pre_move = nxt is not None and "decides MOVE" in (nxt.get("note") or "")
            first = i < (keys[0] if keys else 0) + 4
            if it["kind"] == "move":
                for s in it["states"]:
                    seq.append(("state", s, 1, it["t"], it, "robot execution · 3x"))
            elif pre_move or first:
                for s in it["states"][::2]:
                    seq.append(("state", s, 1, it["t"], it, "robot observes · 6x"))
            else:
                seq.append(("state", it["states"][-1], 0, it["t"], it, None))       # pose update, not shown
        elif it["type"] == "walk":
            dur = it["t1"] - it["t0"]
            speed = max(1.0, round(dur / 4.0, 1))          # long walks capped at ~4 s on screen (speed shown)
            n = max(8, int(round(dur / speed * FPS)))
            lab = f"walk · {speed:g}x"
            for k in range(1, n + 1):
                seq.append(("walk", (it, k / n), 1, it["t0"] + dur * k / n, it, lab))
        else:
            note = it.get("note") or ""
            hold = it.get("hold", 4) * 0.1
            if "decides MOVE" in note:
                hold = 2.2
            elif "MOVE result" in note:
                hold = 3.0
            seq.append(("state", it["state"], max(15, int(round(min(2.0, hold) * FPS)) if "MOVE" not in note
                                                  else int(hold * FPS)), it["t"], it, None))
    return seq


def caption_of(it, kind):
    if it["type"] == "walk":
        return f"resident walks {it['zf']} → {it['zt']}" + (f" carrying {', '.join(it['held'])}" if it["held"] else "")
    if it["type"] == "motion":
        return it.get("label", "")
    return it.get("note") or ""


def render(trace_path: Path, mode: str, out: Path, gif: bool = False, max_s: float | None = None) -> dict:
    enable_egl()
    tr = pickle.loads(trace_path.read_bytes())
    meta = tr["meta"]
    world, b = make_world(meta)
    meta["_objmap"] = recolour(world, meta)
    import hh2.prpl_env as PE
    import hh2.render as R
    if meta["env"] == "prpl_counter":
        scene_cam, closeups = meta.get("scene_cam") or PRPL_COUNTER_CAM, meta.get("closeups") or PRPL_COUNTER_CLOSEUPS
    elif meta["env"] == "prpl":
        scene_cam, closeups = meta.get("scene_cam") or PE.OVERVIEW_PRPL, meta.get("closeups") or PE.CLOSEUPS_PRPL
    else:
        scene_cam, closeups = meta.get("scene_cam") or SHELF3D_CAM_V2, meta.get("closeups") or R.CLOSEUPS_SHELF3D
    seq = build_sequence(tr)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-r", str(FPS),
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    t_wall, n_out, n_unique, last_t = time.time(), 0, 0, 0.0
    views_t = sorted(tr.get("views", {}))
    badge_left, badge_txt = 0, None
    keyframes = []
    for kind, payload, nrep, t, it, badge in seq:
        if kind == "state":
            apply_state(world, tr["states"][payload])
        else:
            w_it, f = payload
            x, y = b.point_on_route(w_it["zf"], w_it["zt"], f)
            x2, y2 = b.point_on_route(w_it["zf"], w_it["zt"], min(1.0, f + 0.03))
            if (x2, y2) == (x, y):
                x0, y0 = b.point_on_route(w_it["zf"], w_it["zt"], max(0.0, f - 0.03))
                hd = math.atan2(y - y0, x - x0)
            else:
                hd = math.atan2(y2 - y, x2 - x)
            st = tr["states"][w_it["state"]]
            cube_of = meta.get("cube_of", {})
            held = {cube_of.get(o, o): [x + 0.3 * math.cos(hd) + 0.12 * i, y + 0.3 * math.sin(hd), 1.0]
                    for i, o in enumerate(w_it["held"])}
            apply_state(world, st, proxy_xyyaw=(x, y, hd - math.pi / 2), held_follow=held)
        if nrep == 0:
            continue
        if t - last_t > 90:
            badge_txt, badge_left = f"+{(t - last_t) / 60:.0f} min household time compressed", FPS
        last_t = max(last_t, t)
        bd = badge or ""
        if badge_left > 0:
            bd = badge_txt
            badge_left -= nrep
        cap = caption_of(it, kind)
        if mode == "presentation":
            img = compose_presentation(world, meta, it, t, scene_cam, closeups, cap, bd or None)
        else:
            vt = max([v for v in views_t if v <= t], default=None)
            img = compose_inspection(world, meta, it, t, scene_cam, (vt, tr["views"].get(vt) if vt is not None else None),
                                     cap, bd or None)
        buf = np.asarray(img, dtype=np.uint8).tobytes()
        for _ in range(nrep):
            ff.stdin.write(buf)
        n_out += nrep
        n_unique += 1
        if it["type"] == "key" and ("MOVE" in (it.get("note") or "") or len(keyframes) < 2):
            keyframes.append((n_out, img))
        if max_s and n_out >= max_s * FPS:
            break
    ff.stdin.close()
    ff.wait()
    world.close()
    kf_paths = []
    for k, (n, im) in enumerate(keyframes[:6]):
        pth = out.with_name(out.stem + f"_key{k}_f{n}.png")
        im.save(pth)
        kf_paths.append(str(pth))
    info = {"mp4": str(out), "mode": mode, "frames_out": n_out, "unique_frames": n_unique, "duration_s": n_out / FPS,
            "render_wall_s": round(time.time() - t_wall, 1), "keyframes": kf_paths, "trace": str(trace_path),
            "encoder": "libx264 preset slow crf 18 yuv420p 30fps 1920x1080 +faststart"}
    if gif:
        info["gif"] = make_gif(out)
    return info


def make_gif(mp4: Path, width=1280, fps=15) -> str:
    g = mp4.with_suffix(".gif")
    pal = mp4.with_name(mp4.stem + "_palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", f"{vf},palettegen=stats_mode=diff",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(pal), "-lavfi",
                    f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(g)], check=True)
    pal.unlink(missing_ok=True)
    return str(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--mode", default="presentation", choices=["presentation", "inspection"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--max-s", type=float)
    a = ap.parse_args()
    print(json.dumps(render(a.trace, a.mode, a.out, a.gif, a.max_s)))


if __name__ == "__main__":
    main()
