"""Standard demonstration renderer (component 15): the W03 layout of
`homeostasis-at-home-backup@d751a9c scripts/render_generated_activity_demo.py` (scene 900x560 + right panel 500 px +
bottom timeline 190 px = 1400x750; DejaVu fonts; BG/ACTIVE/SUSPENDED/RESUMED/COMPLETE colours; phase holds).

Trace-driven: every panel field comes from a trace record passed in by an adapter; nothing is hand-typed per frame.
Provenance rules: robot-side fields are labelled ROBOT (its own observation/decision); evaluator-only annotations
(activity names, commitments, private intentions, effort categories) are labelled EVAL and drawn in the muted colour.
Scene images are rendered by visualization cameras (overview / close-ups), never robot sensors unless labelled so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE_W, SCENE_H, PANEL_W, TL_H = 900, 560, 500, 190
CANVAS = (SCENE_W + PANEL_W, SCENE_H + TL_H)
BG, PANEL_BG = (18, 22, 29), (24, 30, 39)
MUTED, WHITE = (164, 176, 190), (244, 247, 250)
ACTIVE, SUSPENDED, RESUMED, COMPLETE = (74, 191, 145), (244, 170, 70), (89, 164, 245), (174, 137, 238)
ABANDONED, ROBOT, EFFORT, IDLE = (226, 94, 94), (240, 220, 90), (255, 120, 120), (90, 100, 115)
STATUS_COLOR = {"ACTIVE": ACTIVE, "SUSPENDED": SUSPENDED, "RESUMED": RESUMED, "COMPLETE": COMPLETE,
                "ABANDONED": ABANDONED, "IDLE": IDLE}
FRAME_MS = 100
_FONTS: dict = {}


def font(size: int, bold: bool = False):
    k = (size, bold)
    if k not in _FONTS:
        stem = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        try:
            _FONTS[k] = ImageFont.truetype(str(Path("/usr/share/fonts/truetype/dejavu") / stem), size)
        except OSError:
            _FONTS[k] = ImageFont.load_default(size=size)
    return _FONTS[k]


# ------------------------------------------------------------------ cameras (visualization only)
OVERVIEW_SHELF3D = {"eye": (-0.3, -1.6, 2.5), "target": (0.8, 1.4, 0.4), "fov": 72}
CLOSEUPS_SHELF3D = {"worktop": {"eye": (-0.45, -0.1, 0.85), "target": (-0.93, 0.45, 0.0), "fov": 62},
                    "shelf": {"eye": (2.0, 1.15, 1.05), "target": (2.0, 2.4, 0.55), "fov": 60}}


def camera(cid: int, eye, target, fov: float, w: int, h: int) -> np.ndarray:
    import pybullet as p
    v = p.computeViewMatrix(list(eye), list(target), [0, 0, 1])
    pr = p.computeProjectionMatrixFOV(fov, w / h, 0.05, 30)
    _, _, rgb, _, _ = p.getCameraImage(w, h, v, pr, physicsClientId=cid, renderer=p.ER_TINY_RENDERER)
    return np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[..., :3]


def scene_with_insets(cid: int, overview=OVERVIEW_SHELF3D, closeups=CLOSEUPS_SHELF3D, extra: list | None = None):
    img = Image.fromarray(camera(cid, overview["eye"], overview["target"], overview["fov"], SCENE_W, SCENE_H))
    ins = [(k, camera(cid, c["eye"], c["target"], c["fov"], 260, 150)) for k, c in closeups.items()]
    ins += extra or []
    d = ImageDraw.Draw(img)
    x = SCENE_W - 8
    for k, arr in ins:
        im = Image.fromarray(arr).resize((260, 150))
        x -= 260
        img.paste(im, (x, 8))
        d.rectangle([x - 1, 7, x + 260, 158], outline=(240, 240, 240), width=1)
        d.rectangle([x, 136, x + 260, 158], fill=(0, 0, 0))
        d.text((x + 5, 139), k, font=font(13, True), fill=WHITE)
        x -= 8
    d.rectangle([0, SCENE_H - 24, SCENE_W, SCENE_H], fill=(0, 0, 0))
    d.text((8, SCENE_H - 21), "overview + close-ups: visualization cameras (not robot sensors)", font=font(13),
           fill=MUTED)
    return np.asarray(img)


# ------------------------------------------------------------------ composition
def compose(scene: np.ndarray, panel: dict, timeline: dict) -> Image.Image:
    canvas = Image.new("RGB", CANVAS, BG)
    canvas.paste(Image.fromarray(np.asarray(scene)[..., :3]).resize((SCENE_W, SCENE_H)), (0, 0))
    d = ImageDraw.Draw(canvas)
    d.rectangle([SCENE_W, 0, CANVAS[0], SCENE_H], fill=PANEL_BG)
    _panel(d, panel)
    _timeline(d, timeline)
    return canvas


def _panel(d, P: dict) -> None:
    x, y = SCENE_W + 30, 18
    d.text((x, y), P.get("clock", ""), font=font(30, True), fill=WHITE)
    y += 44
    d.text((x, y), P.get("activity_header", "RESIDENT ACTIVITY  (EVAL label)"), font=font(13, True), fill=MUTED)
    y += 20
    d.text((x, y), P.get("activity", ""), font=font(24, True), fill=WHITE)
    y += 34
    st = P.get("status", "IDLE")
    col = STATUS_COLOR.get(st, IDLE)
    d.rounded_rectangle([x, y, x + 200, y + 34], radius=10, fill=col)
    d.text((x + 12, y + 6), st, font=font(18, True), fill=BG)
    d.text((x + 214, y + 8), P.get("step", "")[:28], font=font(14), fill=WHITE)
    y += 46
    for header, lines in P.get("sections", []):
        d.text((x, y), header, font=font(13, True), fill=MUTED)
        y += 19
        for ln in lines:
            txt, colr = (ln if isinstance(ln, tuple) else (ln, WHITE))
            d.text((x, y), str(txt)[:52], font=font(14), fill=colr)
            y += 19
        y += 7
        if y > SCENE_H - 20:
            break


def _timeline(d, T: dict) -> None:
    y0 = SCENE_H
    d.text((26, y0 + 12), T.get("title", "ACTIVITY / INTERVENTION TIMELINE"), font=font(14, True), fill=MUTED)
    x0, x1 = 170, CANVAS[0] - 40
    tmax = max(1e-9, T["t_max"])
    sx = lambda t: x0 + (x1 - x0) * min(1.0, max(0.0, t / tmax))  # noqa: E731
    rows = T.get("rows", [])
    for i, (label, segs) in enumerate(rows):
        yy = y0 + 46 + i * 30
        d.text((26, yy - 8), label[:16], font=font(14, True), fill=WHITE)
        d.line([x0, yy, x1, yy], fill=(45, 52, 62), width=2)
        for t0, t1, colr, txt in segs:
            if t1 <= t0:
                continue
            d.rounded_rectangle([sx(t0), yy - 9, max(sx(t1), sx(t0) + 3), yy + 9], radius=6, fill=colr)
            if txt and sx(t1) - sx(t0) > 60:
                d.text((sx(t0) + 5, yy - 8), txt, font=font(11, True), fill=BG)
    ym = y0 + 46 + len(rows) * 30
    for t, colr, txt in T.get("markers", []):
        d.polygon([(sx(t) - 5, ym - 4), (sx(t) + 5, ym - 4), (sx(t), ym + 5)], fill=colr)
    leg = T.get("legend", "")
    if leg:
        d.text((x0, ym + 10), leg, font=font(11), fill=MUTED)
    tn = sx(T.get("t_now", 0))
    d.line([tn, y0 + 34, tn, CANVAS[1] - 26], fill=WHITE, width=2)
    d.text((tn - 22, CANVAS[1] - 22), T.get("t_now_label", ""), font=font(12, True), fill=WHITE)


def save_gif(frames: list[Image.Image], holds: list[int], path: Path, mp4: bool = True, gif_scale: float = 0.5) -> dict:
    """GIF (scaled by gif_scale to keep repository size bounded) with per-frame durations (holds x FRAME_MS) + MP4 at
    full 1400x750 resolution (imageio/ffmpeg)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sz = (int(CANVAS[0] * gif_scale), int(CANVAS[1] * gif_scale))
    pal = [f.resize(sz, Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=160) for f in frames]
    durs = [FRAME_MS * max(1, h) for h in holds]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=False, disposal=1)
    info = {"gif": str(path), "gif_size": list(sz), "frames": len(frames), "duration_s": sum(durs) / 1000}
    if mp4:
        try:
            import imageio.v2 as imageio
            w = imageio.get_writer(path.with_suffix(".mp4"), fps=10, codec="libx264", quality=7, macro_block_size=2)
            for f, h in zip(frames, holds):
                a = np.asarray(f)
                for _ in range(max(1, h)):
                    w.append_data(a)
            w.close()
            info["mp4"] = str(path.with_suffix(".mp4"))
        except Exception as e:  # noqa: BLE001
            info["mp4_error"] = f"{type(e).__name__}: {e}"[:200]
    return info


def title_card(title: str, lines: list[str], foot: str = "") -> Image.Image:
    im = Image.new("RGB", CANVAS, BG)
    d = ImageDraw.Draw(im)
    d.text((80, 120), title, font=font(40, True), fill=WHITE)
    y = 210
    for ln in lines:
        txt, col = ln if isinstance(ln, tuple) else (ln, WHITE)
        d.text((80, y), txt, font=font(24), fill=col)
        y += 40
    if foot:
        d.text((80, CANVAS[1] - 70), foot, font=font(16), fill=MUTED)
    return im


def concat_gif(segments: list[tuple[list, list]], path: Path) -> dict:
    frames, holds = [], []
    for f, h in segments:
        frames += f
        holds += h
    return save_gif(frames, holds, path)
