"""W11 Phase IV V6 pipeline card: one ACTUAL sensor-derived PrplLab3D MOVE (control scene P1: spice prep slot, bowl park
slot, distinct appearance, resident away), shown stage by stage from the robot's own data:
  external RGB-D (declared corner mount) -> A4 instances + identity -> local look from P_back (wrist + base RGB-D) ->
  W09 fit_cube on the target's own masks -> NaN-built planning vector with per-field provenance -> BilevelPlanningAgent
  + CounterPick (open-loop plan) -> strict MOVE scoring on simulator truth (EVALUATOR).
  python experiments/w11/p4/v6_pipeline_card.py --out <media dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wp2_controls import make  # noqa: E402


def main(out: Path):
    import cv2
    import cube_tracker as ct
    from PIL import Image, ImageDraw, ImageFont
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_LEFT", "park")})
    o.observe(0.0, w, "AWAY")
    ext = [v for v in o.views_last if v["view"] == "ext-corner"][0]
    look = o.local_look("spice")
    wrist = [v for v in o.views_last if v["view"] == "P_back_wrist"][-1]
    rep = w.robot_move("spice", "COUNTER_RIGHT", 60.0)
    led = rep.get("planning_ledger") or {}
    F = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)  # noqa: E731
    cv = Image.new("RGB", (1920, 1080), (18, 22, 30))
    d = ImageDraw.Draw(cv)
    d.text((24, 16), "V6 · Sensor-derived PrplLab3D CounterPick: from RGB-D to a strict MOVE (one actual run)", font=F(28, True),
           fill=(240, 239, 236))

    def panel(img, x, y, title, sub):
        cv.paste(Image.fromarray(img).resize((600, 338)), (x, y))
        d.text((x, y + 344), title, font=F(19, True), fill=(240, 239, 236))
        d.text((x, y + 370), sub, font=F(16), fill=(170, 175, 185))
    e = ext["rgb"].copy()
    for dd in ct.detect_view(ext, o.bg["ext-corner"]):
        ys, xs = np.nonzero(dd["_mask"])
        cv2.rectangle(e, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (20, 220, 60), 2)
    panel(e, 24, 70, "1 external RGB-D (declared mount)", "A4 depth-background instances; identity by continuity from S0")
    dep = ext["depth"].copy()
    dep = np.clip((dep - 0.8) / 1.6, 0, 1)
    panel((cv2.applyColorMap((255 * (1 - dep)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]), 660, 70,
          "   depth channel (same view)", "background subtraction vs declared empty-scene depth")
    wr = wrist["rgb"].copy()
    for vn, m in look.get("_masks", []):
        if vn == "P_back_wrist":
            ys, xs = np.nonzero(m)
            cv2.rectangle(wr, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (255, 210, 40), 3)
    panel(wr, 1296, 70, "2 local look: robot's own wrist camera at P_back", "target instance (nearest, margin test) -> fit_cube")
    y0 = 520
    d.text((24, y0), "3 Planning vector built from NaN (per-field provenance ledger)", font=F(20, True), fill=(240, 239, 236))
    for k, (f, v) in enumerate((led.get("fields") or {}).items()):
        d.text((24, y0 + 34 + 27 * k), f"{f:16s} {v}"[:118], font=F(16), fill=(200, 205, 215))
    ev = rep.get("_eval_planning_pose_error", {})
    d.text((24, y0 + 34 + 27 * 7), "EVALUATOR planning-pose error vs simulator truth:", font=F(16, True), fill=(255, 196, 64))
    for k, (c, e2) in enumerate(ev.items()):
        d.text((24, y0 + 34 + 27 * (8 + k)), f"  {c}: xyz {e2['xyz_err_mm']} mm, yaw {e2['yaw_err_deg']} deg", font=F(16),
               fill=(255, 196, 64))
    x1 = 1296
    d.text((x1, y0), "4 BilevelPlanningAgent + CounterPick", font=F(20, True), fill=(240, 239, 236))
    rows = [("planner input", "reconstructed vector"), ("plan length", rep.get("plan_length")),
            ("planning time", f"{rep.get('planning_time_s')} s"), ("completion", rep.get("completion")),
            ("grasped", rep.get("grasped_sequence")), ("non-target max disp.", rep.get("max_nontarget_disp_mm")),
            ("reverted steps", rep.get("reverted_steps")), ("hand empty", rep.get("hand_empty")),
            ("STRICT full MOVE", rep.get("full_move_strict"))]
    for k, (a, b) in enumerate(rows):
        d.text((x1, y0 + 34 + 30 * k), a, font=F(17), fill=(170, 175, 185))
        d.text((x1 + 230, y0 + 34 + 30 * k), str(b)[:44], font=F(17, True),
               fill=(90, 220, 120) if a.startswith("STRICT") and b else (240, 239, 236))
    d.text((24, 1040), "Execution is open-loop (the agent plans once at reset). Strict scoring and the pose error are "
                       "evaluator-side (simulator truth). Remaining privileged inputs: background calibration, S0 identity "
                       "seed, declared geometry / model / camera mounts.", font=F(15), fill=(170, 175, 185))
    cv.save(out / "V6_pipeline_card.png")
    (out / "V6_pipeline_card.json").write_text(json.dumps({k: rep.get(k) for k in ("completion", "full_move_strict",
                                                          "plan_length", "_eval_planning_pose_error", "grasped_sequence",
                                                          "max_nontarget_disp_mm")} | {"ledger": led}, default=str, indent=1))
    w.close()
    print("ok", rep.get("full_move_strict"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args().out)
