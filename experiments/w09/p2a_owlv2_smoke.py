"""W09 P2a B5: OWLv2 functional GPU smoke test (NOT a detector evaluation; no tuning).

Run in the TiPToP pixi env:
  <pixi python> experiments/w09/p2a_owlv2_smoke.py --image <P1>/viz/seed0_best_cube_and_shelf_views.png --out <P2a>/owlv2
Left half of the image is used. Queries fixed; threshold-free top-3 by raw score per query.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODELS = ["google/owlv2-large-patch14-ensemble", "google/owlv2-base-patch16-ensemble"]
QUERIES = ["a book", "a shelf"]
COLORS = {"a book": "red", "a shelf": "blue"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    full = Image.open(args.image).convert("RGB")
    w, h = full.size
    img = full.crop((0, 0, w // 2, h))
    res = {"image": str(args.image), "crop_size": img.size, "queries": QUERIES,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "models": {}}
    overlays = []
    for name in MODELS:
        proc = Owlv2Processor.from_pretrained(name)
        model = Owlv2ForObjectDetection.from_pretrained(name).to("cuda").eval()
        inputs = proc(text=[QUERIES], images=img, return_tensors="pt").to("cuda")
        # target size: processor pads to square; boxes are relative to padded square
        side = max(img.size)

        def run():
            with torch.no_grad():
                out = model(**inputs)
            torch.cuda.synchronize()
            return out

        torch.cuda.reset_peak_memory_stats()
        run()  # warm-up
        times = []
        for _ in range(5):
            t = time.perf_counter()
            out = run()
            times.append(time.perf_counter() - t)
        peak = torch.cuda.max_memory_allocated() / 2**20
        # per-query top-3 straight from logits (no NMS, no threshold); boxes are cxcywh normalized to the padded square
        probs = torch.sigmoid(out.logits[0]).cpu()  # (num_boxes, num_queries)
        cxcywh = out.pred_boxes[0].cpu() * side
        xyxy = torch.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                            cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], dim=1)
        top = {}
        for qi, q in enumerate(QUERIES):
            idx = probs[:, qi].argsort(descending=True)[:3]
            top[q] = [{"box_xyxy": [round(float(v), 1) for v in xyxy[i]], "score": round(float(probs[i, qi]), 4)} for i in idx]
        res["models"][name] = {"warm_latency_median_s": statistics.median(times), "latencies_s": times,
                               "peak_gpu_mem_MiB": peak, "top3": top}
        overlays.append((name, top))
        del model, inputs, out
        torch.cuda.empty_cache()
    # overlay: one panel per model (top-1 per query)
    panels = []
    for name, top in overlays:
        p = img.copy()
        d = ImageDraw.Draw(p)
        for q, lst in top.items():
            for rank, b in enumerate(lst[:1]):
                d.rectangle(b["box_xyxy"], outline=COLORS[q], width=3)
                d.text((b["box_xyxy"][0] + 3, b["box_xyxy"][1] + 3), f"{q} {b['score']:.3f}", fill=COLORS[q])
        d.text((5, 5), name.split("/")[1], fill="white")
        panels.append(p)
    canvas = Image.new("RGB", (img.width * len(panels), img.height))
    for i, p in enumerate(panels):
        canvas.paste(p, (i * img.width, 0))
    args.out.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out / "smoke_overlay.png")
    (args.out / "smoke.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
