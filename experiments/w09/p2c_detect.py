"""W09 P2c step 2 (pixi env): frozen detector + SAM-2 on every box (estimator path).

Detections come from the frozen Gemini-ER-2-preview, cached by RGB sha256 (P2b results
are reused for byte-identical images); uncached images are called under a hard cap
($1.50, spec Q2). SAM-2 (TiPToP sam2_segment_objects) runs on ALL valid boxes of every
image -- no evaluator information is used anywhere in this script.

Usage: cd code/homeostasis && <pixi python> experiments/w09/p2c_detect.py --root <P2c> [--p2b <P2b>]
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]

INSTRUCTION = "put the book on the shelf"
MODEL = "gemini-robotics-er-2-preview"
THINKING_BUDGET = 0
CAP_USD = 1.50


def sha(rgb: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def p2b_cache(p2b: Path) -> dict:
    cache = {}
    for f in (p2b / "results" / "gemini").glob("*.json"):
        unit, vid = f.stem.split("__")
        rgb = np.load(p2b / "data" / unit / "views" / f"{vid}.npz")["rgb"]
        cache[sha(rgb)] = json.loads(f.read_text())
    return cache


def main() -> None:
    from PIL import Image
    from homeostasis.perception.detect import CostCapReached, CostLedger, GeminiDetector
    from tiptop.perception.sam2 import sam2_segment_objects

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--p2b", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true", help="P3 held-out: fresh detector calls only")
    ap.add_argument("--cap", type=float, default=CAP_USD)
    args = ap.parse_args()
    t0 = time.time()
    cache = {} if args.no_cache else p2b_cache(args.p2b or args.root.parent / "P2b")
    print("P2b cache entries:", len(cache))
    (args.root / "results").mkdir(exist_ok=True)
    det = GeminiDetector(MODEL, CostLedger(args.root / "results" / "gemini_ledger.jsonl", args.cap),
                         thinking_budget=THINKING_BUDGET, est_cost_per_call=0.006)
    units = sorted(d.name for d in (args.root / "data").iterdir() if d.is_dir())
    stats = {"cached": 0, "called": 0, "cap": 0, "boxes": 0}
    for unit in units:
        vdir = args.root / "data" / unit / "views"
        out_json = args.root / "data" / unit / "detections.json"
        dets = json.loads(out_json.read_text()) if out_json.exists() else {}
        files = sorted(vdir.glob("*.npz"))
        todo = []
        for f in files:
            if f.stem in dets:
                continue
            rgb = np.load(f)["rgb"]
            h = sha(rgb)
            if h in cache:
                c = cache[h]
                dets[f.stem] = {"bboxes": c["bboxes"], "atoms": c["atoms"], "status": c["status"],
                                "model_version": c["meta"].get("model_version"), "source": "p2b_cache", "rgb_sha256": h}
                stats["cached"] += 1
            else:
                todo.append((f, rgb, h))

        def call(item):
            f, rgb, h = item
            r = det.detect(rgb, INSTRUCTION, f"{unit}/{f.stem}")
            return f.stem, {"bboxes": r["bboxes"], "atoms": r["atoms"], "status": r["status"],
                            "model_version": r["meta"].get("model_version"), "source": "gemini_call", "rgb_sha256": h}

        with cf.ThreadPoolExecutor(4) as ex:
            for fut in cf.as_completed([ex.submit(call, it) for it in todo]):
                try:
                    k, v = fut.result()
                    dets[k] = v
                    stats["called"] += 1
                except CostCapReached as e:
                    stats["cap"] += 1
                    print("CAP:", e)
        out_json.write_text(json.dumps(dets))

        masks = {}
        for f in files:
            d = dets.get(f.stem)
            if d is None:
                continue
            valid = [i for i, b in enumerate(d["bboxes"]) if len(b.get("box_2d", [])) == 4]
            if not valid:
                continue
            rgb = np.load(f)["rgb"]
            ms = sam2_segment_objects(Image.fromarray(rgb), [d["bboxes"][i] for i in valid])
            for i, m in zip(valid, ms):
                masks[f"{f.stem}|{i}"] = np.packbits(np.asarray(m[0]) > 0.5)
            stats["boxes"] += len(valid)
        np.savez_compressed(args.root / "data" / unit / "sam_masks.npz", **masks)
        print(unit, {k: v for k, v in stats.items()}, f"spent ${det.ledger.spent:.3f}", flush=True)
    print("done", stats, f"spent ${det.ledger.spent:.3f}", f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
