"""W09 P2b detector bake-off runner (spec 2026-11-17 p2b; pre-registered at ccb9bf2).

Runs in the TiPToP pixi env. Stages (in order):
  owl        both OWLv2 arms, threshold-free top-1 per query, on every captured image
  calibrate  tau per OWLv2 model = argmax F1 on the C split only -> results/tau.json (frozen)
  openai     --probe: one call, measured cost -> projection for N + S top-2 (256 calls);
             --run:   all 256 calls (resumable), <=4 in flight, hard cap via ledger
  sam        TiPToP SAM-2 on true-positive boxes (cube; shelf) for every arm
  evaluate   metrics, gates, predeclared selection -> metrics.json
The detector stages read views/ only; evaluator/ is read by calibrate/sam(TP choice)/evaluate.

Usage: cd code/homeostasis && <pixi python> experiments/w09/p2b_detect.py <stage> --root <P2b>
"""

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]

import p2b_metrics as M  # noqa: E402

INSTRUCTION = "put the book on the shelf"
OPENAI_MODEL = "gpt-5.5-2026-04-23"
CAP_USD = 2.00
OWL = {"owlv2-large-patch14-ensemble": ("google/owlv2-large-patch14-ensemble", "95e26936e865f87db1742128404b3c035d47d89d"),
       "owlv2-base-patch16-ensemble": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d")}
GEMINI_MODEL = "gemini-robotics-er-2-preview"  # amendment C' (ER-1.6 retired)
ARMS = ("gemini", "openai", *OWL)
W, H = 640, 360


# ------------------------------------------------------------------ index / io
def load_index(root: Path) -> list[dict]:
    rows = []
    for u in json.loads((root / "index.json").read_text())["units"]:
        for j, r in enumerate(u["images"]):
            if u["kind"] == "N":
                s = "N"
            elif j < 2:
                s = f"S{u['split']}_pos"
            else:
                s = f"S{u['split']}_neg"
            rows.append(dict(r, key=f"{r['unit']}/{r['id']}", set=s, kind=u["kind"], split=u["split"]))
    return rows


def view(root: Path, row: dict) -> dict:
    z = np.load(root / "data" / row["unit"] / "views" / f"{row['id']}.npz")
    return {k: z[k] for k in z.files}


def evaluator(root: Path, row: dict) -> dict:
    z = np.load(root / "data" / row["unit"] / "evaluator" / f"{row['id']}.npz")
    return {"cube": z["cube"], "shelf": z["shelf"]}


def openai_rows(rows):
    return [r for r in rows if r["set"] in ("N", "SC_pos", "SE_pos")]


def res_dir(root: Path) -> Path:
    d = root / "results"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ stages
def stage_owl(root: Path) -> None:
    from homeostasis.perception.detect import OWLv2Detector
    rows = load_index(root)
    for name, (mid, rev) in OWL.items():
        det = OWLv2Detector(mid, rev)
        det.top1(view(root, rows[0])["rgb"], INSTRUCTION)  # warm-up
        out = {r["key"]: det.top1(view(root, r)["rgb"], INSTRUCTION) for r in rows}
        (res_dir(root) / f"owl_{name}.json").write_text(json.dumps(
            {"model_id": mid, "revision": rev, "instruction": INSTRUCTION, "top1": out}))
        lat = [v["latency_s"] for v in out.values()]
        print(name, len(out), "images, median latency %.3f s" % np.median(lat))


def gt_cube_box(root, r):
    return M.mask_box(evaluator(root, r)["cube"])


def stage_calibrate(root: Path) -> None:
    rows = [r for r in load_index(root) if r["set"] in ("SC_pos", "SC_neg")]
    out = {"rule": "argmax F1 on C only (grid 0.01-0.50); ties -> grid value nearest midpoint",
           "n_pos": sum(r["set"] == "SC_pos" for r in rows), "n_neg": sum(r["set"] == "SC_neg" for r in rows)}
    for name in OWL:
        top1 = json.loads((res_dir(root) / f"owl_{name}.json").read_text())["top1"]
        sc, ious, pos = [], [], []
        for r in rows:
            t = top1[r["key"]]["top1"]["book"]
            gt = gt_cube_box(root, r)
            sc.append(t["score"])
            ious.append(M.iou(M.box2d_to_xyxy(t["box_2d"], W, H), gt) if gt is not None else 0.0)
            pos.append(r["cube_px"] >= M.PX_POS)
        out[name] = M.calibrate_tau(np.array(sc), np.array(ious), np.array(pos))
        print(name, {k: v for k, v in out[name].items() if k != "curve"})
    tau = res_dir(root) / "tau.json"
    if tau.exists():
        raise SystemExit("tau.json already exists (frozen); refusing to overwrite")
    out["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    tau.write_text(json.dumps(out, indent=1))


def _openai_detector(root: Path, effort):
    from homeostasis.perception.detect import CostLedger, OpenAIDetector
    cfg = json.loads((res_dir(root) / "openai_config.json").read_text()) if effort is None else None
    eff = effort if effort is not None else cfg["reasoning_effort"]
    est = 0.05 if cfg is None else cfg["reserve_per_call_usd"]
    return OpenAIDetector(OPENAI_MODEL, CostLedger(res_dir(root) / "openai_ledger.jsonl", CAP_USD),
                          reasoning_effort=eff, est_cost_per_call=est)


def stage_openai(root: Path, probe: bool) -> None:
    rows = openai_rows(load_index(root))
    odir = res_dir(root) / "openai"
    odir.mkdir(exist_ok=True)

    def path(r):
        return odir / (r["key"].replace("/", "__") + ".json")

    if probe:
        r = rows[0]  # first image in index order (no evaluator info used)
        for effort in ("none", "minimal", "low"):
            det = _openai_detector(root, effort)
            res = det.detect(view(root, r)["rgb"], INSTRUCTION, r["key"])
            err = res["meta"].get("error", "")
            if res["status"] == "transport_error" and "reasoning" in err.lower():
                print("effort", effort, "rejected:", err[:160])
                continue
            break
        m = res["meta"]
        print(json.dumps({k: m.get(k) for k in ("status", "reasoning_effort", "resolved_model", "input_tokens",
                                                 "output_tokens", "reasoning_tokens", "cost_usd", "latency_s")}))
        if res["status"] != "ok":
            print("raw:", (m.get("raw_text") or m.get("error", ""))[:600])
            raise SystemExit(2)
        path(r).write_text(json.dumps(res))
        proj = m["cost_usd"] * len(rows)
        cfg = {"model": OPENAI_MODEL, "reasoning_effort": m["reasoning_effort"], "probe_cost_usd": m["cost_usd"],
               "reserve_per_call_usd": round(1.5 * m["cost_usd"], 6), "n_calls_planned": len(rows),
               "projected_total_usd": proj, "cap_usd": CAP_USD}
        (res_dir(root) / "openai_config.json").write_text(json.dumps(cfg, indent=1))
        print(f"projected total for {len(rows)} calls: ${proj:.3f} (cap ${CAP_USD:.2f})")
        if proj > CAP_USD:
            print("PROJECTION EXCEEDS CAP -> stop and ask Ruby")
            raise SystemExit(3)
        return

    det = _openai_detector(root, None)
    todo = [r for r in rows if not path(r).exists()]
    print(f"{len(todo)} calls to make, spent so far ${det.ledger.spent:.3f}")

    def one(r):
        res = det.detect(view(root, r)["rgb"], INSTRUCTION, r["key"])
        path(r).write_text(json.dumps(res))
        return res["status"]

    from homeostasis.perception.detect import CostCapReached
    stats = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for f in cf.as_completed(futs):
            try:
                s = f.result()
            except CostCapReached as e:
                s = "cap_reached"
                print("CAP:", e)
            stats[s] = stats.get(s, 0) + 1
    print(stats, f"spent ${det.ledger.spent:.3f}")


def stage_gemini(root: Path, probe: bool) -> None:
    """Amendment C' (beb7707): Gemini-ER-2-preview, same images / process as OpenAI."""
    from homeostasis.perception.detect import CostCapReached, CostLedger, GeminiDetector
    rows = openai_rows(load_index(root))
    gdir = res_dir(root) / "gemini"
    gdir.mkdir(exist_ok=True)
    cfg_p = res_dir(root) / "gemini_config.json"

    def path(r):
        return gdir / (r["key"].replace("/", "__") + ".json")

    def det(budget, est):
        return GeminiDetector(GEMINI_MODEL, CostLedger(res_dir(root) / "gemini_ledger.jsonl", CAP_USD),
                              thinking_budget=budget, est_cost_per_call=est)

    if probe:
        r = rows[0]  # same probe image as OpenAI (index order, no evaluator info)
        for budget in (0, 128, 512):
            res = det(budget, 0.02).detect(view(root, r)["rgb"], INSTRUCTION, r["key"])
            err = res["meta"].get("error", "")
            if res["status"] == "transport_error" and "think" in err.lower():
                print("thinking_budget", budget, "rejected:", err[:200])
                continue
            break
        m = res["meta"]
        print(json.dumps({k: m.get(k) for k in ("status", "thinking_budget", "model_version", "input_tokens",
                                                 "output_tokens", "reasoning_tokens", "cost_usd", "latency_s")}))
        if res["status"] != "ok":
            print("raw:", (m.get("raw_text") or m.get("error", ""))[:600])
            raise SystemExit(2)
        path(r).write_text(json.dumps(res))
        # OpenAI's probe under-predicted (negative view, short output) -> project with 3x output tokens
        proj = (m["input_tokens"] * 1e-6 + 3 * m["output_tokens"] * 5e-6) * len(rows)
        cfg = {"model": GEMINI_MODEL, "thinking_budget": m["thinking_budget"], "probe_cost_usd": m["cost_usd"],
               "reserve_per_call_usd": round(max(3 * m["cost_usd"], 0.002), 6), "n_calls_planned": len(rows),
               "projected_total_usd": proj, "cap_usd": CAP_USD}
        cfg_p.write_text(json.dumps(cfg, indent=1))
        print(f"projected total for {len(rows)} calls (3x output tokens): ${proj:.3f} (cap ${CAP_USD:.2f})")
        if proj > CAP_USD:
            print("PROJECTION EXCEEDS CAP -> stop and ask Ruby")
            raise SystemExit(3)
        return

    cfg = json.loads(cfg_p.read_text())
    d = det(cfg["thinking_budget"], cfg["reserve_per_call_usd"])
    todo = [r for r in rows if not path(r).exists()]
    print(f"{len(todo)} calls to make, spent so far ${d.ledger.spent:.3f}")

    def one(r):
        res = d.detect(view(root, r)["rgb"], INSTRUCTION, r["key"])
        path(r).write_text(json.dumps(res))
        return res["status"]

    stats = {}
    with cf.ThreadPoolExecutor(4) as ex:
        for f in cf.as_completed([ex.submit(one, r) for r in todo]):
            try:
                s = f.result()
            except CostCapReached as e:
                s = "cap_reached"
                print("CAP:", e)
            stats[s] = stats.get(s, 0) + 1
    print(stats, f"spent ${d.ledger.spent:.3f}")


def arm_detections(root: Path, rows: list[dict]) -> dict:
    """arm -> key -> {"bboxes", "atoms", "status", "latency_s", "cost_usd"}"""
    from homeostasis.perception.detect import OWLv2Detector
    out = {}
    tau = json.loads((res_dir(root) / "tau.json").read_text())
    for name in OWL:
        top1 = json.loads((res_dir(root) / f"owl_{name}.json").read_text())["top1"]
        d = {}
        for r in rows:
            bb, at = OWLv2Detector.threshold(top1[r["key"]], tau[name]["tau"])
            d[r["key"]] = {"bboxes": bb, "atoms": at, "status": "ok", "latency_s": top1[r["key"]]["latency_s"],
                           "cost_usd": 0.0}
        out[name] = d
    for vlm in ("openai", "gemini"):
        d = {}
        for r in openai_rows(rows):
            p = res_dir(root) / vlm / (r["key"].replace("/", "__") + ".json")
            if p.exists():
                x = json.loads(p.read_text())
                d[r["key"]] = {"bboxes": x["bboxes"], "atoms": x["atoms"], "status": x["status"],
                               "latency_s": x["meta"].get("latency_s"), "cost_usd": x["meta"].get("cost_usd", 0.0)}
        if d:
            out[vlm] = d
    return out


def stage_sam(root: Path) -> None:
    from PIL import Image
    from tiptop.perception.sam2 import sam2_segment_objects
    rows = load_index(root)
    dets = arm_detections(root, rows)
    masks = {}
    for arm, d in dets.items():
        for r in rows:
            if r["key"] not in d or r["set"].endswith("_neg"):
                continue
            ev = evaluator(root, r)
            req = []
            for cls, m, thr in (("cube", ev["cube"], M.PX_POS), ("shelf", ev["shelf"], M.SHELF_POS)):
                if m.sum() < thr:
                    continue
                v, i, _ = M.best_class_iou(d[r["key"]]["bboxes"], cls, M.mask_box(m), W, H)
                if i is not None and v >= M.IOU_T:
                    req.append((cls, d[r["key"]]["bboxes"][i]))
            if not req:
                continue
            rgb = view(root, r)["rgb"]
            ms = sam2_segment_objects(Image.fromarray(rgb), [b for _, b in req])
            for (cls, _), mk in zip(req, ms):
                masks[f"{arm}|{r['key']}|{cls}"] = np.packbits(np.asarray(mk[0]) > 0.5)
        print(arm, "masks so far", len(masks))
    np.savez_compressed(res_dir(root) / "sam_masks.npz", **masks)


def _rate(k, n):
    lo, hi = M.wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else float("nan")), "ci95": [lo, hi]}


def stage_evaluate(root: Path) -> None:
    rows = load_index(root)
    dets = arm_detections(root, rows)
    sam = np.load(res_dir(root) / "sam_masks.npz")
    gts = {}
    res = {"instruction": INSTRUCTION, "gates": M.GATES, "arms": {}, "arms_all_images": {}}
    pers = {}
    for arm, d in dets.items():
        per = []
        for r in rows:
            if r["key"] not in d:
                continue
            ev = evaluator(root, r)
            gt = M.mask_box(ev["cube"])
            det = d[r["key"]]
            ci, ci_idx, any_cube = M.best_class_iou(det["bboxes"], "cube", gt, W, H)
            sgt = M.mask_box(ev["shelf"]) if ev["shelf"].sum() >= M.SHELF_POS else None
            si, _, _ = M.best_class_iou(det["bboxes"], "shelf", sgt, W, H)
            rec = {"key": r["key"], "unit": r["unit"], "set": r["set"], "camera": r["camera"], "cube_px": r["cube_px"],
                   "shelf_px": r["shelf_px"], "status": det["status"], "cube_iou": ci,
                   "any_iou": M.best_any_iou(det["bboxes"], gt, W, H), "any_cube_box": any_cube,
                   "shelf_iou": si, "labels": [b.get("label") for b in det["bboxes"]], "atoms": det["atoms"],
                   "latency_s": det["latency_s"], "cost_usd": det["cost_usd"]}
            mk = f"{arm}|{r['key']}|cube"
            if mk in sam.files and r["cube_px"] >= M.PX_POS:
                pm = np.unpackbits(sam[mk])[: H * W].reshape(H, W).astype(bool)
                g = ev["cube"]
                rec["mask_iou"] = float((pm & g).sum() / max((pm | g).sum(), 1))
                v = view(root, r)
                if r["unit"] not in gts:
                    gj = json.loads((root / "data" / r["unit"] / "evaluator" / "gt.json").read_text())
                    gts[r["unit"]] = [(b["center"], b["rot"], b["half"]) for b in gj["cube0"]]
                pts = M.backproject(v["depth"], v["K"], v["T"], pm)
                rec["prec3d_1cm"] = float((M.box_abs_sdf(pts, gts[r["unit"]]) <= 0.01).mean()) if len(pts) else 0.0
            per.append(rec)
        pers[arm] = per
        (res_dir(root) / f"per_image_{arm}.json").write_text(json.dumps(per))
    # Matched comparison: primary metrics on the images every arm processed (the OpenAI
    # cost cap stopped 8 calls); each arm's all-image summary is kept as secondary.
    common = set.intersection(*({p["key"] for p in per} for per in pers.values()))
    res["matched_images"] = len(common)
    res["not_run_by_any_arm"] = sorted({p["key"] for per in pers.values() for p in per} - common)
    for arm, per in pers.items():
        res["arms"][arm] = summarize([p for p in per if p["key"] in common])
        res["arms_all_images"][arm] = summarize(per)
    res["selection"] = select(res["arms"])
    (root / "metrics.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print_table(res)


def summarize(per: list[dict]) -> dict:
    E = [p for p in per if p["set"] in ("N", "SE_pos") and p["cube_px"] >= M.PX_POS]
    neg = [p for p in per if p["set"] == "N" and p["cube_px"] == 0]
    tp = lambda p: p["cube_iou"] >= M.IOU_T  # noqa: E731
    s = {"primary_recall": _rate(sum(map(tp, E)), len(E)),
         "label_agnostic_recall": _rate(sum(p["any_iou"] >= M.IOU_T for p in E), len(E)),
         "strata": {f"{a}-{b}": _rate(sum(tp(p) for p in E if a <= p["cube_px"] < b),
                                      sum(a <= p["cube_px"] < b for p in E)) for a, b in M.STRATA},
         "by_camera": {c: _rate(sum(tp(p) for p in E if p["camera"] == c), sum(p["camera"] == c for p in E))
                       for c in ("base", "wrist")},
         "by_set": {st: _rate(sum(tp(p) for p in E if p["set"] == st), sum(p["set"] == st for p in E))
                    for st in ("N", "SE_pos")},
         "C_recall": _rate(sum(tp(p) for p in per if p["set"] == "SC_pos"), sum(p["set"] == "SC_pos" for p in per)),
         "fp_view_rate": _rate(sum(p["any_cube_box"] for p in neg), len(neg))}
    ep = {}
    for p in E:
        ep.setdefault((p["set"], p["unit"]), []).append(tp(p))
    nN = [v for (st, _), v in ep.items() if st == "N"]
    nS = [v for (st, _), v in ep.items() if st == "SE_pos"]
    s["episodes_N_ge1"] = _rate(sum(any(v) for v in nN), len(nN))
    s["episodes_N_ge2"] = _rate(sum(sum(v) >= 2 for v in nN), len(nN))
    s["placements_SE_ge1"] = _rate(sum(any(v) for v in nS), len(nS))
    s["placements_SE_ge2"] = _rate(sum(sum(v) >= 2 for v in nS), len(nS))
    sh = [p for p in per if p["set"] == "N" and p["shelf_px"] >= M.SHELF_POS]
    s["shelf_recall"] = _rate(sum(p["shelf_iou"] >= M.IOU_T for p in sh), len(sh))
    s["shelf_episodes"] = _rate(sum(any(p["shelf_iou"] >= M.IOU_T for p in sh if p["unit"] == u)
                                    for u in {p["unit"] for p in sh}), len({p["unit"] for p in sh}))
    s["fail_rate"] = _rate(sum(p["status"] != "ok" for p in per), len(per))
    mi = [p["mask_iou"] for p in E if "mask_iou" in p]
    pr = [p["prec3d_1cm"] for p in E if "prec3d_1cm" in p]
    s["mask_iou_median"] = float(np.median(mi)) if mi else None
    s["prec3d_1cm_median"] = float(np.median(pr)) if pr else None
    s["prec3d_1cm_p10"] = float(np.percentile(pr, 10)) if pr else None
    lat = [p["latency_s"] for p in per if p["latency_s"] is not None]
    s["latency_median_s"] = float(np.median(lat)) if lat else None
    s["cost_total_usd"] = float(sum(p["cost_usd"] or 0 for p in per))
    s["cost_per_call_usd"] = s["cost_total_usd"] / max(len(per), 1)
    s["covisible_views"] = sum(p["cube_px"] >= M.PX_POS and p["shelf_px"] >= M.SHELF_POS for p in per)
    s["n_images"] = len(per)
    s["distinct_labels"] = sorted({lab for p in per for lab in p["labels"]})[:60]
    return s


def select(arms: dict) -> dict:
    g = M.GATES
    passes = {}
    for a, s in arms.items():
        passes[a] = {"G1": s["primary_recall"]["rate"] >= g["G1_recall"],
                     "G2": s["episodes_N_ge1"]["rate"] >= g["G2_episode_N"] and s["placements_SE_ge1"]["rate"] >= g["G2_episode_SE"],
                     "G3": s["fp_view_rate"]["rate"] <= g["G3_fp_rate"],
                     "G4": s["shelf_episodes"]["rate"] >= 1.0,
                     "G5": s["fail_rate"]["rate"] <= g["G5_fail_rate"]}
    ok = [a for a in arms if all(passes[a].values())]
    if not ok:
        return {"passes": passes, "chosen": None, "note": "no arm passes all gates -> STOP, Ruby decides"}
    best = max(arms[a]["primary_recall"]["rate"] for a in ok)
    local = [a for a in ok if a not in ("openai", "gemini") and arms[a]["primary_recall"]["rate"] >= best - M.LOCAL_PREF_MARGIN]
    pool = local or ok
    key = lambda a: (arms[a]["strata"]["200-1500"]["rate"] if arms[a]["strata"]["200-1500"]["n"] else 0,  # noqa: E731
                     arms[a]["prec3d_1cm_median"] or 0, -(arms[a]["latency_median_s"] or 0))
    chosen = max(pool, key=key)
    return {"passes": passes, "passing": ok, "local_preferred_pool": local, "chosen": chosen}


def print_table(res: dict) -> None:
    hdr = f"{'arm':30}{'recall':>14}{'small':>10}{'FPview':>10}{'epN':>6}{'plSE':>7}{'shelf':>7}{'fail':>6}{'mIoU':>6}{'p3d':>6}{'lat':>7}{'$':>7}"
    print(hdr)
    for a, s in res["arms"].items():
        r = s["primary_recall"]
        print(f"{a:30}{r['k']:>4}/{r['n']:<3}{r['rate']:.2f}"
              f"{s['strata']['200-1500']['k']:>5}/{s['strata']['200-1500']['n']:<4}"
              f"{s['fp_view_rate']['rate']:>10.3f}{s['episodes_N_ge1']['k']:>4}/3{s['placements_SE_ge1']['rate']:>7.2f}"
              f"{s['shelf_episodes']['k']:>5}/3{s['fail_rate']['rate']:>6.2f}"
              f"{(s['mask_iou_median'] or 0):>6.2f}{(s['prec3d_1cm_median'] or 0):>6.2f}"
              f"{(s['latency_median_s'] or 0):>7.2f}{s['cost_total_usd']:>7.3f}")
    print(json.dumps(res["selection"], indent=1))


def stage_viz(root: Path) -> None:
    """V4 meeting grid: rows = representative images (rule below), cols = arms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows = load_index(root)
    dets = arm_detections(root, rows)
    sam = np.load(res_dir(root) / "sam_masks.npz")
    per = {a: {p["key"]: p for p in json.loads((res_dir(root) / f"per_image_{a}.json").read_text())} for a in ARMS}
    by = {r["key"]: r for r in rows}
    pick = []  # predeclared picks (no detector output used except the FP row)
    pick.append(max((r for r in rows if r["unit"] == "N_seed0"), key=lambda r: r["cube_px"])["key"])
    pick.append(min((r for r in rows if r["set"] == "SE_pos" and "corner" in r["unit"]), key=lambda r: r["cube_px"])["key"])
    pick.append(max((r for r in rows if r["set"] == "SE_pos" and "ring0.32" in r["unit"]), key=lambda r: r["cube_px"])["key"])
    pick.append(min((r for r in rows if r["set"] == "N" and 200 <= r["cube_px"] < 1500), key=lambda r: r["cube_px"],
                    default=by[pick[0]])["key"])
    pick.append(max((r for r in rows if r["unit"] == "N_seed0"), key=lambda r: r["shelf_px"])["key"])
    fp = [k for a in ARMS for k, p in per[a].items() if p["set"] == "N" and p["cube_px"] == 0 and p["any_cube_box"]]
    pick.append(fp[0] if fp else next(r["key"] for r in rows if r["set"] == "N" and r["cube_px"] == 0))
    colors = {"cube": "red", "shelf": "deepskyblue", "other": "yellow"}
    fig, axes = plt.subplots(len(pick), len(ARMS), figsize=(5.2 * len(ARMS), 3.1 * len(pick)))
    for i, key in enumerate(pick):
        rgb = view(root, by[key])["rgb"]
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]
            ax.imshow(rgb)
            for cls in ("cube", "shelf"):
                mk = f"{arm}|{key}|{cls}"
                if mk in sam.files:
                    m = np.unpackbits(sam[mk])[: H * W].reshape(H, W)
                    ax.imshow(np.ma.masked_where(m == 0, m), alpha=0.45, cmap="autumn" if cls == "cube" else "winter")
            for b in dets[arm].get(key, {}).get("bboxes", []):
                if len(b.get("box_2d", [])) != 4:
                    continue
                x0, y0, x1, y1 = M.box2d_to_xyxy(b["box_2d"], W, H)
                c = colors[M.label_class(b["label"])]
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.8, ec=c))
                ax.text(x0, max(y0 - 3, 8), b["label"][:22], color=c, fontsize=7)
            p = per[arm].get(key)
            t = "not run" if p is None else f"cube IoU {p['cube_iou']:.2f} · GT {by[key]['cube_px']} px"
            ax.set_title(f"{arm[:22]} | {key.split('/')[0][:20]} {key.split('/')[1][:2]}\n{t}", fontsize=8)
            ax.axis("off")
    fig.suptitle(f'P2b detector bake-off · "{INSTRUCTION}" · red=cube-class, blue=shelf-class, yellow=other · '
                 "SAM-2 masks on TP boxes", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    (root / "viz").mkdir(exist_ok=True)
    fig.savefig(root / "viz" / "V4_detections_grid.png", dpi=110)
    print("picks:", pick)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["owl", "calibrate", "openai", "gemini", "sam", "evaluate", "viz"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    {"owl": lambda: stage_owl(args.root), "calibrate": lambda: stage_calibrate(args.root),
     "openai": lambda: stage_openai(args.root, args.probe), "gemini": lambda: stage_gemini(args.root, args.probe),
     "sam": lambda: stage_sam(args.root),
     "evaluate": lambda: stage_evaluate(args.root), "viz": lambda: stage_viz(args.root)}[args.stage]()
    print(f"{args.stage} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
