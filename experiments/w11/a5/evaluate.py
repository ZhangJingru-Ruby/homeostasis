"""A5 Stage 2, task 5: evaluate the FROZEN detector on the test split (seeds 210-219, all conditions) and on the saved G1
frames (RGB-only, 320x180, no depth). Privileged labels are read here only.

Guard: refuses to open the test split unless the parameter file is committed in git and unchanged since that commit
(params frozen before the first test evaluation). Writes an `opened` marker with time and params sha.

Unit of analysis: one observation = one config (seed, condition) = 4 views (2 poses x base/wrist). Zone-level rows:
(config, zone) for zone in {DESK, SHELF_SIDE}. Pre-declared promotion thresholds (spec): nominal presence recall >= 0.95,
absent-frame FP rate <= 0.02, zone accuracy given detection >= 0.95. FAIL is a reported result; never retune on test.
Usage: evaluate.py --a5 <A5 dir> --g1 <G1 dir> --out <A5>/eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import human_detector as hd  # noqa: E402
from calibrate import load_labels, load_view  # noqa: E402

PARAMS = HERE / "configs" / "a5_v1_params.json"
BG = HERE / "configs" / "a5_v1_bg.npz"
PROMOTION = {"nominal_presence_recall_min": 0.95, "absent_fp_max": 0.02, "zone_acc_given_detection_min": 0.95}


def wilson(k: int, n: int, z: float = 1.96) -> list | None:
    if n == 0:
        return None
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [round(k / n, 4), round(max(0.0, c - h), 4), round(min(1.0, c + h), 4), k, n]


def check_frozen() -> str:
    repo = HERE.parents[2]
    for f in (PARAMS, BG):
        rel = str(f.relative_to(repo))
        logged = subprocess.run(["git", "log", "--oneline", "-1", "--", rel], cwd=repo, capture_output=True,
                                text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=repo, capture_output=True,
                               text=True).stdout.strip()
        if not logged or dirty:
            raise SystemExit(f"STOP: {rel} is not committed / has uncommitted changes; freeze before the test split")
    return hashlib.sha256(PARAMS.read_bytes()).hexdigest()


def obs_rows(view_rows: list[dict], feats: dict, zones: dict, p: dict, rgb_only: bool, key) -> list[dict]:
    by = defaultdict(list)
    for r in view_rows:
        by[key(r)].append(r)
    out = []
    for k, rs in sorted(by.items()):
        agg = hd.aggregate([feats[r["view"]] for r in rs], zones, p, rgb_only=rgb_only)
        vf = [r.get("visible_fraction") for r in rs if r.get("visible_fraction") is not None]
        out.append({"obs": k, "cond": rs[0].get("cond", "g1"), "kind": rs[0].get("kind"),
                    "true_zone": rs[0]["true_zone"], "visible_fraction": min(vf) if vf else None,
                    "views": [r["view"] for r in rs], "agg": agg})
    return out


def occl_bin(vf) -> str:
    if vf is None:
        return "n/a"
    return ">=0.9" if vf >= 0.9 else "0.6-0.9" if vf >= 0.6 else "0.3-0.6" if vf >= 0.3 else "<0.3"


def metrics(obs: list[dict], zones) -> dict:
    groups = defaultdict(list)
    for o in obs:
        g = o["cond"] if o["cond"] not in ("distractor", "occlusion") else (
            f"distractor:{o['kind']}" if o["cond"] == "distractor" else f"occlusion:{occl_bin(o['visible_fraction'])}")
        groups[g].append(o)
        groups["ALL"].append(o)
    res = {}
    for g, os_ in sorted(groups.items()):
        pres_k = pres_n = fp_k = fp_n = zacc_k = zacc_n = 0
        miss_values = Counter()
        conf = Counter()
        zl = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
        for o in os_:
            det = [z for z in zones if o["agg"][z]["value"] == "detected"]
            inroom = o["true_zone"] in zones
            if inroom:
                pres_n += 1
                pres_k += bool(det)
                if det:
                    zacc_n += 1
                    zacc_k += det == [o["true_zone"]]
                if o["true_zone"] not in det:
                    miss_values[o["agg"][o["true_zone"]]["value"] + (
                        ":" + o["agg"][o["true_zone"]]["sub_reason"] if o["agg"][o["true_zone"]]["sub_reason"] else "")] += 1
            else:
                fp_n += 1
                fp_k += bool(det)
            for z in zones:
                pos, d = o["true_zone"] == z, o["agg"][z]["value"] == "detected"
                zl["tp" if pos and d else "fn" if pos else "fp" if d else "tn"] += 1
                conf[(o["true_zone"], z, o["agg"][z]["value"])] += 1
        res[g] = {"n_obs": len(os_), "presence_recall": wilson(pres_k, pres_n), "absent_fp_rate": wilson(fp_k, fp_n),
                  "zone_acc_given_detection": wilson(zacc_k, zacc_n),
                  "zone_level_fp_rate": wilson(zl["fp"], zl["fp"] + zl["tn"]),
                  "zone_level_recall": wilson(zl["tp"], zl["tp"] + zl["fn"]),
                  "missed_true_zone_value": dict(miss_values),
                  "confusion": {"|".join(k): v for k, v in sorted(conf.items())}}
    return res


def reliability(obs: list[dict], zones, p) -> list[dict]:
    bins = defaultdict(lambda: [0, 0])
    for o in obs:
        for z in zones:
            a = o["agg"][z]
            if a["value"] == "detected" and a["confidence"] is not None:
                b = bins[a["confidence"]]
                b[0] += o["true_zone"] == z
                b[1] += 1
    return [{"confidence": c, "empirical": wilson(k, n)} for c, (k, n) in sorted(bins.items())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a5", required=True)
    ap.add_argument("--g1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import tomllib
    a5, out = Path(a.a5), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = check_frozen()
    (out / "opened.json").write_text(json.dumps({"opened_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                 "params_sha256": sha}))
    cfg = tomllib.loads((HERE / "configs" / "a5_v1.toml").read_text())
    pj = json.loads(PARAMS.read_text())
    p, zones = pj["params"], pj["meta"]["zones"]
    bgs = dict(np.load(BG))

    # --- test split, RGB-D, all conditions
    rows = load_labels(a5, cfg["test_seeds"])
    feats = {}
    for r in rows:
        v = load_view(a5, r)
        feats[r["view"]] = hd.detect_view(v["rgb"], v["depth"], v["K"], v["T"], zones, p)
    obs = obs_rows(rows, feats, zones, p, False, key=lambda r: r["config"])
    m = metrics(obs, zones)
    nom = m["nominal"]
    promo = {"nominal_presence_recall": nom["presence_recall"], "absent_fp_rate": m["absent"]["absent_fp_rate"],
             "nominal_zone_acc_given_detection": nom["zone_acc_given_detection"]}
    promo["PASS"] = bool(nom["presence_recall"][0] >= PROMOTION["nominal_presence_recall_min"]
                         and m["absent"]["absent_fp_rate"][0] <= PROMOTION["absent_fp_max"]
                         and nom["zone_acc_given_detection"][0] >= PROMOTION["zone_acc_given_detection_min"])
    with open(out / "test_obs.jsonl", "w") as fh:
        for o in obs:
            fh.write(json.dumps(o) + "\n")
    (out / "test_views.json").write_text(json.dumps(feats))
    (out / "test_metrics.json").write_text(json.dumps({"metrics": m, "reliability": reliability(obs, zones, p),
                                                       "promotion": promo, "thresholds": PROMOTION}, indent=1))

    # --- saved G1 frames, RGB-only fallback (dev set, low-res; fixed-pose cameras from the A5 calibration frames)
    g1rows = [json.loads(x) for x in (a5 / "labels" / "g1_frames.jsonl").read_text().splitlines()]
    cams = {}
    for r in load_labels(a5, cfg["calib_seeds"][:1]):
        k = f"{r['pose']}_{r['camera']}"
        if k not in cams:
            v = load_view(a5, r)
            K = v["K"].copy()
            K[:2] *= 0.5
            cams[k] = (K, v["T"])
    from PIL import Image
    gfe = {}
    for r in g1rows:
        k = f"{r['pose']}_{r['camera']}"
        r["view"] = f"{r['run']}|{r['tick']}|{r['tag']}|{k}"
        rgb = np.asarray(Image.open(Path(a.g1) / r["file"]).convert("RGB"))
        K, T = cams[k]
        gfe[r["view"]] = hd.detect_view(rgb, None, K, T, zones, p, bg_rgb=bgs[k])
    gobs = obs_rows(g1rows, gfe, zones, p, True, key=lambda r: f"{r['run']}|{r['tick']}|{r['tag']}")
    with open(out / "g1_rgb_obs.jsonl", "w") as fh:
        for o in gobs:
            fh.write(json.dumps(o) + "\n")
    (out / "g1_rgb_metrics.json").write_text(json.dumps(metrics(gobs, zones), indent=1))
    print(json.dumps({"promotion": promo, "test_ALL": {k: m["ALL"][k] for k in ("presence_recall", "absent_fp_rate",
                                                                                  "zone_acc_given_detection")},
                      "g1_rgb_ALL": {k: metrics(gobs, zones)["ALL"][k] for k in ("presence_recall", "absent_fp_rate",
                                                                                   "zone_acc_given_detection")}},
                     indent=1))


if __name__ == "__main__":
    main()
