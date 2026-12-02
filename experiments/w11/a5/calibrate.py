"""A5 Stage 2, task 4: fit detector parameters on the CALIBRATION split only (seeds 200-209).

Declared rule: only `nominal`, `holding` and `absent` frames are used for fitting; `occlusion` and `distractor`
conditions are stress tests and are never used for fitting, in either split. Privileged labels (proxy masks, true zone)
are read here and in evaluate.py only.

Fitting order (each step uses only the calibration split):
  1. colour gate: s_max = 99th pct of proxy-pixel saturation, v_min = 1st pct of proxy-pixel value (HSV, OpenCV units)
  2. per-view features with the declared geometry (zone radius, height band, proxy full height)
  3. (tau, n_min) by MAX MARGIN between tick-zone negatives and positives (v1.1 rule, set on the calibration split
     before the test split was opened; the v1.0 rule "largest tau with full recall" put tau at the edge of the
     positives): tau = midpoint(max negative score, min positive score); n_min = geometric midpoint of
     max(max negative n_px, n_min_component) and min positive n_px. Must still satisfy FP <= 0.02 on calibration.
  4. kappa: coverage truth per (pose, cam, zone) = median proxy px of nominal frames >= 50 (G1 tau_px); kappa = midpoint
     of the plateau of maximal tick-level agreement on frames where the zone is empty, rounded UP to the 0.05 grid
     (conservative: claims coverage less readily)
  5. confidence bins: tercile bins of calibration detection scores; Laplace-smoothed precision (TP+1)/(N+2)
  6. RGB-only fallback (for saved G1 frames, 320x180): empty-room background = per-(pose, cam) median of absent
     frames resized like G1 (PIL resize to 320x180); thresholds by the same recall-under-FP rule
Usage: calibrate.py --a5 <A5 dir> --out <repo>/experiments/w11/a5/configs
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import human_detector as hd  # noqa: E402

FIT_CONDS = ("nominal", "holding", "absent")
GEOMETRY = {"zone_radius_m": 0.55, "h_lo": 0.25, "h_hi": 1.9, "full_height_m": 1.62, "max_range_m": 8.0,
            "occl_margin_m": 0.15, "n_min_component": 50}
FP_MAX = 0.02


def load_labels(a5: Path, seeds) -> list[dict]:
    rows = []
    for s in seeds:
        rows += [json.loads(x) for x in (a5 / "labels" / f"a5_frames_seed{s}.jsonl").read_text().splitlines()]
    return rows


def load_view(a5: Path, row: dict) -> dict:
    z = np.load(a5 / "data" / row["file"])
    return {"rgb": z["rgb"], "depth": z["depth"].astype(np.float32), "K": z["K"], "T": z["T"]}


def to_g1_format(v: dict) -> dict:
    """Mimic the saved G1 frames: PIL resize to 320x180, RGB only; intrinsics scaled by 0.5."""
    from PIL import Image
    K = v["K"].copy()
    K[:2] *= 0.5
    return {"rgb": np.asarray(Image.fromarray(v["rgb"]).resize((320, 180))), "depth": None, "K": K, "T": v["T"]}


def tick_table(rows: list[dict], feats: dict, zones: dict, p: dict, rgb_only=False) -> list[dict]:
    """Per (config) aggregate over its views -> rows with truth and per-zone result."""
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["config"]].append(r)
    out = []
    for cfg, rs in sorted(by_cfg.items()):
        agg = hd.aggregate([feats[r["view"]] for r in rs], zones, p, rgb_only=rgb_only)
        out.append({"config": cfg, "cond": rs[0]["cond"], "kind": rs[0].get("kind"), "true_zone": rs[0]["true_zone"],
                    "visible_fraction": min([r["visible_fraction"] for r in rs if r["visible_fraction"] is not None],
                                            default=None),
                    "agg": agg})
    return out


def rates(ticks: list[dict], zones) -> dict:
    tp = fn = fp = tn = 0
    for t in ticks:
        for z in zones:
            pos, det = t["true_zone"] == z, t["agg"][z]["value"] == "detected"
            tp += pos and det
            fn += pos and not det
            fp += (not pos) and det
            tn += (not pos) and not det
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": tp / max(1, tp + fn), "fp_rate": fp / max(1, fp + tn)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import tomllib
    a5, out = Path(a.a5), Path(a.out)
    cfg = tomllib.loads((HERE / "configs" / "a5_v1.toml").read_text())
    g1 = tomllib.loads((HERE.parent / "g1" / "configs" / "g1_v1.toml").read_text())
    zones = hd.declared_zones(g1["zones"], GEOMETRY["zone_radius_m"])
    rows = [r for r in load_labels(a5, cfg["calib_seeds"]) if r["cond"] in FIT_CONDS]
    views = {r["view"]: load_view(a5, r) for r in rows}

    # 1. colour gate from proxy pixels (privileged masks: calibration only)
    S, V = [], []
    for s in cfg["calib_seeds"]:
        m = np.load(a5 / "labels" / "masks" / f"seed{s}.npz")
        for r in rows:
            if r["seed"] == s and r["cond"] == "nominal" and r["proxy_px"] > 0:
                mask = np.unpackbits(m[r["view"]])[: 360 * 640].reshape(360, 640).astype(bool)
                hsv = cv2.cvtColor(views[r["view"]]["rgb"], cv2.COLOR_RGB2HSV)
                S.append(hsv[..., 1][mask])
                V.append(hsv[..., 2][mask])
    S, V = np.concatenate(S), np.concatenate(V)
    p = dict(GEOMETRY, s_max=int(np.percentile(S, 99)), v_min=int(np.percentile(V, 1)))

    # 2. per-view features
    feats = {vid: hd.detect_view(v["rgb"], v["depth"], v["K"], v["T"], zones, p) for vid, v in views.items()}

    # 3. (tau, n_min)
    grid, best = [], None
    for tau in np.round(np.arange(0.05, 0.96, 0.05), 2):
        for nmin in (50, 100, 200, 400, 800, 1600):
            q = dict(p, tau=float(tau), n_min=nmin, kappa=0.3, conf_bin_edges=[0.0], conf_bin_precision=[1.0])
            rt = rates(tick_table(rows, feats, zones, q), zones)
            grid.append({"tau": float(tau), "n_min": nmin, **rt})
            if rt["fp_rate"] <= FP_MAX:
                key = (rt["recall"], tau, nmin)
                if best is None or key > best[0]:
                    best = (key, float(tau), nmin)
    if best is None:
        raise SystemExit("STOP: no (tau, n_min) meets FP <= 0.02 on the calibration split")
    bz = defaultdict(lambda: (0.0, 0))
    truth = {}
    for r in rows:
        for z in zones:
            k = (r["config"], z)
            f = feats[r["view"]][z]
            bz[k] = max(bz[k], (f["score"], f["n_px"]))
            truth[k] = r["true_zone"] == z
    pos = [v for k, v in bz.items() if truth[k]]
    neg = [v for k, v in bz.items() if not truth[k]]
    margin = {"min_pos_score": min(s for s, _ in pos), "max_neg_score": max(s for s, _ in neg),
              "min_pos_npx": min(n for _, n in pos), "max_neg_npx": max(n for _, n in neg)}
    p.update(tau=round(0.5 * (margin["max_neg_score"] + margin["min_pos_score"]), 3),
             n_min=int(round(float(np.sqrt(max(margin["max_neg_npx"], p["n_min_component"]) * margin["min_pos_npx"])))))
    chk = rates(tick_table(rows, feats, zones, dict(p, kappa=0.3, conf_bin_edges=[0.0], conf_bin_precision=[1.0])),
                zones)
    if chk["fp_rate"] > FP_MAX:
        raise SystemExit(f"STOP: max-margin threshold violates FP <= 0.02 on calibration: {chk}")

    # 4. kappa against coverage truth
    med = defaultdict(list)
    for r in rows:
        if r["cond"] == "nominal":
            med[(r["pose"], r["camera"], r["true_zone"])].append(r["proxy_px"])
    cov_view = {k: float(np.median(v)) >= 50 for k, v in med.items()}
    cov_zone = {z: any(c for (ps, cam, zz), c in cov_view.items() if zz == z) for z in zones}
    kgrid = []
    for kappa in np.round(np.arange(0.05, 0.96, 0.05), 2):
        q = dict(p, kappa=float(kappa), conf_bin_edges=[0.0], conf_bin_precision=[1.0])
        agree = n = 0
        for t in tick_table(rows, feats, zones, q):
            for z in zones:
                if t["true_zone"] == z:
                    continue
                n += 1
                agree += (t["agg"][z]["value"] == "not_detected_covered") == cov_zone[z]
        kgrid.append({"kappa": float(kappa), "agreement": agree / max(1, n), "n": n})
    top = max(r["agreement"] for r in kgrid)
    plateau = [r["kappa"] for r in kgrid if r["agreement"] == top]
    kb = {"plateau": [min(plateau), max(plateau)], "agreement": top}
    p["kappa"] = round(float(np.ceil((0.5 * (min(plateau) + max(plateau))) / 0.05 - 1e-9) * 0.05), 2)

    # 5. confidence bins
    det_scores = []
    for t in tick_table(rows, feats, zones, dict(p, conf_bin_edges=[0.0], conf_bin_precision=[1.0])):
        det_scores += [t["agg"][z]["score"] for z in zones if t["agg"][z]["value"] == "detected"]
    # tercile bins of calibration detection scores (every bin populated; fixed before the test split is opened)
    edges = sorted(set([p["tau"]] + [round(float(q), 4) for q in np.quantile(det_scores, [1 / 3, 2 / 3])]))
    p.update(conf_bin_edges=edges, conf_bin_precision=[1.0] * len(edges))
    cnt = [[0, 0] for _ in edges]
    for t in tick_table(rows, feats, zones, p):
        for z in zones:
            a_ = t["agg"][z]
            if a_["value"] == "detected":
                i = int(np.clip(np.searchsorted(edges, a_["score"], side="right") - 1, 0, len(edges) - 1))
                cnt[i][0] += t["true_zone"] == z
                cnt[i][1] += 1
    p["conf_bin_precision"] = [round((tp + 1) / (n + 2), 4) for tp, n in cnt]
    p["conf_bin_counts"] = cnt

    # 6. RGB-only fallback
    bg = defaultdict(list)
    g1v = {}
    for r in rows:
        v = to_g1_format(views[r["view"]])
        g1v[r["view"]] = v
        if r["cond"] == "absent":
            bg[f"{r['pose']}_{r['camera']}"].append(v["rgb"])
    bgs = {k: np.median(np.stack(v), axis=0).astype(np.uint8) for k, v in bg.items()}
    best_rgb = None
    for diff in (20, 30, 45, 60):            # same max-margin rule; diff with the largest score margin, ties -> larger
        q0 = dict(p, rgb_bg_diff=diff, rgb_n_min_component=10)
        f2 = {}
        for r in rows:
            v = g1v[r["view"]]
            f2[r["view"]] = hd.detect_view(v["rgb"], None, v["K"], v["T"], zones, q0,
                                           bg_rgb=bgs[f"{r['pose']}_{r['camera']}"])
        bz2 = defaultdict(lambda: (0.0, 0))
        for r in rows:
            for z in zones:
                bz2[(r["config"], z)] = max(bz2[(r["config"], z)], (f2[r["view"]][z]["score"], f2[r["view"]][z]["n_px"]))
        ps = [v for k, v in bz2.items() if truth[k]]
        ns = [v for k, v in bz2.items() if not truth[k]]
        mg = min(s for s, _ in ps) - max(s for s, _ in ns)
        q = dict(q0, rgb_tau=round(0.5 * (max(s for s, _ in ns) + min(s for s, _ in ps)), 3),
                 rgb_n_min=int(round(float(np.sqrt(max(max(n for _, n in ns), 10) * min(n for _, n in ps))))),
                 rgb_kappa_fov=p["kappa"])
        rt = rates(tick_table(rows, f2, zones, q, rgb_only=True), zones)
        key = (mg, diff)
        if rt["fp_rate"] <= FP_MAX and (best_rgb is None or key > best_rgb[0]):
            best_rgb = (key, q, rt)
    if best_rgb is not None:
        p.update({k: best_rgb[1][k] for k in ("rgb_bg_diff", "rgb_n_min_component", "rgb_tau", "rgb_n_min",
                                              "rgb_kappa_fov")})
        best_rgb = (best_rgb[0], None, None, None, dict(best_rgb[2], margin=best_rgb[0][0]))

    final = rates(tick_table(rows, feats, zones, p), zones)
    meta = {"version": "a5_v1", "fit_split": cfg["calib_seeds"], "fit_conditions": list(FIT_CONDS),
            "n_views": len(rows), "colour_pixels": int(S.size), "zones": zones, "coverage_truth_zone": cov_zone,
            "coverage_truth_view": {"|".join(k): v for k, v in cov_view.items()}, "calib_rates": final,
            "rgb_calib_rates": None if best_rgb is None else best_rgb[4], "kappa_plateau": kb,
            "margin": margin, "rule_version": "v1.1 (max-margin tau / n_min, plateau-midpoint kappa)"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "a5_v1_params.json").write_text(json.dumps({"params": p, "meta": meta}, indent=1))
    np.savez_compressed(out / "a5_v1_bg.npz", **bgs)
    (out / "a5_v1_calib_grid.json").write_text(json.dumps({"tau_nmin": grid, "kappa": kgrid}, indent=0))
    print(json.dumps({"params": {k: v for k, v in p.items() if not isinstance(v, list)}, "calib": final,
                      "rgb": None if best_rgb is None else best_rgb[4]}, indent=1))


if __name__ == "__main__":
    main()
