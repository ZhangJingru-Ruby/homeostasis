"""A5 figures V-A5a..e from REAL frames and evaluation outputs (test split + saved G1 frames).

Every figure carries a scope caption: proxy-specific detector, idealized noise-free simulated RGB-D, 2 fixed poses,
test seeds 210-219; object channel / MOVE planning not involved. Outcome colours are status colours and always come
with a text label (never colour alone).
Usage: a5_viz.py --a5 <A5 dir> --out <A5>/viz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import human_detector as hd  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
GOOD, SERIOUS, CRITICAL, NEUTRAL = "#0ca30c", "#ec835a", "#d03b3b", "#8a8984"
BLUE = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SCOPE = ("Scope: proxy-specific detector (white humanoid proxy), idealized noise-free simulated RGB-D, 2 fixed robot "
         "poses, test seeds 210-219. Object channel and MOVE planning not involved.")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})


def outcome(o: dict, z: str) -> str:
    pos, det = o["true_zone"] == z, o["agg"][z]["value"] == "detected"
    return "TP" if pos and det else "FN" if pos else "FP" if det else "TN"


def obs_outcome(o: dict, zones) -> str:
    oc = [outcome(o, z) for z in zones]
    if "FP" in oc:
        return "FP"
    if "FN" in oc:
        return "FN"
    return "TP" if "TP" in oc else "TN"


COL = {"TP": GOOD, "TN": NEUTRAL, "FN": SERIOUS, "FP": CRITICAL}


def wrist_view_for(o: dict, z: str | None) -> str:
    pose = {"DESK": "S2-6", "SHELF_SIDE": "S2-1"}.get(z, "S2-6")
    return next(v for v in o["views"] if v.endswith(f"_{pose}_wrist"))


def load_rgb(a5: Path, view: str, rows_by_view: dict) -> np.ndarray:
    return np.load(a5 / "data" / rows_by_view[view]["file"])["rgb"]


def panel(ax, a5, o, feats, rows_by_view, zones, title_extra=""):
    oc = obs_outcome(o, zones)
    z_focus = o["true_zone"] if o["true_zone"] in zones else next(
        (z for z in zones if o["agg"][z]["value"] == "detected"), "DESK")
    vid = wrist_view_for(o, z_focus)
    ax.imshow(load_rgb(a5, vid, rows_by_view))
    f = feats[vid][z_focus]
    if f["bbox"]:
        x, y, w, h = f["bbox"]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=2, ec=COL[oc]))
    vals = " · ".join(f"{z}: {o['agg'][z]['value']}" + (f" ({o['agg'][z]['sub_reason']})" if o["agg"][z]["sub_reason"]
                                                         else "") for z in zones)
    ax.set_title(f"{oc} — {o['obs']}{title_extra}\ntrue: {o['true_zone']} | {vals}", fontsize=7, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_edgecolor(COL[oc])
        s.set_linewidth(3)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a5, out = Path(a.a5), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pj = json.loads((HERE / "configs" / "a5_v1_params.json").read_text())
    zones = pj["meta"]["zones"]
    obs = [json.loads(x) for x in (a5 / "eval" / "test_obs.jsonl").read_text().splitlines()]
    feats = json.loads((a5 / "eval" / "test_views.json").read_text())
    tm = json.loads((a5 / "eval" / "test_metrics.json").read_text())
    rows = []
    for s in range(210, 220):
        rows += [json.loads(x) for x in (a5 / "labels" / f"a5_frames_seed{s}.jsonl").read_text().splitlines()]
    rbv = {r["view"]: r for r in rows}

    def group(o):
        if o["cond"] == "occlusion":
            vf = o["visible_fraction"]
            return "occlusion " + ("light" if vf is not None and vf >= 0.6 else "heavy")
        return o["cond"] + (f":{o['kind']}" if o["kind"] else "")

    groups = {}
    for o in obs:
        groups.setdefault(group(o), []).append(o)

    # V-A5a: one success and one failure (if any) per condition group
    picks = []
    for g, os_ in sorted(groups.items()):
        ok = [o for o in os_ if obs_outcome(o, zones) in ("TP", "TN")]
        bad = [o for o in os_ if obs_outcome(o, zones) in ("FP", "FN")]
        picks += [(g, ok[0])] if ok else []
        picks += [(g, bad[0])] if bad else []
    n = len(picks)
    cols = 4
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 2.9 * rws))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, (g, o) in zip(np.ravel(axs), picks):
        ax.axis("on")
        panel(ax, a5, o, feats, rbv, zones, f"  [{g}]")
    fig.suptitle("V-A5a  Detections on robot wrist views: one success and one failure per condition "
                 "(TP green · TN grey · FN orange · FP red; box = best colour-gated 3D component)", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.text(0.01, 0.003, SCOPE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out / "V-A5a_detections_grid.png", dpi=110)
    plt.close(fig)

    # V-A5b: zone confusion (true zone x per-zone value), all test observations and nominal only
    trues = ["DESK", "SHELF_SIDE", "AWAY"]
    cols_ = [(z, v) for z in zones for v in hd.VALUES]
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, (name, key) in zip(axs, (("all conditions", "ALL"), ("nominal only", "nominal"))):
        conf = tm["metrics"][key]["confusion"]
        M = np.array([[conf.get(f"{t}|{z}|{v}", 0) for (z, v) in cols_] for t in trues])
        ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUE), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > M.max() * 0.55 else INK)
        ax.set_xticks(range(len(cols_)), [f"{z}\n{v.replace('_', ' ')}" for z, v in cols_], fontsize=7)
        ax.set_yticks(range(3), [f"true {t}" for t in trues])
        ax.set_title(f"{name} (n = {tm['metrics'][key]['n_obs']} observations)", loc="left", color=INK)
    fig.suptitle("V-A5b  Per-zone output vs true resident zone (counts). AWAY is declared off-camera: it has no "
                 "zone volume, so it only appears as a row.", x=0.01, ha="left", color=INK, fontsize=10)
    fig.text(0.01, 0.01, SCOPE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out / "V-A5b_zone_confusion.png", dpi=120)
    plt.close(fig)

    # V-A5c: reliability (calibrated confidence vs empirical precision on test)
    rel = tm["reliability"]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--", label="perfect calibration")
    xs = [r["confidence"] for r in rel if r["empirical"]]
    ys = [r["empirical"][0] for r in rel if r["empirical"]]
    lo = [r["empirical"][0] - r["empirical"][1] for r in rel if r["empirical"]]
    hi = [r["empirical"][2] - r["empirical"][0] for r in rel if r["empirical"]]
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=8, color=BLUE[5], lw=2, capsize=3,
                label="test split (Wilson 95% CI)")
    for x, r in zip(xs, [r for r in rel if r["empirical"]]):
        ax.annotate(f"n={r['empirical'][4]}", (x, r["empirical"][0]), textcoords="offset points", xytext=(6, -10),
                    fontsize=7, color=INK2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("stated confidence (calibration-split precision, Laplace)")
    ax.set_ylabel("empirical precision on test")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(color="#e6e5e0", lw=0.6)
    ax.set_title("V-A5c  Confidence reliability of `detected`", loc="left", color=INK)
    fig.text(0.01, 0.005, "Scope: test seeds 210-219, all conditions; few distinct bins (bins fixed on calibration).",
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "V-A5c_confidence_reliability.png", dpi=130)
    plt.close(fig)

    # V-A5d: coverage per pose: zone sample points projected into each wrist view (absent frame + heavy occlusion)
    p = pj["params"]
    ex_abs = next(o for o in obs if o["cond"] == "absent")
    ex_occ = min((o for o in obs if o["cond"] == "occlusion"), key=lambda o: o["visible_fraction"] or 1)
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6))
    for r_, o in enumerate((ex_abs, ex_occ)):
        for c_, pose in enumerate(("S2-6", "S2-1")):
            ax = axs[r_, c_]
            vid = next(v for v in o["views"] if v.endswith(f"_{pose}_wrist"))
            z = np.load(a5 / "data" / rbv[vid]["file"])
            rgb, depth, K, T = z["rgb"], z["depth"].astype(np.float64), z["K"], z["T"]
            ax.imshow(rgb)
            for zn, zz in zones.items():
                S = hd.zone_samples(zz)
                ui, vi, d, ok = hd.project(S, K, T, rgb.shape[:2])
                vis = np.zeros(len(S), bool)
                vis[ok] = depth[vi[ok], ui[ok]] >= d[ok] - p["occl_margin_m"]
                occ = ok & ~vis
                ax.scatter(ui[vis], vi[vis], s=9, color=GOOD, edgecolors="white", linewidths=0.4,
                           label=f"{zn}: visible" if c_ == 0 and r_ == 0 else None)
                ax.scatter(ui[occ], vi[occ], s=9, color=CRITICAL, marker="x",
                           label=f"{zn}: occluded" if c_ == 0 and r_ == 0 else None)
                f = feats[vid][zn]
                if ok.any():
                    ax.text(np.median(ui[ok]), max(8, vi[ok].min() - 6),
                            f"{zn}: in-FOV {f['in_fov_frac']:.2f} · unoccluded {f['visible_frac']:.2f}",
                            fontsize=7, color=INK, ha="center", bbox={"fc": "white", "ec": "none", "alpha": 0.8})
            ax.set_xlim(0, rgb.shape[1])
            ax.set_ylim(rgb.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            tag = "proxy absent" if o is ex_abs else f"heavy occlusion (visible fraction {o['visible_fraction']})"
            ax.set_title(f"pose {pose} wrist — {tag}", loc="left", fontsize=8, color=INK)
    axs[0, 0].legend(fontsize=7, loc="lower left", frameon=True)
    fig.suptitle("V-A5d  Sensor-derived coverage: declared zone volumes projected into the robot views; a sample is "
                 "\noccluded when the measured depth is closer than the sample", x=0.01, ha="left", color=INK,
                 fontsize=10)
    fig.text(0.01, 0.005, SCOPE + " Points outside the image are out of FOV (not drawn).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out / "V-A5d_coverage_per_pose.png", dpi=110)
    plt.close(fig)

    # V-A5e: failure gallery by condition (all failures up to 16, else note none)
    fails = [(group(o), o) for o in obs if obs_outcome(o, zones) in ("FP", "FN")]
    k = min(16, len(fails))
    if k == 0:
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.axis("off")
        ax.text(0.01, 0.5, "V-A5e  No failures on the test split (see REPORT for what this does NOT show).",
                color=INK)
    else:
        cols = 4
        rws = int(np.ceil(k / cols))
        fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 2.9 * rws))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (g, o) in zip(np.ravel(axs), sorted(fails, key=lambda x: x[0])[:k]):
            ax.axis("on")
            panel(ax, a5, o, feats, rbv, zones, f"  [{g}]")
        fig.suptitle(f"V-A5e  Failure gallery by condition ({len(fails)} failed observations of {len(obs)}; first "
                     f"{k} by condition)", x=0.01, ha="left", color=INK, fontsize=10)
    fig.text(0.01, 0.003, SCOPE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out / "V-A5e_failure_gallery_by_condition.png", dpi=110)
    plt.close(fig)
    print(json.dumps({"figures": 5, "failures": len(fails), "groups": {g: len(v) for g, v in groups.items()}}))


if __name__ == "__main__":
    main()
