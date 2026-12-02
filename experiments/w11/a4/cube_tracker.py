"""A4 minimal multi-view instance correspondence for small objects (robot-side; no simulator ids at inference).

Mechanism (one sentence): an object is a small cluster of 3D points standing in front of the known empty-room depth;
clusters seen from several views at the same 3D place are one instance; an instance keeps its identity by position only
while it is watched continuously, and after any unwatched interval it must be re-identified by appearance -- if several
lookalikes could match, the identity becomes an explicit ambiguity set instead of a guess.

Inputs per view: rgb, depth (m), K, cam_to_world T (FK), and the declared empty-scene depth for that fixed pose
(calibration, captured once with the objects removed; like A5's background image). Never: segmentation, body ids.
Unsupported: objects touching each other (one cluster), objects larger than `max_extent_m`, moving cameras without a
background for the pose, appearance changes under lighting beyond `app_tol`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a5"))
from human_detector import backproject, project  # noqa: E402  (tested camera convention, A5)

P = {"bg_delta_m": 0.01, "n_min_px": 40, "max_extent_m": 0.12, "min_extent_m": 0.02, "merge_m": 0.08,
     "gate_m": 0.10, "app_tol": 0.06, "occl_margin_m": 0.03, "max_range_m": 6.0}


def chroma(rgb_px: np.ndarray) -> np.ndarray:
    s = rgb_px.astype(float).sum(1, keepdims=True) + 1e-6
    return (rgb_px / s).mean(0)[:3]


def detect_view(v: dict, bg_depth: np.ndarray, p: dict = P) -> list[dict]:
    d = v["depth"]
    fg = ((d < bg_depth - p["bg_delta_m"]) & (d < p["max_range_m"])).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    X = backproject(d, v["K"], v["T"])
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < p["n_min_px"]:
            continue
        m = lab == i
        pts = X[m]
        ext = np.percentile(pts, 95, 0) - np.percentile(pts, 5, 0)
        if ext.max() > p["max_extent_m"] or ext.max() < p["min_extent_m"]:
            continue
        out.append({"view": v["view"], "xyz": np.median(pts, 0), "app": chroma(v["rgb"][m]), "n_px": int(m.sum()),
                    "_mask": m})
    return out


def fuse(dets: list[dict], p: dict = P) -> list[dict]:
    inst = []
    for dt in sorted(dets, key=lambda x: -x["n_px"]):
        for it in inst:
            if np.linalg.norm(it["xyz"] - dt["xyz"]) < p["merge_m"]:
                it["dets"].append(dt)
                w = np.array([x["n_px"] for x in it["dets"]], float)
                it["xyz"] = np.average([x["xyz"] for x in it["dets"]], 0, w)
                it["app"] = np.average([x["app"] for x in it["dets"]], 0, w)
                break
        else:
            inst.append({"xyz": dt["xyz"].copy(), "app": dt["app"].copy(), "dets": [dt]})
    return inst


def visible(X: np.ndarray, views: list[dict], p: dict = P) -> bool:
    for v in views:
        u, vv, d, ok = project(X[None], v["K"], v["T"], v["depth"].shape)
        if ok[0] and v["depth"][vv[0], u[0]] >= d[0] - p["occl_margin_m"]:
            return True
    return False


class Tracker:
    def __init__(self, p: dict = P) -> None:
        self.p, self.tracks, self.n, self.t = p, {}, 0, -1

    def step(self, views: list[dict], bgs: dict, gap: bool) -> list[dict]:
        """One observation tick over all views. `gap` = the robot did not watch since its previous tick."""
        self.t += 1
        dets = [d for v in views for d in detect_view(v, bgs[v["view"]], self.p)]
        inst = fuse(dets, self.p)
        free = set(self.tracks)
        assigned = {}
        # 1. continuous tracks: position association (only if watched last tick and no gap)
        cont = [k for k in free if self.tracks[k]["last_seen"] == self.t - 1 and not gap]
        pairs = sorted(((np.linalg.norm(inst[i]["xyz"] - self.tracks[k]["xyz"]), i, k) for i in range(len(inst))
                        for k in cont), key=lambda x: x[0])
        for dist, i, k in pairs:
            if dist < self.p["gate_m"] and i not in assigned and k in free:
                assigned[i] = ({k}, "position")
                free.discard(k)
        # 2. everything else: appearance re-identification among the remaining tracks
        rest = [i for i in range(len(inst)) if i not in assigned]
        cands = {i: {k for k in free if np.abs(inst[i]["app"] - self.tracks[k]["app"]).max() < self.p["app_tol"]}
                 for i in rest}
        for i in rest:
            c = cands[i]
            shared = [j for j in rest if j != i and cands[j] & c]
            if len(c) == 1 and not shared:
                assigned[i] = (c, "appearance")
            elif c:
                assigned[i] = (set(c) | set().union(*[cands[j] for j in shared]) if shared else set(c), "ambiguous")
        for i, (ks, how) in assigned.items():
            if how != "ambiguous":
                free.discard(next(iter(ks)))
        for i, (ks, how) in assigned.items():
            if how == "ambiguous":
                free -= ks
        out = []
        for i, it in enumerate(inst):
            if i in assigned:
                ks, how = assigned[i]
                if how == "ambiguous":
                    label = "|".join(sorted(ks))
                    for k in ks:
                        self.tracks[k].update(last_seen=self.t, status="ambiguous")
                else:
                    label = next(iter(ks))
                    self.tracks[label].update(xyz=it["xyz"], app=it["app"], last_seen=self.t, status="tracked")
            else:
                self.n += 1
                label, how = f"T{self.n}", "new"
                self.tracks[label] = {"xyz": it["xyz"], "app": it["app"], "last_seen": self.t, "status": "tracked"}
            out.append({"label": label, "how": how, "xyz": it["xyz"].round(3).tolist(), "views": [d["view"] for d in
                        it["dets"]], "_dets": it["dets"]})
        for k in free:
            if self.tracks[k]["last_seen"] != self.t:
                self.tracks[k]["status"] = "missing" if visible(self.tracks[k]["xyz"], views, self.p) else "unobserved"
        return out
