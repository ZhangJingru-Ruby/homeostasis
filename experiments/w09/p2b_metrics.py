"""W09 P2b evaluator-side helpers (pure numpy; importable from the venv and the pixi env).

Label classes are pre-registered in the spec (2026-11-17, commit ccb9bf2). Precedence
(fixed before any detector call, because "bookshelf" contains "book"): shelf words are
checked first.
"""

from __future__ import annotations

import math

import numpy as np

CUBE_SYN = ("book", "box", "block", "cube", "brick", "package", "carton")
SHELF_SYN = ("shelf", "shelves", "shelving", "bookcase", "bookshelf", "rack")
PX_POS, SHELF_POS = 200, 500
STRATA = ((200, 1500), (1500, 4000), (4000, 10**9))
IOU_T = 0.5
GATES = {"G1_recall": 0.80, "G2_episode_N": 1.0, "G2_episode_SE": 0.90, "G3_fp_rate": 0.05,
         "G5_fail_rate": 0.02}
LOCAL_PREF_MARGIN = 0.05


def label_class(label: str) -> str:
    s = label.lower()
    if any(w in s for w in SHELF_SYN):
        return "shelf"
    if any(w in s for w in CUBE_SYN):
        return "cube"
    return "other"


def box2d_to_xyxy(box_2d, w: int, h: int) -> np.ndarray:
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    return np.array([xmin / 1000 * w, ymin / 1000 * h, xmax / 1000 * w, ymax / 1000 * h])


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def best_class_iou(bboxes: list[dict], cls: str, gt: np.ndarray | None, w: int, h: int):
    """(best IoU among boxes of class cls, index of that box, any box of class cls?)."""
    idx = [i for i, b in enumerate(bboxes) if label_class(b.get("label", "")) == cls and len(b.get("box_2d", [])) == 4]
    if gt is None or not idx:
        return 0.0, None, bool(idx)
    ious = [iou(box2d_to_xyxy(bboxes[i]["box_2d"], w, h), gt) for i in idx]
    j = int(np.argmax(ious))
    return float(ious[j]), idx[j], True


def best_any_iou(bboxes: list[dict], gt: np.ndarray | None, w: int, h: int) -> float:
    if gt is None or not bboxes:
        return 0.0
    return max(iou(box2d_to_xyxy(b["box_2d"], w, h), gt) for b in bboxes if len(b.get("box_2d", [])) == 4)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - hw, c + hw)


def calibrate_tau(scores: np.ndarray, ious: np.ndarray, positive: np.ndarray,
                  grid=np.round(np.arange(0.01, 0.501, 0.01), 2)) -> dict:
    """Pre-declared: tau = argmax detection F1 on C; ties -> grid value nearest the
    midpoint of the tied range. TP: positive & score>=tau & IoU>=0.5; a detection
    at IoU<0.5 on a positive is FP+FN; a detection on a negative is FP."""
    f1s = []
    for t in grid:
        det = scores >= t
        tp = int((det & positive & (ious >= IOU_T)).sum())
        fn = int(positive.sum()) - tp
        fp = int((det & ~positive).sum() + (det & positive & (ious < IOU_T)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    f1s = np.array(f1s)
    tied = grid[np.isclose(f1s, f1s.max())]
    mid = (tied.min() + tied.max()) / 2
    tau = float(tied[np.argmin(np.abs(tied - mid))])
    return {"tau": tau, "f1": float(f1s.max()), "tied_range": [float(tied.min()), float(tied.max())],
            "curve": {f"{t:.2f}": float(f) for t, f in zip(grid, f1s)}}


def box_abs_sdf(points: np.ndarray, boxes) -> np.ndarray:
    best = np.full(len(points), np.inf)
    for center, rot, half in boxes:
        local = (points - np.asarray(center)) @ np.asarray(rot)
        q = np.abs(local) - np.asarray(half)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        best = np.minimum(best, np.abs(outside + inside))
    return best


def backproject(depth_m: np.ndarray, K: np.ndarray, T: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same convention as homeostasis.adapters.kinder_rgbd.backproject (-Z fwd, +Y up)."""
    v, u = np.nonzero(mask)
    d = depth_m[v, u].astype(np.float64)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = -(v + 0.5 - K[1, 2]) / K[1, 1] * d
    pts = np.stack([x, y, -d, np.ones_like(d)], axis=1)
    return (T @ pts.T).T[:, :3]
