"""W09 P2c perceived scene: detections + SAM-2 masks + RGB-D + self-masks -> objects, goal.

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p2c-fusion.md
Estimator-side only. Inputs: per-view RGB-D frames (depth, K, T), robot self-masks
(rendered from whitelisted proprioception in P1), frozen-detector boxes/atoms, SAM-2
masks, and -- for the shelf (D3 option a, Ruby 2026-11-17) -- the KNOWN FURNITURE MODEL
(dimensions from Shelf3DEnvConfig). No object pose, segmentation or private state.

Pipeline: floor RANSAC -> lift each detection (minus self-mask, minus floor band,
largest connected component) -> head-noun labels -> cross-view association -> goal
vote -> 3D false-positive filter -> binding -> cube box fit / shelf model ICP.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

NEAR_M, MAX_RANGE_M = 0.01, 6.0


@dataclass(frozen=True)
class SceneParams:
    floor_band_m: float = 0.01
    voxel_m: float = 0.02
    assoc_dist_m: float = 0.15
    min_views: int = 2
    movable_max_extent_m: float = 0.30
    fixture_max_extent_m: float = 2.5
    max_self_frac: float = 0.20
    top_band_m: float = 0.01
    ransac_iters: int = 300
    ransac_thresh_m: float = 0.005
    ransac_sample: int = 200_000
    icp_iters: int = 60
    icp_voxel_m: float = 0.01
    seed: int = 0
    use_self_mask: bool = True   # ablation switch (post-hoc, dev only)
    use_floor_band: bool = True  # ablation switch (post-hoc, dev only)
    shelf_front_rule: bool = True  # v1.1 (Ruby D2 2026-11-17); False reproduces frozen v1.0


@dataclass(frozen=True)
class ShelfModel:
    """Known furniture model (geometry of pybullet_helpers.utils.create_pybullet_shelf)."""
    width: float = 0.60198
    depth: float = 0.254
    height: float = 0.0127
    spacing: float = 0.254
    support_width: float = 0.0127
    num_layers: int = 4

    def boxes(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """[(name, center, half_extents)] in the shelf base frame (axis-aligned)."""
        out = []
        for i in range(self.num_layers):
            out.append((f"layer{i}", np.array([0, 0, i * (self.spacing + self.height)]),
                        np.array([self.width / 2, self.depth / 2, self.height / 2])))
        sh = ((self.num_layers - 1) * self.spacing + self.num_layers * self.height) / 2
        for k, xo in enumerate((-self.width / 2 - self.support_width / 2, self.width / 2 + self.support_width / 2)):
            out.append((f"support{k}", np.array([xo, 0, sh - self.height / 2]),
                        np.array([self.support_width / 2, self.depth / 2, sh])))
        return out

    def surface_points(self, step: float = 0.01) -> np.ndarray:
        pts = []
        for _, c, h in self.boxes():
            for ax in range(3):
                for sgn in (-1, 1):
                    o = [a for a in range(3) if a != ax]
                    u = np.arange(-h[o[0]], h[o[0]] + 1e-9, step)
                    v = np.arange(-h[o[1]], h[o[1]] + 1e-9, step)
                    if len(u) < 2:
                        u = np.array([-h[o[0]], h[o[0]]])
                    if len(v) < 2:
                        v = np.array([-h[o[1]], h[o[1]]])
                    U, V = np.meshgrid(u, v, indexing="ij")
                    p = np.zeros((U.size, 3))
                    p[:, ax] = sgn * h[ax]
                    p[:, o[0]], p[:, o[1]] = U.ravel(), V.ravel()
                    pts.append(p + c)
        return np.concatenate(pts)


# ------------------------------------------------------------------ geometry helpers
def backproject(depth_m, K, T, mask) -> np.ndarray:
    """Pixels -> world (N, 3); same convention as adapters.kinder_rgbd.backproject."""
    v, u = np.nonzero(mask)
    d = depth_m[v, u].astype(np.float64)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = -(v + 0.5 - K[1, 2]) / K[1, 1] * d
    pts = np.stack([x, y, -d, np.ones_like(d)], axis=1)
    return (np.asarray(T) @ pts.T).T[:, :3]


def valid_depth(depth_m, self_mask) -> np.ndarray:
    return (depth_m > NEAR_M) & (depth_m < MAX_RANGE_M) & np.isfinite(depth_m) & ~self_mask


def fit_floor(points: np.ndarray, p: SceneParams) -> tuple[np.ndarray, float]:
    """RANSAC plane n.x + d = 0 with n_z > 0 (gravity-up assumption only for the sign)."""
    rng = np.random.default_rng(p.seed)
    pts = points[rng.choice(len(points), min(p.ransac_sample, len(points)), replace=False)]
    best, best_n = None, -1
    for _ in range(p.ransac_iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < 0.9:  # only near-horizontal planes are floor candidates
            continue
        d = -n @ a
        cnt = int((np.abs(pts @ n + d) < p.ransac_thresh_m).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    n, d = best
    inl = pts[np.abs(pts @ n + d) < p.ransac_thresh_m]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[-1] if vt[-1][2] > 0 else -vt[-1]
    return n, float(-n @ c)


def height_above(points, floor) -> np.ndarray:
    n, d = floor
    return points @ n + d


def largest_component(points: np.ndarray, voxel: float) -> np.ndarray:
    from scipy import ndimage
    if len(points) == 0:
        return points
    ijk = np.floor(points / voxel).astype(np.int64)
    lo = ijk.min(0)
    ijk -= lo
    shape = ijk.max(0) + 1
    if np.prod(shape) > 60_000_000:  # absurdly spread (e.g. whole-image mask): keep densest voxel's component later
        shape = np.minimum(shape, 2000)
        keep = (ijk < shape).all(1)
        points, ijk = points[keep], ijk[keep]
    grid = np.zeros(shape, bool)
    grid[tuple(ijk.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return points
    pl = lab[tuple(ijk.T)]
    best = np.bincount(pl)[1:].argmax() + 1
    return points[pl == best]


def head_noun(label: str) -> str:
    tok = label.strip().lower().replace(" ", "_").split("_")[-1]
    tok = re.sub(r"\d+$", "", tok)
    return tok or label.strip().lower()


def min_area_rect(xy: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """(center xy, yaw of the long side in [-pi/2, pi/2), half extents (long, short))."""
    from scipy.spatial import ConvexHull, QhullError
    try:
        hull = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        try:  # degenerate (e.g. collinear points from a single face): joggle
            hull = xy[ConvexHull(xy, qhull_options="QJ").vertices]
        except (QhullError, ValueError):  # < 3 points: PCA box
            c = xy.mean(0)
            if len(xy) < 2:
                return c, 0.0, np.zeros(2)
            _, vec = np.linalg.eigh(np.cov((xy - c).T))
            th = math.atan2(vec[1, -1], vec[0, -1])
            R = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
            q = (xy - c) @ R.T
            ext = (q.max(0) - q.min(0)) / 2
            return c + R.T @ ((q.max(0) + q.min(0)) / 2), (th + math.pi / 2) % math.pi - math.pi / 2, ext
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        th = math.atan2(e[1], e[0])
        R = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
        q = hull @ R.T
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, th, lo, hi, R)
    _, th, lo, hi, R = best
    c = R.T @ ((lo + hi) / 2)
    ext = (hi - lo) / 2
    if ext[1] > ext[0]:
        th += math.pi / 2
        ext = ext[::-1]
    th = (th + math.pi / 2) % math.pi - math.pi / 2
    return c, th, ext


def yaw_quat(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def voxel_down(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0:
        return points
    k = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return points[np.sort(idx)]


def icp_yaw(data: np.ndarray, model: np.ndarray, x0: np.ndarray, yaw0: float, iters: int):
    """4-DOF (x, y, z, yaw) point-to-point ICP, data -> model(T). Returns (t, yaw, mean_res, inlier_frac)."""
    from scipy.spatial import cKDTree
    t, yaw = x0.astype(float).copy(), float(yaw0)
    # Transform data into the model frame instead (tree built once on the model).
    tree = cKDTree(model)
    for _ in range(iters):
        c, s = math.cos(yaw), math.sin(yaw)
        Rinv = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        local = (data - t) @ Rinv.T
        dist, j = tree.query(local)
        m = model[j]
        # best 4-DOF alignment of local -> m : world = R(yaw) m + t
        A = m - m.mean(0)
        B = data - data.mean(0)
        H = A[:, :2].T @ B[:, :2]
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        t = data.mean(0) - m.mean(0) @ R.T
    c, s = math.cos(yaw), math.sin(yaw)
    local = (data - t) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]).T
    dist, _ = tree.query(local)
    return t, (yaw + math.pi) % (2 * math.pi) - math.pi, float(dist.mean()), float((dist < 0.01).mean())


# ------------------------------------------------------------------ pipeline
@dataclass
class Hypothesis:
    noun: str
    labels: Counter = field(default_factory=Counter)
    views: set = field(default_factory=set)
    points: list = field(default_factory=list)
    voxels: set = field(default_factory=set)
    mask_px: int = 0
    self_px: int = 0

    def pts(self) -> np.ndarray:
        return np.concatenate(self.points) if self.points else np.zeros((0, 3))

    def centroid(self) -> np.ndarray:
        return self.pts().mean(0)

    def extent(self) -> float:
        p = self.pts()
        if len(p) < 5:
            return 0.0
        lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
        return float((hi - lo).max())


def estimate_scene(views: list[dict], detections: dict, masks: dict, p: SceneParams = SceneParams(),
                   shelf_model: ShelfModel = ShelfModel(), use_filter: bool = True) -> dict:
    """views: [{"id", "depth", "K", "T", "self_mask"}]; detections: id -> {"bboxes", "atoms", ...};
    masks: "id|i" -> bool (H, W). Returns a PerceivedScene dict."""
    allpts = np.concatenate([backproject(v["depth"], v["K"], v["T"], valid_depth(v["depth"], v["self_mask"]))
                             for v in views])
    floor = fit_floor(allpts, p)

    # 1) lift every detection
    dets = []
    for v in views:
        d = detections.get(v["id"])
        if not d:
            continue
        for i, b in enumerate(d["bboxes"]):
            m = masks.get(f"{v['id']}|{i}")
            if m is None or not m.any():
                continue
            self_px = int((m & v["self_mask"]).sum())
            sm = v["self_mask"] if p.use_self_mask else np.zeros_like(v["self_mask"])
            keep = m & valid_depth(v["depth"], sm)
            pts = backproject(v["depth"], v["K"], v["T"], keep)
            if p.use_floor_band:
                pts = pts[height_above(pts, floor) >= p.floor_band_m]
            pts = largest_component(pts, p.voxel_m)
            if len(pts) == 0:
                continue
            dets.append({"view": v["id"], "label": b.get("label", ""), "noun": head_noun(b.get("label", "")),
                         "points": pts, "mask_px": int(m.sum()), "self_px": self_px})

    # 2) association (greedy, view order)
    hyps: list[Hypothesis] = []
    for det in dets:
        c = det["points"].mean(0)
        vox = set(map(tuple, np.floor(det["points"] / p.voxel_m).astype(int)))
        best, bd = None, None
        for h in hyps:
            if h.noun != det["noun"]:
                continue
            dist = float(np.linalg.norm(h.centroid() - c))
            if dist < p.assoc_dist_m or (h.voxels & vox):
                if bd is None or dist < bd:
                    best, bd = h, dist
        if best is None:
            best = Hypothesis(det["noun"])
            hyps.append(best)
        best.labels[det["label"]] += 1
        best.views.add(det["view"])
        best.points.append(det["points"])
        best.voxels |= vox
        best.mask_px += det["mask_px"]
        best.self_px += det["self_px"]

    # 3) goal vote over per-view atoms (head nouns)
    votes = Counter()
    for d in detections.values():
        for a in d.get("atoms", []):
            votes[(a.get("predicate"), tuple(head_noun(x) for x in a.get("args", [])))] += 1
    goal = votes.most_common(1)[0][0] if votes else None
    role = {}
    if goal and goal[0] == "on" and len(goal[1]) == 2:
        role = {goal[1][0]: "movable", goal[1][1]: "fixture"}

    # 4) 3D false-positive filter
    def reasons(h: Hypothesis) -> list[str]:
        r = []
        if len(h.views) < p.min_views:
            r.append("views<min")
        lim = p.movable_max_extent_m if role.get(h.noun) == "movable" else p.fixture_max_extent_m
        if h.extent() > lim:
            r.append("extent>max")
        if h.mask_px and h.self_px / h.mask_px > p.max_self_frac:
            r.append("self_frac")
        return r

    summary = []
    for k, h in enumerate(hyps):
        rs = reasons(h)
        summary.append({"id": k, "noun": h.noun, "role": role.get(h.noun, "other"), "labels": dict(h.labels),
                        "n_views": len(h.views), "n_points": int(sum(len(x) for x in h.points)),
                        "centroid": h.centroid().tolist(), "extent_m": h.extent(),
                        "self_frac": h.self_px / max(h.mask_px, 1), "rejected": rs if use_filter else [],
                        "would_reject": rs})
    alive = [s for s in summary if not s["rejected"]]

    # 5) binding: noun -> most-supported surviving hypothesis
    def bind(noun):
        c = [s for s in alive if s["noun"] == noun]
        return max(c, key=lambda s: (s["n_views"], s["n_points"])) if c else None

    scene = {"floor": {"normal": floor[0].tolist(), "d": floor[1]}, "goal_vote": {f"{k[0]}{list(k[1])}": n for k, n in votes.most_common(6)},
             "goal": None, "cube": None, "shelf": None, "hypotheses": summary,
             "params": asdict(p), "shelf_model": asdict(shelf_model), "filter_enabled": use_filter}
    if not role:
        return scene
    mv, fx = bind(goal[1][0]), bind(goal[1][1])
    scene["goal"] = {"predicate": "on", "args": [goal[1][0], goal[1][1]],
                     "bound": [mv["id"] if mv else None, fx["id"] if fx else None]}
    if mv:
        scene["cube"] = fit_cube(hyps[mv["id"]].pts(), floor, p) | {"hypothesis": mv["id"]}
    if fx:
        observer = np.mean([np.asarray(v["T"])[:3, 3] for v in views], axis=0)
        scene["shelf"] = fit_shelf(hyps[fx["id"]].pts(), shelf_model, p, observer) | {"hypothesis": fx["id"]}
    return scene


def fit_cube(pts: np.ndarray, floor, p: SceneParams) -> dict:
    h = height_above(pts, floor)
    top_h = float(np.percentile(h, 99))
    top = pts[h >= top_h - p.top_band_m]
    c_xy, yaw, ext = min_area_rect(top[:, :2])
    height = float(np.median(height_above(top, floor)))
    n, d = floor
    z_floor = float(-(d + n[0] * c_xy[0] + n[1] * c_xy[1]) / n[2])
    return {"pose": {"position": [float(c_xy[0]), float(c_xy[1]), z_floor + height / 2], "quat_xyzw": yaw_quat(yaw)},
            "yaw": yaw, "half_extents": [float(ext[0]), float(ext[1]), height / 2], "n_points": int(len(pts)),
            "n_top_points": int(len(top)), "method": "top-face min-area rect + floor-relative height"}


def fit_shelf(pts: np.ndarray, model: ShelfModel, p: SceneParams, observer=None) -> dict:
    data = voxel_down(pts, p.icp_voxel_m)
    mpts = model.surface_points(p.icp_voxel_m)
    c = data.mean(0)
    xy = data[:, :2] - c[:2]
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    pca = math.atan2(evec[1, -1], evec[0, -1])  # dominant horizontal direction ~ shelf width axis
    best = None
    for k in range(4):
        yaw0 = pca + k * math.pi / 2
        for off in (-0.15, 0.0, 0.15):  # slide along the depth axis: data is front-biased
            dirn = np.array([-math.sin(yaw0), math.cos(yaw0), 0.0])
            t0 = np.array([c[0], c[1], data[:, 2].min() + model.height / 2]) + off * dirn
            t, yaw, res, inl = icp_yaw(data, mpts, t0, yaw0, p.icp_iters)
            if best is None or res < best[2]:
                best = (t, yaw, res, inl, k, off)
    t, yaw, res, inl, k, off = best
    flipped = False
    if p.shelf_front_rule and observer is not None:
        # v1.1: the model is symmetric under yaw + pi, but the planner's skills treat the
        # shelf-local -y side as the front. Choose the solution whose front faces the
        # (mean) camera position of the scan -- the robot's own viewpoint, no privilege.
        front = np.array([math.sin(yaw), -math.cos(yaw)])
        if front @ (np.asarray(observer)[:2] - t[:2]) < 0:
            yaw = (yaw + 2 * math.pi) % (2 * math.pi) - math.pi  # = yaw + pi (mod 2pi), wrapped to [-pi, pi)
            flipped = True
    layers = [{"name": n, "center_z": float(t[2] + cc[2]), "top_z": float(t[2] + cc[2] + hh[2])}
              for n, cc, hh in model.boxes() if n.startswith("layer")]
    return {"pose": {"position": t.tolist(), "quat_xyzw": yaw_quat(yaw)}, "yaw": yaw, "icp_mean_residual_m": res,
            "icp_inlier_frac_1cm": inl, "layers": layers, "geometry_source": "a: known furniture model (config dims)",
            "front_rule": bool(p.shelf_front_rule), "front_flipped": flipped,
            "n_points": int(len(pts)), "n_icp_points": int(len(data))}
