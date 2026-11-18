"""W09 P2c tests: perceived-scene geometry, association, filter, shelf model, no-oracle."""

import inspect
import math

import numpy as np
import pytest

from homeostasis.perception import scene as S

ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_", "gt.json", "oracle")


def test_scene_module_has_no_oracle_access():
    assert not [t for t in ORACLE_TOKENS if t in inspect.getsource(S)]


def test_backproject_matches_adapter_convention():
    from homeostasis.adapters.kinder_rgbd import backproject as ref
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 3.0, (36, 64)).astype(np.float32)
    K = np.array([[50.0, 0, 32], [0, 50.0, 18], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.2, 1.0]
    m = rng.random((36, 64)) > 0.5
    assert S.backproject(depth, K, T, m) == pytest.approx(ref(depth, K, T, m), abs=1e-9)


def test_head_noun():
    assert S.head_noun("red_book") == "book"
    assert S.head_noun("Wooden Shelf") == "shelf"
    assert S.head_noun("book2") == "book"


def test_min_area_rect_recovers_yaw_and_extents():
    rng = np.random.default_rng(1)
    for yaw in (0.0, 0.3, -1.2, 1.5):
        local = rng.uniform([-0.05, -0.025], [0.05, 0.025], (2000, 2))
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        xy = local @ R.T + [1.0, -0.5]
        c, th, ext = S.min_area_rect(xy)
        d = abs((th - yaw + math.pi / 2) % math.pi - math.pi / 2)
        assert d < math.radians(2) and c == pytest.approx([1.0, -0.5], abs=3e-3)
        assert ext == pytest.approx([0.05, 0.025], abs=3e-3)


def test_floor_fit_recovers_plane():
    rng = np.random.default_rng(2)
    floor = np.c_[rng.uniform(-2, 2, (20000, 2)), rng.normal(0, 0.0005, 20000)]
    clutter = rng.uniform([-1, -1, 0.05], [1, 1, 1], (3000, 3))
    n, d = S.fit_floor(np.r_[floor, clutter], S.SceneParams(ransac_iters=100))
    assert n[2] > 0.999 and abs(d) < 2e-3


def test_shelf_model_matches_pybullet_shelf_links():
    import pybullet as p
    from pybullet_helpers.utils import create_pybullet_shelf
    m = S.ShelfModel()
    cid = p.connect(p.DIRECT)
    try:
        sid, _ = create_pybullet_shelf((1, 1, 1, 1), m.width, m.depth, m.height, m.spacing, m.support_width,
                                       m.num_layers, cid)
        got = []
        for link in range(p.getNumJoints(sid, physicsClientId=cid)):
            pos = p.getLinkState(sid, link, physicsClientId=cid)[0]
            half = np.array(p.getCollisionShapeData(sid, link, physicsClientId=cid)[0][3]) / 2
            got.append((np.round(pos, 5), np.round(half, 5)))
    finally:
        p.disconnect(cid)
    want = [(np.round(c, 5), np.round(h, 5)) for _, c, h in m.boxes()]
    assert len(got) == len(want)
    for (gc, gh), (wc, wh) in zip(sorted(got, key=lambda x: tuple(x[0])), sorted(want, key=lambda x: tuple(x[0]))):
        assert gc == pytest.approx(wc, abs=1e-4) and gh == pytest.approx(wh, abs=1e-4)


def test_icp_recovers_shelf_pose_from_partial_points():
    m = S.ShelfModel()
    pts = m.surface_points(0.01)
    front = pts[pts[:, 1] <= -m.depth / 2 + 0.03]  # mostly front-facing, partial
    tops = pts[(np.abs(pts[:, 2] - np.round(pts[:, 2] / (m.spacing + m.height)) * (m.spacing + m.height) - m.height / 2) < 1e-6)]
    data_local = np.r_[front, tops[::3]]
    yaw, t = 0.35, np.array([2.0, 2.4, 0.02])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    out = S.fit_shelf(data_local @ R.T + t, m, S.SceneParams())
    assert np.linalg.norm(np.array(out["pose"]["position"]) - t) < 0.01
    d = abs((out["yaw"] - yaw + math.pi / 2) % math.pi - math.pi / 2)
    assert d < math.radians(1)


def _det_view(vid, mask, label, atoms):
    return {vid: {"bboxes": [{"box_2d": [0, 0, 1, 1], "label": label}], "atoms": atoms}}


def test_association_filter_and_goal_vote_synthetic():
    """Two views see a cube-like blob (kept); one view sees a lone 'book' elsewhere (rejected: 1 view)."""
    H, W = 40, 60
    K = np.array([[60.0, 0, 30], [0, 60.0, 20], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # −Z_cam → +y (forward), +Y_cam → +z (up)
    T[:3, 3] = [0, 0, 0.3]
    depth = np.full((H, W), 2.0, np.float32)
    rows = np.arange(H)[:, None]
    # floor: rays below the horizon hit z=0 -> depth = 0.3 / tan(angle); approximate with a ground ramp
    ang = (rows + 0.5 - 20) / 60.0
    depth[:] = np.where(ang > 0.01, 0.3 / np.maximum(ang, 1e-3), 5.5)
    blob = np.zeros((H, W), bool)
    blob[18:21, 28:33] = True
    depth[blob] = 1.0  # an object 1 m ahead, ~0.3 m high
    lone = np.zeros((H, W), bool)
    lone[18:21, 5:9] = True
    d2 = depth.copy()
    d2[lone] = 3.0
    views = [{"id": f"v{i}", "depth": d, "K": K, "T": T, "self_mask": np.zeros((H, W), bool)}
             for i, d in enumerate((depth, depth, d2))]
    atoms = [{"predicate": "on", "args": ["red_book", "shelf"]}]
    dets = {**_det_view("v0", blob, "red_book", atoms), **_det_view("v1", blob, "book", atoms),
            **_det_view("v2", lone, "book", [{"predicate": "holding", "args": ["book"]}])}
    masks = {"v0|0": blob, "v1|0": blob, "v2|0": lone}
    sc = S.estimate_scene(views, dets, masks, S.SceneParams(ransac_iters=50), S.ShelfModel())
    assert sc["goal"]["args"] == ["book", "shelf"]
    books = [h for h in sc["hypotheses"] if h["noun"] == "book"]
    assert len(books) == 2
    assert sorted(len(h["rejected"]) == 0 for h in books) == [False, True]
    kept = next(h for h in books if not h["rejected"])
    assert kept["n_views"] == 2 and sc["goal"]["bound"][0] == kept["id"]


def test_shelf_front_rule_faces_observer():
    """v1.1: among the two symmetric ICP solutions, the shelf-local -y (planner front) faces the observer."""
    m = S.ShelfModel()
    pts = m.surface_points(0.01)
    t = np.array([2.0, 2.4, 0.02])
    for true_yaw in (0.0, 0.4):
        R = np.array([[math.cos(true_yaw), -math.sin(true_yaw), 0], [math.sin(true_yaw), math.cos(true_yaw), 0], [0, 0, 1]])
        data = pts @ R.T + t
        for rule in (True, False):
            out = S.fit_shelf(data, m, S.SceneParams(shelf_front_rule=rule), observer=np.array([0.0, 0.0, 1.0]))
            front = np.array([math.sin(out["yaw"]), -math.cos(out["yaw"])])
            if rule:
                assert front @ (np.zeros(2) - np.array(out["pose"]["position"][:2])) > 0
                d = abs((out["yaw"] - true_yaw + math.pi) % (2 * math.pi) - math.pi)
                assert d < math.radians(1)
