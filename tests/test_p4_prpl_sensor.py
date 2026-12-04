"""W11 Phase IV WP2 (simulator-backed, KinDER PrplLab3D-o2): PRPL state encoding, robot-side camera FK, planning-state
truth perturbation, conservative unknown occupancy, local-look association."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in ("experiments/w11/p2", "experiments/w11/p3", "experiments/w11/g0", "experiments/w11/g1", "experiments/w11/p4",
          "src"):
    sys.path.insert(0, str(ROOT / p))

pytest.importorskip("kinder")


@pytest.fixture(scope="module")
def scene():
    from wp2_controls import make
    w, o = make({"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "a")})
    o.observe(0.0, w, "AWAY")
    yield w, o
    w.close()


def test_state_encoding_and_fk(scene):
    from homeostasis.adapters.kinder_rgbd import simulator_camera_specs
    from hh2.prpl_sensor import prpl_fk_cameras, prpl_robot_fields
    w, _ = scene
    import prpl_audit as pa
    idx = prpl_robot_fields(w.env.observation_space)
    assert len(idx) == 10 and idx == tuple(range(10))
    cams = prpl_fk_cameras(pa.obs_now(w.env), w.env.observation_space)
    spec = simulator_camera_specs(w.inner)
    for c in ("base", "wrist"):
        assert np.allclose(cams[c][1][:3, 3], spec[c]["position"], atol=1e-5)


def test_planning_vector_truth_perturbation(scene):
    import prpl_audit as pa
    from homeostasis.perception.perceived_state import field_index
    from hh2.prpl_sensor import build_prpl_planning_obs
    w, o = scene
    look = o.local_look("spice")
    assert look["found"]
    w.obs = pa.obs_now(w.env)
    p1, led = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look)
    assert p1 is not None and "LOCAL LOOK" in led["fields"]["cube0.pose"]
    idx = field_index(w.env.observation_space)
    pert = np.array(w.obs, dtype=np.float64)
    for (ob, f), i in idx.items():
        if ob != "robot":
            pert[i] += 0.37
    w.obs = pert.astype(w.env.observation_space.dtype)
    p2, _ = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look)
    assert np.array_equal(p1, p2)


def test_conservative_unknown_occupancy_refuses(scene):
    from hh2.prpl_sensor import build_prpl_planning_obs
    w, o = scene
    look = o.local_look("spice")
    saved = dict(o.last["state"])
    o.last["state"]["bowl"] = "unobserved"             # the robot no longer sees the bowl it last saw at the destination
    try:
        p, led = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look, occupancy="conservative", t=60.0)
        assert p is None and led["refusal"].startswith("unknown_occupancy_at_destination")
        p, led = build_prpl_planning_obs(w, o, "spice", "COUNTER_RIGHT", look, occupancy="exclude", t=60.0)
        assert p is not None and "cube1" in led["excluded"]
    finally:
        o.last["state"] = saved
