"""W11 Phase III WP3: sensor-derived hh2 observation + reconstructed planning (Shelf3D+, simulator-backed; ~1 min).
Structural multi-object cases are set up by the experimenter (privileged scene writes, as the A4 suite); the observer
and planner never read them. Evaluator-only checks compare with simulator truth."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

P2 = Path(__file__).resolve().parents[1] / "experiments" / "w11" / "p2"
sys.path.insert(0, str(P2))

pytest.importorskip("pybullet")

from hh2.binding import SceneBinding  # noqa: E402
from hh2.history import PublicHistory  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402
from hh2.sensor import OFF_POSE, STATES, SensorObserver, ShelfSensorWorld, build_planning_obs  # noqa: E402

B = SceneBinding.load()
PROF = HouseholdProfile.from_config(load_households(), "H_AA")


@pytest.fixture(scope="module")
def ws():
    # ShelfWorld applies the G0 P1 runtime patch to the upstream place controller (process-wide); restore it at
    # teardown so later tests in the same process (W09 D1 patch idempotence) see the original method.
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    cls = m.GroundPlaceController
    saved = {k: cls.__dict__[k] for k in ("step", "_g0_patch", "_g0_place_board") if k in cls.__dict__}
    w = ShelfSensorWorld(B, PROF.objects, 100)
    s0 = {o: v for o, v in PROF.reset.items() if o in w.objects}
    w.setup(s0, t=0.0)
    w.set_resident_zone("AWAY", 0.0)
    s = SensorObserver(w, s0)
    w.sensor = s
    s.observe(0, w, "AWAY")
    yield w, s
    w.close()
    for k in ("step", "_g0_patch", "_g0_place_board"):
        if k in saved:
            setattr(cls, k, saved[k])
        elif k in cls.__dict__:
            delattr(cls, k)


def put(w, o, pl, slot):
    w.resident_put(o, pl, slot, 0.0)


def test_schema_and_states(ws):
    w, s = ws
    o = s.observe(60, w, "AWAY")
    assert set(o["object_state"].values()) <= set(STATES)
    for k, st in o["object_state"].items():
        assert (o["objects"][k] is not None) == (st == "detected")
    h = PublicHistory(B, "H_AA", 0)
    h.append_observation(o)
    assert not h.validate() and "object_state" in h.entries[-1]["obs"]


def test_single_moved_object_reidentified_by_elimination(ws):
    w, s = ws
    put(w, "spice", "WORKTOP", "prep")
    o = s.observe(120, w, "AWAY")
    assert o["objects"]["spice"] == "WORKTOP" and o["object_state"]["spice"] == "detected"
    assert o["objects"]["bowl"] == "L2"          # unmoved: position continuity


def test_two_lookalikes_moved_unwatched_become_ambiguous(ws):
    w, s = ws
    put(w, "spice", "L3", "c")
    put(w, "bowl", "L2", "a")
    s.observe(180, w, "AWAY")                     # back to S0-like layout, re-identified
    put(w, "spice", "WORKTOP", "park")
    put(w, "bowl", "WORKTOP", "prep")
    o = s.observe(240, w, "AWAY")
    assert o["object_state"]["spice"] == "ambiguous" and o["object_state"]["bowl"] == "ambiguous"
    assert o["objects"]["spice"] is None and o["objects"]["bowl"] is None   # never a guessed identity
    po, led = build_planning_obs(w, s, "spice")
    assert po is None and led["refusal"] == "target_ambiguous"


def test_occluded_object_is_unobserved_not_absent(ws):
    import pybullet as p
    w, s = ws
    put(w, "spice", "L3", "c")
    put(w, "bowl", "L2", "a")
    s.observe(300, w, "AWAY")
    s.observe(360, w, "AWAY")
    x, y, z = w.pose("spice")[:3]
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.25, 0.02, 0.25], rgbaColor=[0.4, 0.3, 0.2, 1],
                              physicsClientId=w.cid)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.25, 0.02, 0.25], physicsClientId=w.cid)
    occ = p.createMultiBody(0, -1, vis, [x, y - 0.35, z], physicsClientId=w.cid)
    try:
        o = s.observe(420, w, "AWAY")
        assert o["object_state"]["spice"] in ("unobserved", "detected")
        if o["object_state"]["spice"] != "detected":
            assert o["object_state"]["spice"] == "unobserved" and o["objects"]["spice"] is None
    finally:
        p.removeBody(occ, physicsClientId=w.cid)
        p.removeCollisionShape(col, physicsClientId=w.cid)


def test_planning_input_never_reads_truth_beyond_proprioception(ws):
    w, s = ws
    put(w, "spice", "WORKTOP", "prep")
    s.observe(480, w, "AWAY")
    s.observe(540, w, "AWAY")
    assert s.last["state"]["spice"] == "detected"
    po1, led = build_planning_obs(w, s, "spice")
    assert po1 is not None
    from homeostasis.perception.perceived_state import field_index
    idx = field_index(w.env.observation_space)
    true = np.asarray(w.obs).copy()
    pert = true.copy()
    for (o, f), i in idx.items():                 # perturb every non-robot field of the true vector
        if o != "robot":
            pert[i] += 0.37
    w.obs = pert
    try:
        po2, _ = build_planning_obs(w, s, "spice")
    finally:
        w.obs = true
    assert np.array_equal(po1, po2)
    for c in led["excluded"]:                    # excluded (unperceived) objects are parked, never truth
        assert np.allclose(po1[[idx[(c, k)] for k in ("pose_x", "pose_y", "pose_z")]], OFF_POSE[:3])
    # evaluator-only: the perceived target pose is close to truth (W09 fit_cube)
    c = w.cube_of["spice"]
    err = np.linalg.norm(po1[[idx[(c, k)] for k in ("pose_x", "pose_y")]] - true[[idx[(c, k)] for k in ("pose_x",
                                                                                                          "pose_y")]])
    assert err < 0.03


def test_adjacent_objects_are_not_misidentified(ws):
    w, s = ws
    put(w, "spice", "WORKTOP", "prep")
    s.observe(600, w, "AWAY")
    sx, sy = w.pose("spice")[:2]
    w._write("resident_executor", {"bowl": [sx + 0.101, sy, w.pose("spice")[2], 0, 0, 0, 1]}, 600)
    w.slot["bowl"] = ("WORKTOP", None)
    o = s.observe(660, w, "AWAY")
    # touching cubes form one cluster (A4 limitation, declared): neither may be reported with a wrong identity
    for k in ("spice", "bowl"):
        if o["object_state"][k] == "detected":
            assert o["objects"][k] == w.placement_of(k)


def test_glance_cancels_on_stale_belief(ws):
    w, s = ws
    put(w, "bowl", "L2", "a")
    put(w, "spice", "WORKTOP", "prep")
    s.observe(720, w, "AWAY")
    s.observe(780, w, "AWAY")
    assert s.last["state"]["spice"] == "detected"
    put(w, "spice", "L3", "c")                   # moved after the robot's observation (unwatched)
    w.glance = True
    try:
        rep = w.robot_move("spice", "L4", 780.0)
    finally:
        w.glance = False
    assert rep["outcome_class"] == "stale_belief_cancellation" and not rep["placed"]
