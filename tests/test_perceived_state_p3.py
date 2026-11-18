"""W09 P3 tests: the R2 obs builder copies only robot fields; cube/shelf come from the scene."""

import inspect

import numpy as np
import pytest

from homeostasis.perception import perceived_state as P

ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_", "gt.json", "oracle")
SCENE = {"goal": {"predicate": "on", "args": ["book", "shelf"]},
         "cube": {"pose": {"position": [0.3, -0.4, 0.026], "quat_xyzw": [0, 0, 0.01, 0.99995]},
                  "half_extents": [0.051, 0.026, 0.027]},
         "shelf": {"pose": {"position": [2.002, 2.4, 0.023], "quat_xyzw": [0, 0, -1.0, 0.0]}}}


@pytest.fixture(scope="module")
def env_obs():
    import kinder
    kinder.register_all_environments()
    env = kinder.make("kinder/KinematicShelf3D-o1-v0")
    obs, _ = env.reset(seed=0)
    yield env.observation_space, obs
    env.close()


def test_no_oracle_tokens():
    assert not [t for t in ORACLE_TOKENS if t in inspect.getsource(P)]


def test_only_cube_and_shelf_fields_differ(env_obs):
    space, obs = env_obs
    out = P.build_perceived_obs(obs, space, SCENE)
    idx = P.field_index(space)
    diff = {k for k, i in idx.items() if not np.isclose(out[i], obs[i])}
    assert diff and all(o in ("cube0", "shelf") for o, _ in diff)
    assert out[idx[("cube0", "pose_x")]] == pytest.approx(0.3)
    assert out[idx[("shelf", "pose_qz")]] == pytest.approx(-1.0)
    assert out[idx[("cube0", "object_type")]] == -1.0


def test_perturbing_true_object_fields_does_not_change_output(env_obs):
    space, obs = env_obs
    idx = P.field_index(space)
    pert = obs.copy()
    for (o, f), i in idx.items():
        if o != "robot":
            pert[i] += 0.37
    assert np.array_equal(P.build_perceived_obs(obs, space, SCENE), P.build_perceived_obs(pert, space, SCENE))


def test_robot_field_perturbation_does_propagate(env_obs):
    space, obs = env_obs
    idx = P.field_index(space)
    pert = obs.copy()
    pert[idx[("robot", "joint_1")]] += 0.1
    a, b = P.build_perceived_obs(obs, space, SCENE), P.build_perceived_obs(pert, space, SCENE)
    assert not np.array_equal(a, b)


def test_missing_scene_parts_raise(env_obs):
    space, obs = env_obs
    with pytest.raises(ValueError):
        P.build_perceived_obs(obs, space, dict(SCENE, cube=None))


def test_config_override():
    cfg = P.perceived_config(SCENE)
    assert tuple(cfg.shelf_pose.position) == pytest.approx((2.002, 2.4, 0.023))
    assert cfg.block_half_extents == pytest.approx((0.051, 0.026, 0.027))


def test_planner_patch_idempotent():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "w09"))
    import p3_planner_patch
    a = p3_planner_patch.apply()
    b = p3_planner_patch.apply()  # second call must not re-inspect the exec'd method
    assert a == b and a["original_sha256"] != a["patched_sha256"]
