"""W09 E1 tests: the planner-belief builder perturbs exactly the intended field; delta = 0 is the default."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "w09"))
import e1_tolerance as E  # noqa: E402


@pytest.fixture(scope="module")
def env_obs():
    import kinder
    kinder.register_all_environments()
    env = kinder.make("kinder/KinematicShelf3D-o1-v0")
    obs, _ = env.reset(seed=0)
    yield env.observation_space, obs
    env.close()


def test_grid_sizes_and_names_roundtrip():
    assert len(E.GRIDS["A1"]) == 57 and len(E.GRIDS["A2"]) == 3 and len(E.GRIDS["E1b"]) == 19
    names = [E.cell_name(c) for g in E.GRIDS.values() for c in g]
    assert len(set(names)) == len(names)
    for g in E.GRIDS.values():
        for c in g:
            assert E.parse_cell(E.cell_name(c)) == {k: float(v) for k, v in c.items()}


def test_predicted_dz():
    assert E.predicted_dz_mm({}) == 0.0
    assert E.predicted_dz_mm({"s": 1}) == 2.0 and E.predicted_dz_mm({"h": 2}) == 5.0
    assert all(E.predicted_dz_mm(c) == 0.0 for c in E.GRIDS["A2"])
    assert E.predicted_dz_mm({"x": 10}) is None and E.predicted_dz_mm({"hy": 1}) is None
    assert E.predicted_dz_mm({"hx": 2}) == 2.0 and E.predicted_dz_mm({"z": -3, "hx": 3}) == 0.0


def test_control_is_identity(env_obs):
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    space, obs = env_obs
    plan_obs, config, diff = E.planner_belief({}, obs, space)
    assert config == Shelf3DEnvConfig() and np.array_equal(plan_obs, obs)
    assert diff == {"config": {}, "obs": {}}


@pytest.mark.parametrize("cell", [c for c in E.GRIDS["A1"] + E.GRIDS["E1b"] if len(c) == 1])
def test_single_factor_changes_one_field(env_obs, cell):
    space, obs = env_obs
    (p, mm), = cell.items()
    plan_obs, config, diff = E.planner_belief(cell, obs, space)
    if p in E.POSE_AXES:
        assert set(diff["config"]) == {"shelf_pose"}
        assert set(diff["obs"]) == {f"shelf.pose_{p}"}
        from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
        ax = E.POSE_AXES[p]
        assert config.shelf_pose.position[ax] == pytest.approx(Shelf3DEnvConfig().shelf_pose.position[ax] + mm / 1000)
        o0, o1 = diff["obs"][f"shelf.pose_{p}"]
        assert o1 - o0 == pytest.approx(mm / 1000, abs=1e-6)
    elif p in E.CUBE_AXES:
        from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
        ax = E.CUBE_AXES[p]
        assert set(diff["config"]) == {"block_half_extents"}
        assert set(diff["obs"]) == {f"cube0.half_extent_{'xyz'[ax]}"}
        assert config.block_half_extents[ax] == pytest.approx(Shelf3DEnvConfig().block_half_extents[ax] + mm / 1000)
        o0, o1 = diff["obs"][f"cube0.half_extent_{'xyz'[ax]}"]
        assert o0 == pytest.approx(Shelf3DEnvConfig().block_half_extents[ax], abs=1e-6)  # obs default == config default
        assert o1 - o0 == pytest.approx(mm / 1000, abs=1e-6)
    else:
        assert set(diff["config"]) == {E.CFG_FIELDS[p]} and diff["obs"] == {}
        assert np.array_equal(plan_obs, obs)


def test_compensating_pair_changes_two_fields(env_obs):
    space, obs = env_obs
    _, config, diff = E.planner_belief({"s": 5, "z": -10}, obs, space)
    assert set(diff["config"]) == {"shelf_spacing", "shelf_pose"} and set(diff["obs"]) == {"shelf.pose_z"}
    assert config.shelf_spacing == pytest.approx(0.259) and config.shelf_pose.position[2] == pytest.approx(0.01)
