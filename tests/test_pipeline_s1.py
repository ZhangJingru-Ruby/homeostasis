"""W09 S1 tests: EpisodeConfig, privilege boundary of the estimator stages, hooks (E1/E2/E3), D1 move, live-detect guard."""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

from homeostasis.pipeline import episode as EP
from homeostasis.pipeline.config import ARMS, DepthNoise, EpisodeConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "w09"))
P3_DEV = ROOT.parents[1] / "weeks" / "W09_2026-11-23_perception-integration" / "experiments" / "P3" / "dev"
ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_", "gt.json", "oracle", "Oracle")


@pytest.fixture(scope="module")
def env_obs():
    import kinder
    kinder.register_all_environments()
    env = kinder.make("kinder/KinematicShelf3D-o1-v0")
    obs, _ = env.reset(seed=0)
    yield env.observation_space, obs
    env.close()


def test_config_roundtrip_and_defaults():
    for arm in ARMS:
        c = EpisodeConfig(seed=3, arm=arm, cache_root="/x", depth_noise=DepthNoise("z2", k_mm_per_m2=1.5, seed=7))
        assert EpisodeConfig.from_dict(c.to_dict()) == c
        r = c.resolved()
        assert r.scan == ("none" if arm == "R0" else "replay_cached")
        assert r.planner_patch == (arm in ("R0", "R1", "R2"))
        assert r.scene_params == {"R2": "v1.1", "R2f": "v1.0"}.get(arm)
        assert r.planner_dims == ("default" if arm in ("R2", "R2f") else "true")
    a = EpisodeConfig(seed=0, arm="R1", cache_root="/a", video=True)
    assert a.config_hash() == EpisodeConfig(seed=0, arm="R1", cache_root="/b").config_hash()
    assert a.config_hash() != EpisodeConfig(seed=0, arm="R1", planner_belief_delta_mm={"z": 1.0}).config_hash()


@pytest.mark.parametrize("bad", [dict(arm="R9"), dict(scan="x"), dict(detection="x"), dict(scene_params="v2"),
                                 dict(planner_dims="x"), dict(env_overrides={"block_half_extents": 1})])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        EpisodeConfig(**{"seed": 0, "arm": "R1", **bad})


@pytest.mark.parametrize("fn", [EP.scene_stage, EP.load_inputs, EP.add_depth_noise, EP.detect_stage, EP.shelf_prior,
                                EP.planner_belief])
def test_estimator_stages_have_no_oracle_tokens(fn):
    src = inspect.getsource(fn)
    assert not [t for t in ORACLE_TOKENS if t in src]


def _views(n=3):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        d = rng.uniform(0.5, 4.0, (12, 16)).astype(np.float32)
        d[0, :3] = 0.0
        d[1, 0] = np.inf
        out.append({"id": f"{i:02d}", "depth": d, "K": np.eye(3), "T": np.eye(4), "self_mask": np.zeros((12, 16), bool)})
    return out


def test_depth_noise_none_equals_sigma0_and_is_deterministic():
    v = _views()
    a = EP.add_depth_noise(v, None)
    b = EP.add_depth_noise(v, DepthNoise("iid", sigma_mm=0.0, seed=1))
    assert all(np.array_equal(x["depth"], y["depth"]) and x["depth"].dtype == y["depth"].dtype for x, y in zip(a, b))
    c1 = EP.add_depth_noise(v, DepthNoise("iid", sigma_mm=2.0, seed=1))
    c2 = EP.add_depth_noise(v, DepthNoise("iid", sigma_mm=2.0, seed=1))
    assert all(np.array_equal(x["depth"], y["depth"]) for x, y in zip(c1, c2))
    for x, y in zip(v, c1):
        ok = np.isfinite(x["depth"]) & (x["depth"] > 0)
        assert np.array_equal(x["depth"][~ok], y["depth"][~ok]) and not np.array_equal(x["depth"][ok], y["depth"][ok])
    z = EP.add_depth_noise(v, DepthNoise("z2", k_mm_per_m2=0.0))
    assert all(np.array_equal(x["depth"], y["depth"]) for x, y in zip(v, z))


def test_env_overrides():
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    assert EP.real_env_config(EpisodeConfig(seed=0, arm="R1")) == Shelf3DEnvConfig()
    c = EP.real_env_config(EpisodeConfig(seed=0, arm="R1", env_overrides={
        "shelf_spacing": 0.29, "shelf_pose": {"position": [2.3, 2.4, 0.05]}}))
    assert c.shelf_spacing == 0.29 and tuple(c.shelf_pose.position) == (2.3, 2.4, 0.05)


def test_live_detection_is_refused_and_command_is_well_formed(tmp_path):
    cmd = EP.live_detection_command(tmp_path, 2.0)
    assert cmd[1].endswith("p2c_detect.py") and "--no-cache" in cmd and cmd[cmd.index("--cap") + 1] == "2.00"
    with pytest.raises(PermissionError):
        EP.detect_stage(EpisodeConfig(seed=0, arm="R2", detection="live"), tmp_path, tmp_path)


def test_d1_moved_not_changed():
    import p3_planner_patch
    from homeostasis.planning import kinder_patch
    assert p3_planner_patch.apply is kinder_patch.apply and p3_planner_patch.ORIG == kinder_patch.ORIG


def test_shelf_prior_equals_p2c():
    from p2c_run import shelf_model_from_config
    assert EP.shelf_prior() == shelf_model_from_config()


@pytest.mark.skipif(not (P3_DEV / "data" / "seed0" / "detections.json").exists(), reason="P3 cache not present")
def test_load_inputs_equals_p2c_load_unit():
    from p2c_run import load_unit
    v1, d1, m1 = load_unit(P3_DEV / "data" / "seed0")
    v2, d2, m2 = EP.load_inputs(P3_DEV / "data" / "seed0" / "views", P3_DEV / "data" / "seed0")
    assert d1 == d2 and m1.keys() == m2.keys() and all(np.array_equal(m1[k], m2[k]) for k in m1)
    assert [v["id"] for v in v1] == [v["id"] for v in v2]
    assert all(np.array_equal(a[k], b[k]) for a, b in zip(v1, v2) for k in ("depth", "K", "T", "self_mask"))


def test_planner_belief_matches_e1(env_obs):
    import e1_tolerance as E
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    space, obs = env_obs
    for cell in E.GRIDS["A1"] + E.GRIDS["A2"] + E.GRIDS["E1b"]:
        o1, c1, _ = E.planner_belief(cell, obs, space)
        cfg = EpisodeConfig(seed=0, arm="R1", planner_belief_delta_mm={k: float(v) for k, v in cell.items()}).resolved()
        o2, c2, _ = EP.planner_belief(cfg, obs, space, Shelf3DEnvConfig(), None)
        assert np.array_equal(o1, o2) and c1 == c2, cell


@pytest.mark.parametrize("prm,field", [("cx", "pose_x"), ("cy", "pose_y"), ("cz", "pose_z")])
def test_cube_center_belief_changes_only_that_obs_field(env_obs, prm, field):
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from homeostasis.perception.perceived_state import field_index
    space, obs = env_obs
    cfg = EpisodeConfig(seed=0, arm="R1", planner_belief_delta_mm={prm: 2.0}).resolved()
    o, c, _ = EP.planner_belief(cfg, obs, space, Shelf3DEnvConfig(), None)
    idx = field_index(space)
    changed = [k for k, i in idx.items() if o[i] != obs[i]]
    assert changed == [("cube0", field)] and o[idx[("cube0", field)]] - obs[idx[("cube0", field)]] == pytest.approx(0.002, abs=1e-6)
    assert c == Shelf3DEnvConfig()
