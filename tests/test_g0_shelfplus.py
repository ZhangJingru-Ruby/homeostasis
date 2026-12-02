"""W11 G0: multi-cube adapter schema, P1 layer-place patch, MC-v1-dest region classifier (privileged diagnostics)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
G0 = ROOT / "experiments" / "w11" / "g0"


def _env(n: int):
    import kinder
    kinder.register_all_environments()
    return kinder.make(f"kinder/KinematicShelf3D-o{n}-v0", render_mode="rgb_array")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_robot_indices_identical_across_cube_counts(n: int) -> None:
    """Robot fields precede all cubes, so the robot index tuple is the same for o1/o2/o3 (W09 o1 path unchanged)."""
    from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception, robot_field_indices
    env = _env(n)
    obs, _ = env.reset(seed=0)
    assert robot_field_indices(env.observation_space) == robot_field_indices(_env(1).observation_space)
    st = extract_simulated_proprioception(obs, env.observation_space)
    assert len(st.arm_joints_rad) == 7
    env.close()


def test_schema_rejects_wrong_ordering() -> None:
    from homeostasis.adapters.kinder_proprioception import robot_field_indices

    class Fake:
        def __init__(self, names):
            self.constant_objects = [type("O", (), {"name": n, "type": n})() for n in names]
    for names in (["robot", "shelf"], ["robot", "shelf", "cube1"], ["shelf", "robot", "cube0"],
                  ["robot", "shelf", "cube0", "cube2"]):
        with pytest.raises(ValueError):
            robot_field_indices(Fake(names))


def test_p1_patch_board2_is_numerically_upstream_plus_d1() -> None:
    """P1 source == W09 D1 source except the board factor; run in a fresh process (patch is process-global)."""
    code = (
        "import sys; sys.path[:0]=['src','experiments/w11/g0']\n"
        "import shelfplus as sp, inspect\n"
        "from homeostasis.planning import kinder_patch as kp\n"
        "from kinder_models.kinematic3d.shelf3d import parameterized_skills as m\n"
        "raw = inspect.getsource(m.GroundPlaceController.step)\n"
        "d1 = raw.replace(kp.ORIG, kp.NEW)\n"
        "info = sp.apply_layer_place_patch()\n"
        "assert m.GroundPlaceController._g0_place_board == 2\n"
        "p1 = raw.replace(sp._ORIG_D1, sp._NEW_D1).replace(sp._ORIG_BOARD, sp._NEW_BOARD)\n"
        "diff = [(a, b) for a, b in zip(d1.splitlines(), p1.splitlines()) if a != b]\n"
        "assert len(diff) == 1 and '* 2' in diff[0][0] and '_g0_place_board' in diff[0][1], diff\n"
        "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_region_classifier_on_reset_and_board_tops() -> None:
    sys.path.insert(0, str(G0))
    import shelfplus as sp
    env = sp.make_env(2)
    env.reset(seed=0)
    g = sp.Geometry(sp.inner_env(env))
    np.testing.assert_allclose(np.diff(g.board_top), 0.254 + 0.0127, atol=1e-6)  # board pitch = spacing + height
    assert {g.region(c)["region"] for c in ("cube0", "cube1")} == {"floor"}
    env.close()
