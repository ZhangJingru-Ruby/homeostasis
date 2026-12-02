"""A5 Stage 3 static leakage tests for the sg_human observer (no simulator needed).
The human channel must be computed only from robot-side arrays (rgb, depth, K, T) + declared zones + frozen params.
"""

import ast
import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "w11" / "a5"))
sys.path.insert(0, str(REPO / "experiments" / "w11" / "g1"))

import sg_observer as so  # noqa: E402


def _method_src(name: str) -> str:
    return inspect.getsource(getattr(so.SGHumanObserver, name))


def test_human_channel_has_no_privileged_tokens():
    src = _method_src("observe")
    # the vf human value is read ONLY into the eval-only _diag field, never into entry["human"]
    tree = ast.parse(src.strip().replace("def observe", "def observe", 1))
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)]
    human_targets = [ast.unparse(n) for n in assigns if "human[z]" in ast.unparse(n.targets[0])]
    assert human_targets == ["human[z] = agg[z]['value'] if z in agg else 'unobserved'"], human_targets
    for tok in ("truth", "human_zone", "max_px", "pixels", "seg", "embodiment", "emb."):
        assert tok not in src.replace('"vf_human_for_eval_only": vf_human', ""), tok


def test_detector_inputs_are_robot_side_only():
    src = _method_src("_views")
    det_lines = [ln for ln in src.splitlines() if "_robot_views.append" in ln or '"rgb":' in ln or '"depth":' in ln]
    blob = "\n".join(det_lines)
    for tok in ("pixels", "seg", "truth", "bodies"):
        assert tok not in blob, tok
    assert "fk_cameras(self.obs, self.env.observation_space)" in src


def test_mode_label_names_both_tiers():
    assert so.SG_HUMAN == "human:sensor_grounded|objects:visibility_filtered"


def test_params_are_the_frozen_a5_v1_file():
    p, zones = so.load_params()
    assert so.PARAMS.name == "a5_v1_params.json"
    assert set(zones) == {"DESK", "SHELF_SIDE"} and p["tau"] == 0.15 and p["kappa"] == 0.3
