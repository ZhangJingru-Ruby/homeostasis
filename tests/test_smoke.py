"""F3 source-path smoke test.

Checks that:
1. The homeostasis package imports from the installed editable source, not a
   stale site-packages copy.
2. Core types instantiate without error.
3. External pinned dependencies (bilevel_planning) import and report the
   expected version.

Run with:  pytest tests/test_smoke.py -v
"""
import importlib
import importlib.metadata
from pathlib import Path

import homeostasis
import homeostasis.core.types as types
import numpy as np


def test_homeostasis_source_path_is_editable():
    """Package must resolve to src/homeostasis, not a foreign site-packages."""
    pkg_file = Path(homeostasis.__file__).resolve()
    src_root = Path(__file__).resolve().parent.parent / "src" / "homeostasis"
    assert pkg_file.is_relative_to(src_root), (
        f"Wrong import source: {pkg_file}\n"
        f"Expected under: {src_root}\n"
        "Run: pip install -e . (from the repo root)"
    )


def test_observed_frame_instantiates():
    frame = types.ObservedFrame(
        image_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        depth=None,
        camera_id="base_camera",
        intrinsics=None,
        cam_to_world=None,
        cam_to_world_source="test",
        timestamp=0.0,
        frame_convention="OpenCV",
    )
    assert frame.camera_id == "base_camera"
    assert frame.depth is None


def test_scene_estimate_instantiates():
    obj = types.ObjectEstimate(
        object_id="cup0",
        position_m=np.array([0.1, 0.2, 0.05]),
        orientation_quat=None,
        confidence=0.9,
    )
    scene = types.SceneEstimate(
        objects=[obj],
        unobserved_object_ids=["book1"],
        source_frame_ids=["base_camera"],
        estimator_id="oracle_passthrough_v0",
    )
    assert len(scene.objects) == 1
    assert "book1" in scene.unobserved_object_ids


def test_bilevel_planning_version():
    version = importlib.metadata.version("bilevel_planning")
    assert version == "0.1.4", (
        f"bilevel_planning pinned to 0.1.4, found {version}; "
        "reinstall the locked dependency."
    )
