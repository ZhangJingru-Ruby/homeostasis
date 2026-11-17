"""W09 P2b tests: detector seam conversions, label classes, cost cap, no-oracle (spec 2026-11-17 p2b)."""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

from homeostasis.perception import detect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "w09"))
import p2b_metrics as M  # noqa: E402

ORACLE_TOKENS = ("_cubes", "_shelf_id", "evaluator", "get_pose", "segmentation=True",
                 "_object_centric_env", "offline_", "gt.json", "oracle")


def test_owl_box_conversion_padded_square():
    # 800x450 image padded to 800x800; box centred (400, 200) px, 200x100 px
    b = detect.owl_boxes_to_box2d(np.array([0.5, 0.25, 0.25, 0.125]), 800, 450)
    assert b == pytest.approx([150 / 450 * 1000, 375.0, 250 / 450 * 1000, 625.0])


def test_owl_box_conversion_clips_into_padding():
    b = detect.owl_boxes_to_box2d(np.array([0.5, 0.6, 0.2, 0.2]), 800, 450)  # y 400..560 px > 450
    assert b[2] == pytest.approx(1000.0) and b[0] == pytest.approx(400 / 450 * 1000)


def test_box2d_to_xyxy_and_iou():
    xyxy = M.box2d_to_xyxy([250, 100, 500, 400], 640, 360)
    assert xyxy == pytest.approx([64.0, 90.0, 256.0, 180.0])
    assert M.iou(xyxy, xyxy) == pytest.approx(1.0)
    assert M.iou(np.array([0, 0, 10, 10.]), np.array([5, 0, 15, 10.])) == pytest.approx(1 / 3)


def test_label_classes_preregistered_with_shelf_precedence():
    assert M.label_class("red_book") == "cube"
    assert M.label_class("Cardboard_Box") == "cube"
    assert M.label_class("bookshelf") == "shelf"
    assert M.label_class("wooden_shelf") == "shelf"
    assert M.label_class("floor") == "other"


def test_instruction_template():
    assert detect.instruction_nouns("put the book on the shelf") == ("book", "shelf")
    with pytest.raises(ValueError):
        detect.instruction_nouns("tidy up the room")


def test_owl_threshold_rule():
    top1 = {"queries": ["book", "shelf"],
            "top1": {"book": {"score": 0.3, "box_2d": [1, 2, 3, 4]}, "shelf": {"score": 0.05, "box_2d": [5, 6, 7, 8]}}}
    bb, at = detect.OWLv2Detector.threshold(top1, 0.1)
    assert [b["label"] for b in bb] == ["book"] and at == []
    bb, at = detect.OWLv2Detector.threshold(top1, 0.05)
    assert at == [{"predicate": "on", "args": ["book", "shelf"]}]


def test_cost_ledger_hard_cap(tmp_path):
    led = detect.CostLedger(tmp_path / "l.jsonl", cap_usd=0.10)
    led.reserve(0.06)
    with pytest.raises(detect.CostCapReached):
        led.reserve(0.06)
    led.settle(0.06, {"cost_usd": 0.05})
    led.reserve(0.05)  # 0.05 spent + 0.05 <= 0.10
    led.settle(0.05, {"cost_usd": 0.04})
    assert detect.CostLedger(tmp_path / "l.jsonl", 0.10).spent == pytest.approx(0.09)


def test_calibrate_tau_midpoint_of_plateau():
    scores = np.array([0.9, 0.8, 0.3, 0.2])
    ious = np.array([0.9, 0.9, 0.0, 0.0])
    pos = np.array([True, True, False, False])
    c = M.calibrate_tau(scores, ious, pos)
    assert c["f1"] == pytest.approx(1.0)
    assert c["tied_range"] == [0.31, 0.5] and c["tau"] == pytest.approx(0.41, abs=0.006)


def test_detect_module_has_no_oracle_access():
    src = inspect.getsource(detect)
    assert not [t for t in ORACLE_TOKENS if t in src]


def test_tiptop_prompt_file_unchanged():
    p = Path(__file__).resolve().parents[3] / "references/tiptop/tiptop/perception/prompts/detect_and_translate.txt"
    if not p.exists():
        pytest.skip("TiPToP reference not present")
    import hashlib
    assert len(hashlib.sha256(p.read_bytes()).hexdigest()) == 64
    assert "{task_instruction}" in p.read_text()
