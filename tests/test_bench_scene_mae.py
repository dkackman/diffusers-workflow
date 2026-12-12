"""bench/scene_mae.py: the face-blanked scene MAE on synthetic frames."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import scene_mae  # noqa: E402


def test_segment_ends_of_a_six_segment_take():
    assert scene_mae.segment_ends(1042) == [191, 361, 531, 701, 871, 1041]
    assert scene_mae.segment_ends(702)[-1] == 701


def test_same_picture_is_zero_and_a_flat_shift_is_the_shift():
    still = np.full((768, 1344, 3), 100, np.uint8)
    assert scene_mae.scene_mae(still, still.copy()) == 0
    assert scene_mae.scene_mae(still, still + 30) == 30


def test_a_change_inside_the_face_box_is_blanked():
    still = np.full((768, 1344, 3), 100, np.uint8)
    frame = still.copy()
    frame[200:400, 500:800] = 255  # only the face moved
    box = (500.0, 200.0, 300.0, 200.0)
    assert scene_mae.scene_mae(still, frame, (box,)) == 0
    assert scene_mae.scene_mae(still, frame) > 0
    # a box from either picture blanks it; a missing face blanks nothing
    assert scene_mae.scene_mae(still, frame, (None, box)) == 0


def test_a_frame_of_another_size_compares_at_the_same_framing():
    still = np.zeros((768, 1344, 3), np.uint8)
    still[:, 672:] = 200
    frame = np.zeros((544, 960, 3), np.uint8)
    frame[:, 480:] = 200
    assert scene_mae.scene_mae(still, frame) < 1


def test_all_blanked_is_nan():
    still = np.zeros((36, 64, 3), np.uint8)
    assert math.isnan(scene_mae.scene_mae(still, still, ((0.0, 0.0, 64.0, 36.0),)))
