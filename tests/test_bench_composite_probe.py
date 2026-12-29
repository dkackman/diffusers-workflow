"""The composite probe's matte arithmetic (#2248, #2259): no model, no ffmpeg."""

import importlib.util
import os

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "composite_probe", os.path.join(REPO_ROOT, "bench", "composite_probe.py")
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _square():
    alpha = np.zeros((40, 40), np.uint8)
    alpha[10:30, 10:30] = 255
    return alpha


def test_sure_regions_leave_the_margin_round_the_edge_out_of_both():
    background, actor = probe.sure_regions(_square(), 3)
    expected_actor = np.zeros((40, 40), bool)
    expected_actor[13:27, 13:27] = True
    near = np.zeros((40, 40), bool)
    near[7:33, 7:33] = True
    assert np.array_equal(actor, expected_actor)
    assert np.array_equal(background, ~near)


def test_refine_without_a_setting_is_the_raw_matte():
    alpha = _square()
    assert probe.refine(alpha) is alpha


def test_refine_shrinks_by_the_pixels_named_then_softens():
    alpha = _square()
    shrunk = probe.refine(alpha, shrink=2)
    expected = np.zeros((40, 40), np.uint8)
    expected[12:28, 12:28] = 255
    assert np.array_equal(shrunk, expected)

    soft = probe.refine(alpha, shrink=2, feather=1.0)
    assert 0 < soft[20, 12] < 255
    assert soft[20, 20] == 255
    assert soft[20, 2] == 0


def test_a_still_background_is_cropped_to_the_foreground_and_repeated(tmp_path):
    still = np.zeros((40, 100, 3), np.uint8)
    still[:, 30:70] = (0, 200, 0)
    path = tmp_path / "place.png"
    Image.fromarray(still).save(path)
    frames = probe.load_background("ffmpeg", path, 3, 40, 40)
    assert len(frames) == 3
    assert frames[0].shape == (40, 40, 3)
    assert tuple(frames[0][20, 20]) == (0, 200, 0)
