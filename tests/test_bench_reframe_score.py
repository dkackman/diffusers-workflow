"""bench/reframe_score.py on synthetic arrays (#2097)."""

import numpy as np
import pytest

from bench import reframe_score as rs

BOX = (0, 40, 64, 88)
FEATHER = 4


def _plate(frames=4):
    plate = np.full((frames, 128, 64, 3), 128, np.uint8)
    rng = np.random.default_rng(0)
    plate[:, 40:88] = rng.integers(0, 200, (48, 64, 3), dtype=np.uint8)
    return plate


def _score(raw, plate, **kw):
    return rs.score(raw, plate, BOX, feather=FEATHER, **kw)


def test_box_edges_reads_the_fit_record():
    assert rs.box_edges({"x": 0, "y": 320, "w": 544, "h": 320}) == (
        0,
        320,
        544,
        640,
    )


def test_the_untouched_plate_has_no_drift_and_all_its_grey():
    plate = _plate()
    row = _score(plate, plate)
    assert row["drift"] == row["drift_max"] == 0
    assert row["grey_left"] == row["grey_left_max"] == 1
    assert row["flicker_ratio"] == 0


def test_drift_counts_the_kept_region_only():
    plate = _plate()
    raw = plate.copy()
    raw[:, :40] = 10  # bars
    raw[:, 40:44] = 255  # the feather band
    assert _score(raw, plate)["drift"] == 0
    raw[2, 44:84] = plate[2, 44:84] + 8
    row = _score(raw, plate)
    assert row["drift_max"] == 8
    assert row["drift"] == 2


def test_flicker_separates_bars_from_the_kept_region():
    plate = _plate()
    raw = plate.copy()
    raw[1::2, 40:88] += 2
    raw[1::2, 88:] += 12  # the lower bar only
    row = _score(raw, plate)
    assert row["flicker_kept"] == 2
    assert row["flicker_fill"] == pytest.approx(12 * 40 / 80)
    assert row["flicker_ratio"] == pytest.approx(3)


def test_grey_left_needs_all_three_channels_within_tolerance():
    plate = _plate()
    raw = plate.copy()
    raw[:, :40] = (128, 128, 135)  # one channel out by 7
    raw[:, 88:] = (122, 134, 128)  # all within 6
    assert _score(raw, plate)["grey_left"] == pytest.approx(0.5)


def test_grey_left_max_is_the_worst_frame():
    plate = _plate()
    raw = plate.copy()
    raw[1:, :40] = 30
    raw[1:, 88:] = 30
    row = _score(raw, plate)
    assert row["grey_left"] == 0.25
    assert row["grey_left_max"] == 1


def test_seam_reads_a_hard_line_above_a_smooth_join():
    ramp = np.repeat(np.linspace(0, 200, 640).astype(np.uint8)[:, None], 64, axis=1)
    smooth = np.repeat(ramp[None, :, :, None], 3, axis=0).repeat(3, axis=3)
    cut = smooth.copy()
    cut[:, 240:400] = 255
    box = (0, 240, 64, 400)
    assert (
        rs.score(cut, cut, box, cut)["seam"]
        > 3 * rs.score(smooth, smooth, box, smooth)["seam"]
    )


def test_a_size_mismatch_and_a_barless_box_are_refused():
    plate = _plate()
    with pytest.raises(ValueError, match="differ"):
        _score(plate[:3], plate)
    with pytest.raises(ValueError, match="no bars"):
        rs.score(plate, plate, (0, 0, 64, 128), feather=FEATHER)
