"""The #2186 start-image compression probe's measures, on synthetic clips whose
motion is known (bench/image_crf.py)."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import image_crf  # noqa: E402
from sbs_canvas import Box  # noqa: E402

FPS = 24
H, W = 128, 256
LEFT, RIGHT = Box(0, 0, 128, 128), Box(128, 0, 128, 128)


def texture(seed=0):
    import cv2

    noise = np.random.default_rng(seed).integers(0, 256, (H, W, 3), np.uint8)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    return cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX)


def clip(frames, step, held=0, box=LEFT):
    """A textured still whose `box` scrolls down `step` px a frame after `held`
    frame pairs in which nothing moves."""
    base = texture()
    rows, cols = box.slices()
    out = []
    for t in range(frames):
        frame = base.copy()
        frame[rows, cols] = np.roll(base[rows, cols], step * max(0, t - held), axis=0)
        out.append(frame)
    return np.stack(out)


def test_box_flow_is_read_where_the_motion_is():
    flows = image_crf.flow_series(clip(12, 2), {"subject": LEFT, "background": RIGHT})
    assert flows["subject"].mean() == pytest.approx(2, rel=0.25)
    assert flows["background"].mean() < 0.2
    assert flows["frame"].mean() == pytest.approx(
        (flows["subject"].mean() + flows["background"].mean()) / 2
    )
    assert len(flows["frame"]) == 11


def test_drift_shows_a_moving_camera():
    whole = Box(0, 0, W, H)
    camera = image_crf.flow_series(clip(8, 2, box=whole), {})
    assert camera["drift"].mean() == pytest.approx(2, rel=0.25)
    # the subject alone, on under half the frame, leaves the median still
    subject = image_crf.flow_series(clip(8, 2, box=Box(0, 0, 96, 128)), {})
    assert subject["drift"].mean() < 0.2


@pytest.mark.parametrize("held", [0, 12, 24])
def test_still_start_finds_the_held_opening(held):
    moving = image_crf.flow_series(clip(60, 2), {"subject": LEFT})["subject"]
    level = image_crf.reference_level(moving, FPS)
    series = image_crf.flow_series(clip(60, 2, held=held), {"subject": LEFT})
    seconds, reached = image_crf.still_start(series["subject"], level, FPS)
    assert reached
    # the 5-pair average sees the motion up to two pairs early
    assert held / FPS - 2 / FPS <= seconds <= held / FPS


def test_a_clip_that_never_moves_scores_its_whole_length():
    assert image_crf.still_start(np.zeros(120), 1.0, FPS) == (5.0, False)


def test_both_arms_are_held_to_the_baseline_level():
    boxes = {"subject": LEFT, "background": RIGHT}
    clips = {image_crf.BASELINE: clip(60, 4), image_crf.TESTED: clip(60, 0)}
    pair = image_crf.score_pair(clips, texture(), boxes, FPS)
    base, tested = (pair["arms"][str(arm)] for arm in image_crf.ARMS)
    assert base["still_start_s"] == 0.0
    assert not tested["still_start_reached"]
    assert base["frame0_psnr"] == float("inf")
    assert image_crf.ratio(pair, "motion") < 0.1


def pair_of(base, tested, still=0.0, faces=None):
    rows = {}
    for arm, motion in ((image_crf.BASELINE, base), (image_crf.TESTED, tested)):
        rows[str(arm)] = {"motion": motion, "still_start_s": still}
        if faces:
            median, low = faces[arm]
            rows[str(arm)]["face"] = {
                "similarity_median": median,
                "similarity_min": low,
            }
    return {"arms": rows}


def gate_of(ratios, **kwargs):
    return image_crf.gate(
        {f"x{i}": pair_of(1.0, r, **kwargs) for i, r in enumerate(ratios)}
    )


def test_gate_bars():
    assert gate_of([1.3] * 7 + [0.9])["pass"]
    assert not gate_of([1.3] * 6 + [0.9] * 2)["pass"]
    assert not gate_of([1.2] * 8)["pass"]
    assert gate_of([1.0] * 8, still=0.4)["still_start_tip"]
    assert not gate_of([1.0] * 8, still=0.39)["still_start_tip"]


@pytest.mark.parametrize(
    "tested, dropped",
    [
        ((0.79, 0.68), False),
        ((0.78, 0.70), True),
        ((0.80, 0.66), True),
        ((None, None), True),
    ],
)
def test_a_face_drop_counts_only_past_the_margin(tested, dropped):
    faces = {image_crf.BASELINE: (0.80, 0.70), image_crf.TESTED: tested}
    result = gate_of([1.5] * 8, faces=faces)
    assert bool(result["face_drops"]) is dropped
    assert result["pass"] is not dropped


def test_sides_are_both_arms_and_the_boxes_fit_the_still():
    sides = image_crf.draw_sides(image_crf.PAIRS, random.Random(0))
    assert len(sides) == 8
    assert all(sorted(arms) == sorted(image_crf.ARMS) for arms in sides.values())
    for boxes in image_crf.SHOTS.values():
        for box in boxes.values():
            assert box.x1 <= 960 and box.y1 <= 544


def test_sides_are_drawn_once(tmp_path):
    key = tmp_path / "key.json"
    assert image_crf.main(["sides", "--key", str(key)]) == 0
    drawn = key.read_text()
    assert set(json.loads(drawn)) == set(image_crf.PAIRS)
    with pytest.raises(SystemExit):
        image_crf.main(["sides", "--key", str(key)])
    assert key.read_text() == drawn
