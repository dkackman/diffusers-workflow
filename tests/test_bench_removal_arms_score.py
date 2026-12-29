"""The removal arms' scorer (#2284) on made-up frames: no model. The last test runs
the command itself, so it needs ffmpeg."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import removal_arms_score as score  # noqa: E402
import temporal_flicker as tf  # noqa: E402

COUNT, HEIGHT, WIDTH = 5, 64, 96


def _source():
    """A still textured scene, with a white block as the target."""
    rng = np.random.default_rng(0)
    coarse = rng.integers(60, 180, (8, 12, 3), np.uint8)
    scene = np.kron(coarse, np.ones((8, 8, 1), np.uint8))
    frames = np.stack([scene] * COUNT)
    frames[:, 24:40, 40:56] = 255
    return frames


def _target():
    target = np.zeros((COUNT, HEIGHT, WIDTH), bool)
    target[:, 24:40, 40:56] = True
    return target


def test_a_change_inside_the_widened_mask_costs_nothing_outside():
    source = _source()
    arm = source.copy()
    arm[:, 20:44, 36:60] = 0  # the target and 4 px round it
    row = score.score(source, _target(), {"a": arm}, grow=8)["arms"]["a"]
    assert row["outside_psnr"] == float("inf")
    narrow = score.score(source, _target(), {"a": arm}, grow=1)["arms"]["a"]
    assert narrow["outside_psnr"] < 40


def test_outside_psnr_is_the_pooled_error_and_names_the_worst_frame():
    source = _source()
    arm = source.copy()
    arm[2] = arm[2] + 10  # 255 + 10 wraps, but only inside the target
    row = score.score(source, _target(), {"a": arm}, grow=8)["arms"]["a"]
    assert row["worst_frame"] == pytest.approx(score.psnr(100), abs=0.01)
    assert row["outside_psnr"] == pytest.approx(score.psnr(100 / COUNT), abs=0.01)


def test_flicker_is_seen_outside_and_in_the_fill_separately():
    source = _source()
    pulsing, filled = source.copy(), source.copy()
    pulsing[1::2] = np.where(_target()[1::2, ..., None], 255, source[1::2] + 6)
    filled[:, 24:40, 40:56] = 100
    filled[1::2, 24:40, 40:56] = 120
    arms = score.score(
        source, _target(), {"pulsing": pulsing, "filled": filled}, grow=4
    )["arms"]
    assert arms["source"]["static_flicker"] == 0
    assert arms["pulsing"]["static_flicker"] == pytest.approx(6, abs=0.5)
    assert arms["pulsing"]["flow_flicker"] == pytest.approx(6, abs=0.5)
    assert arms["pulsing"]["filled_change"] == 0
    assert arms["filled"]["static_flicker"] == 0
    assert arms["filled"]["filled_change"] == pytest.approx(20, abs=0.5)


def test_a_one_frame_jump_in_brightness_is_named():
    source = _source()
    arm = source.copy()
    arm[3:] = np.where(_target()[3:, ..., None], 255, source[3:] - 5)
    rows = score.score(source, _target(), {"same": source, "a": arm}, grow=4)["arms"]
    assert rows["same"]["brightness_steps"] == []
    assert rows["a"]["brightness_steps"] == [3]
    assert rows["a"]["brightness_step"] == [3, pytest.approx(-5, abs=0.1)]


def test_an_arm_of_another_size_is_resized_and_a_short_one_refused():
    source = _source()
    big = np.kron(source, np.ones((1, 2, 2, 1), np.uint8))
    row = score.score(source, _target(), {"big": big}, grow=8)["arms"]["big"]
    assert row["native_size"] == [WIDTH * 2, HEIGHT * 2]
    assert row["outside_psnr"] == float("inf")
    with pytest.raises(ValueError, match="4 frames"):
        score.score(source, _target(), {"short": source[:4]})


def test_a_mask_over_everything_is_refused():
    source = _source()
    with pytest.raises(ValueError, match="nothing to measure"):
        score.score(source, np.ones((COUNT, HEIGHT, WIDTH), bool), {"a": source})


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_command_writes_scores_and_one_side_by_side(tmp_path):
    source = _source()
    mask = np.repeat(_target()[..., None], 3, axis=3).astype(np.uint8) * 255
    for name, frames in {"source": source, "mask": mask, "a": source}.items():
        tf.write_clip(str(tmp_path / f"{name}.mp4"), frames, 24)
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(BENCH / "removal_arms_score.py")]
        + ["--source", str(tmp_path / "source.mp4")]
        + ["--mask", str(tmp_path / "mask.mp4")]
        + ["--arm", f"a={tmp_path / 'a.mp4'}", "--arm", f"b={tmp_path / 'a.mp4'}"]
        + ["--out-dir", str(out), "--grow", "4"],
        check=True,
        capture_output=True,
    )
    scores = json.loads((out / "scores.json").read_text())
    assert set(scores["arms"]) == {"source", "a", "b"}
    frames, fps = tf.read_clip(str(out / "side-by-side.mp4"))
    assert frames.shape == (COUNT, HEIGHT * 2, WIDTH * 2, 3) and fps == 24
