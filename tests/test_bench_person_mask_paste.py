"""The person-mask paste probe's arithmetic (#1320, #2262) on made-up frames:
no model. The last test runs the command itself, so it needs ffmpeg."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import person_mask_paste as probe  # noqa: E402

from dw.tasks.face_track import paste_crop  # noqa: E402

CROP = 64
SQUARE = [20, 10, 32, 32]


def _noise(count, height, width, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (count, height, width, 3), np.uint8)


def _box(count, left, right):
    masks = np.zeros((count, CROP, CROP), np.uint8)
    masks[:, 16:48, left:right] = 255
    return masks


def _track(count, resets=(0,), pad=0, strength=1.0):
    return {
        "source": {"width": 80, "height": 60, "frames": count, "fps": 24},
        "frames": [{"crop": SQUARE, "strength": strength}] * count,
        "crop_frames": count + 2 * pad,
        "pad_before": pad,
        "resets": [{"frame": f, "reason": "shot", "detail": None} for f in resets],
    }


def test_outside_the_mask_the_frame_is_the_source_exactly():
    source, crops = _noise(3, 60, 80, 1), _noise(3, CROP, CROP, 2)
    masks = _box(3, 24, 40)
    frames, used, facts = probe.paste_person(
        source, crops, _track(3), masks, masks, grow=0, soften=0
    )
    # Mask columns 24-40 of the crop are 12-20 of the square, 32-40 of the frame;
    # a pixel either side is the resize's own edge
    changed = np.any([f != s for f, s in zip(frames, source)], axis=(0, 3))
    rows, columns = np.nonzero(changed)
    assert columns.min() >= 31 and columns.max() <= 40
    assert rows.min() >= 17 and rows.max() <= 34
    assert changed[20:32, 33:39].any()
    assert facts["pasted"] == 3 and facts["outline_overlap_mean"] == 1.0


def test_a_mask_of_everything_is_the_shipped_paste():
    source, crops = _noise(1, 60, 80, 3)[0], _noise(1, CROP, CROP, 4)[0]
    everything = np.full((CROP, CROP), 255, np.uint8)
    for square in (SQUARE, [60, -8, 32, 32]):
        ours = probe.paste_masked(source, crops, square, 0.7, everything, 0.3)
        shipped = paste_crop(source, Image.fromarray(crops), square, 0.7, 0.3, True)
        assert np.array_equal(ours, shipped)


def test_the_mask_joins_the_person_of_both_crops():
    mask = probe.person_masks(_box(1, 10, 20), _box(1, 30, 40), {0}, 0, 0)[0]
    assert np.array_equal(mask, np.maximum(_box(1, 10, 20), _box(1, 30, 40))[0])
    assert probe.overlap(_box(1, 10, 30)[0], _box(1, 20, 40)[0]) == pytest.approx(1 / 3)


def test_averaging_stops_at_a_cut():
    masks = np.concatenate([_box(3, 0, 20), _box(3, 40, 60)])
    cut = probe.average_three(masks, {0, 3})
    assert all(np.array_equal(a, m) for a, m in zip(cut, masks))
    # The same masks with no cut do run into each other
    through = probe.average_three(masks, {0})
    assert 0 < through[2][20, 50] < 255
    assert 0 < through[3][20, 10] < 255


def test_a_miss_neither_thins_its_neighbours_nor_is_filled_by_them():
    masks = _box(3, 10, 30)
    masks[1] = 0
    averaged = probe.average_three(masks, {0})
    assert np.array_equal(averaged[0], masks[0])
    assert not averaged[1].any()


def test_an_empty_mask_keeps_the_source_and_is_counted():
    source, crops = _noise(3, 60, 80, 5), _noise(3, CROP, CROP, 6)
    masks = _box(3, 10, 50)
    masks[1] = 0
    frames, _, facts = probe.paste_person(
        source, crops, _track(3), masks, masks, grow=2, soften=2
    )
    assert np.array_equal(frames[1], source[1])
    assert not np.array_equal(frames[0], source[0])
    assert (facts["pasted"], facts["empty_mask_frames"]) == (2, 1)


def test_the_colour_match_reads_only_the_masked_pixels():
    source = np.full((60, 80, 3), 100, np.uint8)
    crop = np.full((CROP, CROP, 3), 140, np.uint8)
    crop[:, :16] = 0  # a dark area outside the person must not shift the person
    person = _box(1, 28, 44)[0]
    out = probe.paste_masked(source, crop, SQUARE, 1.0, person, 0.3)
    assert np.array_equal(out, source)


@pytest.mark.parametrize("short", ["source", "redrawn", "original", "new"])
def test_mismatched_lengths_are_refused(short):
    parts = {
        "source": _noise(4, 60, 80, 7),
        "redrawn": _noise(4, CROP, CROP, 8),
        "original": _box(4, 10, 50),
        "new": _box(4, 10, 50),
    }
    parts[short] = parts[short][:3]
    with pytest.raises(ValueError, match="3 frames"):
        probe.paste_person(
            parts["source"],
            parts["redrawn"],
            _track(4),
            parts["original"],
            parts["new"],
            2,
            2,
        )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_command_writes_four_full_frame_clips_with_the_takes_sound(tmp_path):
    from matting_probe import decode, encode_grey

    def make(name, size, count, *sound):
        command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi"]
        command += ["-i", f"testsrc=size={size}:rate=24", *sound]
        command += ["-frames:v", str(count), str(tmp_path / name)]
        subprocess.run(command, check=True)

    make("take.mp4", "80x60", 5, "-f", "lavfi", "-i", "sine=duration=0.2")
    make("crops.mp4", "64x64", 7)
    encode_grey("ffmpeg", list(_box(7, 16, 48)), 24, tmp_path / "mask.mp4")
    (tmp_path / "track.json").write_text(json.dumps(_track(5, pad=1)))
    mask = f"{tmp_path / 'mask.mp4'},{tmp_path / 'mask.mp4'}"
    out = tmp_path / "out"
    argv = ["paste", "--take", "t", "--source", str(tmp_path / "take.mp4")]
    argv += ["--redrawn", str(tmp_path / "crops.mp4")]
    argv += ["--track", str(tmp_path / "track.json"), "--mask", f"C={mask}"]
    argv += ["--mask", f"D={mask}", "--grow", "2", "--soften", "1", "--out", str(out)]
    assert probe.main(argv) == 0
    for arm in "ABCD":
        frames, fps = decode("ffmpeg", out / f"t-{arm}.mp4")
        assert (frames.shape, fps) == ((5, 60, 80, 3), 24)
        probed = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(out / f"t-{arm}.mp4")],
            capture_output=True,
            text=True,
        ).stderr
        assert "Audio:" in probed
