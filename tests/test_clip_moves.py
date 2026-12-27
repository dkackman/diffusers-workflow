"""punch_in and shake_video: the framing moves, and nothing else does."""

import numpy as np
import pytest
from PIL import Image

from dw.media_types import AudioVideo
from dw.shots import shot_record
from dw.task_domains import task_argument_errors
from dw.tasks.clip_moves import punch_in, shake_video

WIDTH, HEIGHT = 160, 90


def picture():
    """Red across, green down: a pixel's colour is its place in the frame."""
    x = np.linspace(0, 250, WIDTH)[np.newaxis, :].repeat(HEIGHT, 0)
    y = np.linspace(0, 250, HEIGHT)[:, np.newaxis].repeat(WIDTH, 1)
    return Image.fromarray(np.stack([x, y, x * 0], -1).round().astype(np.uint8))


def clip(count=24):
    return AudioVideo(
        [picture() for _ in range(count)],
        np.ones((2, count * 100), np.float32),
        2400,
        fps=24,
        shots=[shot_record("a", 0, count)],
    )


def centre(frame):
    """Where in the source the middle of `frame` looks, as fractions."""
    red, green, _ = frame.getpixel((WIDTH // 2, HEIGHT // 2))
    return red / 250, green / 250


def span(frame):
    """How much of the source's width `frame` shows."""
    row = np.asarray(frame)[HEIGHT // 2, :, 0].astype(float)
    return (row[-1] - row[0]) / 250


def same(frame):
    return np.array_equal(np.asarray(frame), np.asarray(picture()))


class TestPunchIn:
    def test_it_shows_the_asked_part_at_the_clips_size(self):
        result = punch_in(clip(3), 2, center_x=0.3, center_y=0.6)
        for frame in result.frames:
            assert frame.size == (WIDTH, HEIGHT)
            assert span(frame) == pytest.approx(0.5, abs=0.02)
            assert centre(frame) == pytest.approx((0.3, 0.6), abs=0.02)

    def test_sound_length_and_shots_are_untouched(self):
        source = clip()
        result = punch_in(source, 1.5)
        assert len(result.frames) == 24 and result.fps == 24
        assert result.audio is source.audio
        assert result.shots == source.shots

    def test_a_window_past_the_edge_is_moved_inside(self):
        frame = punch_in(clip(1), 2, center_x=0, center_y=1).frames[0]
        assert centre(frame) == pytest.approx((0.25, 0.75), abs=0.02)

    def test_it_lasts_num_frames_then_goes_back(self):
        result = punch_in(clip(10), 2, start_frame=3, num_frames=4)
        assert [same(f) for f in result.frames] == [True] * 3 + [False] * 4 + [True] * 3

    def test_a_ramp_arrives_on_its_last_frame_and_holds(self):
        result = punch_in(clip(12), 2, start_frame=2, ramp_frames=6)
        spans = [span(f) for f in result.frames]
        assert same(result.frames[2])
        assert all(b <= a + 1e-6 for a, b in zip(spans, spans[1:]))
        assert spans[6] > 0.52
        assert spans[7] == spans[11] == pytest.approx(0.5, abs=0.02)

    def test_a_pull_out(self):
        result = punch_in(clip(8), 1, from_zoom=2, ramp_frames=8)
        assert span(result.frames[0]) == pytest.approx(0.5, abs=0.02)
        assert same(result.frames[-1])

    def test_a_pull_out_starts_centred_where_the_framing_is(self):
        result = punch_in(clip(8), 1, center_x=0.3, from_zoom=2, ramp_frames=8)
        assert centre(result.frames[0]) == pytest.approx((0.3, 0.5), abs=0.02)

    @pytest.mark.parametrize("name", ["center_x", "start_frame", "from_zoom"])
    def test_a_null_is_refused_by_name(self, name):
        with pytest.raises(ValueError, match=name):
            punch_in(clip(4), 2, **{name: None})

    def test_refusals(self):
        with pytest.raises(ValueError, match="past the clip"):
            punch_in(clip(4), 2, start_frame=4)
        with pytest.raises(ValueError, match="zoom"):
            punch_in(clip(4), 0.5)
        with pytest.raises(ValueError, match="center_x"):
            punch_in(clip(4), 2, center_x=1.5)
        with pytest.raises(ValueError, match="as a video"):
            punch_in(picture(), 2)


class TestShake:
    def test_the_same_seed_shakes_the_same_way(self):
        def run(seed):
            return [np.asarray(f) for f in shake_video(clip(6), 0.05, seed=seed).frames]

        assert np.array_equal(run(1), run(1))
        assert not np.array_equal(run(1), run(2))

    def test_the_picture_moves_no_further_than_amount_and_shows_no_edge(self):
        result = shake_video(clip(48), 0.05, seed=3)
        places = np.array([centre(f) for f in result.frames])
        assert np.abs(places - 0.5).max() <= 0.05 + 0.01
        assert np.abs(places - 0.5).max() > 0.01
        for frame in result.frames:
            assert span(frame) == pytest.approx(0.9, abs=0.02)

    def test_a_hit_jolts_dies_away_and_leaves_the_rest_alone(self):
        result = shake_video(clip(24), 0.05, hits=[6], decay_frames=8, seed=5)
        untouched = [index for index, f in enumerate(result.frames) if same(f)]
        # its last frame's move is under a pixel at this size
        assert [i for i in untouched if i != 13] == [*range(6), *range(14, 24)]
        moved = np.hypot(*(np.array(centre(result.frames[6])) - 0.5))
        assert moved == pytest.approx(0.05, abs=0.012)

    def test_hits_read_like_every_other_number(self):
        def run(hits):
            result = shake_video(clip(8), 0.05, hits=hits, seed=1)
            return [np.asarray(f) for f in result.frames]

        assert np.array_equal(run([2, 5]), run(["2", 5.0]))

    @pytest.mark.parametrize("name", ["amount", "rate", "decay_frames"])
    def test_a_null_is_refused_by_name(self, name):
        with pytest.raises(ValueError, match=name):
            shake_video(clip(4), **{name: None})

    def test_an_empty_hits_list_is_the_whole_clip(self):
        assert not same(shake_video(clip(2), 0.05, hits=[], seed=1).frames[0])

    def test_refusals(self):
        with pytest.raises(ValueError, match="amount"):
            shake_video(clip(4), 0.5)
        with pytest.raises(ValueError, match="past the clip"):
            shake_video(clip(4), hits=[9])
        with pytest.raises(ValueError, match="hits"):
            shake_video(clip(4), hits=[1.5])
        with pytest.raises(ValueError, match="fps"):
            shake_video([picture()] * 4)


@pytest.mark.parametrize(
    "command, arguments, refused",
    [
        ("shake_video", {"amount": 0.5}, True),
        ("shake_video", {"hits": [-1]}, True),
        ("shake_video", {"hits": ["variable:hit"], "amount": 0.02}, False),
        ("shake_video", {"hits": ["41", "77"]}, False),
        ("shake_video", {"hits": ["soon"]}, True),
        ("punch_in", {"zoom": 0.8}, True),
        ("punch_in", {"zoom": 1.8, "center_x": 0.4}, False),
    ],
)
def test_validation_refuses_what_a_run_would(command, arguments, refused):
    step = {
        "name": "move",
        "task": {"command": command, "arguments": {"clip": "x", **arguments}},
    }
    assert bool(task_argument_errors({"steps": [step]})) is refused
