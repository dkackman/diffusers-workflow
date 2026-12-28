"""change_speed and reverse_video: the picture, the track and the shots of a
clip played at another speed, or backwards, stay in step."""

import numpy as np
import pytest
from PIL import Image

from dw.media_types import AudioVideo
from dw.shots import shot_record
from dw.tasks.clip_speed import change_speed, reverse_video
from dw.task_domains import task_argument_errors

RATE = 48000
FPS = 24


def frames(count):
    return [Image.new("RGB", (8, 8), (index, 0, 0)) for index in range(count)]


def order(video):
    return [frame.getpixel((0, 0))[0] for frame in video.frames]


def tone(seconds, hz=440, channels=2):
    t = np.arange(int(seconds * RATE)) / RATE
    return np.tile(0.5 * np.sin(2 * np.pi * hz * t), (channels, 1)).astype(np.float32)


def pitch(track):
    middle = track[0][len(track[0]) // 4 : -len(track[0]) // 4]
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
    return spectrum.argmax() * RATE / len(middle)


def clip(count=48, audio=True, shots=None, channels=2):
    track = tone(count / FPS, channels=channels) if audio else None
    return AudioVideo(
        frames(count), track, RATE if audio else None, fps=FPS, shots=shots
    )


class TestSpeed:
    @pytest.mark.parametrize(
        "speed, count", [(0.5, 96), (2, 24), (1.5, 32), (0.3, 160)]
    )
    def test_the_picture_and_the_track_are_the_same_new_length(self, speed, count):
        result = change_speed(clip(), speed)
        assert len(result.frames) == count
        assert result.fps == FPS
        assert result.audio.shape == (2, round(count * RATE / FPS))

    def test_half_speed_shows_every_frame_twice(self):
        assert order(change_speed(clip(4), 0.5)) == [0, 0, 1, 1, 2, 2, 3, 3]

    def test_double_speed_drops_every_other_frame(self):
        assert order(change_speed(clip(8), 2)) == [0, 2, 4, 6]

    def test_speed_one_changes_nothing(self):
        source = clip()
        result = change_speed(source, 1)
        assert order(result) == order(source)
        assert np.array_equal(result.audio, source.audio)

    # 7 aborted the whole process while atempo took it in one pass
    @pytest.mark.parametrize("speed", [0.1, 0.3, 0.5, 2, 5, 7, 10])
    def test_the_pitch_is_kept_and_the_sound_reaches_the_end(self, speed):
        track = change_speed(clip(240), speed).audio
        assert pitch(track) == pytest.approx(440, rel=0.02)
        assert np.abs(track[:, -RATE // 10 :]).max() > 0.2

    @pytest.mark.parametrize("speed", [0.5, 2])
    def test_a_tape_speed_moves_the_pitch(self, speed):
        track = change_speed(clip(96), speed, keep_pitch=False).audio
        assert pitch(track) == pytest.approx(440 * speed, rel=0.02)

    @pytest.mark.parametrize("keep_pitch", [True, False])
    def test_a_sound_stays_on_its_frame(self, keep_pitch):
        source = clip()
        source.audio = np.zeros_like(source.audio)
        source.audio[:, RATE : RATE + 2400] = tone(0.05)  # one second in
        track = change_speed(source, 0.5, keep_pitch=keep_pitch).audio
        loud = np.flatnonzero(np.abs(track[0]) > 0.1)
        assert loud[0] / RATE == pytest.approx(2.0, abs=0.06)

    def test_mono_stays_mono(self):
        assert change_speed(clip(channels=1), 0.5).audio.shape[0] == 1

    def test_blend_mixes_neighbours_but_not_across_a_cut(self):
        shots = [shot_record("a", 0, 2), shot_record("b", 2, 2, hard_cut=True)]
        source = AudioVideo(
            [Image.new("RGB", (4, 4), (v, 0, 0)) for v in (0, 100, 200, 240)],
            None,
            None,
            fps=FPS,
            shots=shots,
        )
        result = change_speed(source, 0.5, in_between="blend")
        assert order(result) == [0, 50, 100, 100, 200, 220, 240, 240]

    def test_an_interpolated_clip_comes_back_to_the_films_rate(self):
        """Smooth slow motion: twice the frames at twice the rate, half speed,
        at the film's own rate shows each frame once."""
        smooth = AudioVideo(frames(20), None, None, fps=48)
        result = change_speed(smooth, 0.5, fps=24)
        assert result.fps == 24
        assert order(result) == list(range(20))

    def test_the_shots_move_with_their_frames(self):
        shots = [
            shot_record("a", 0, 20),
            shot_record("b", 20, 28, hard_cut=True, segment_file="b.mp4"),
        ]
        result = change_speed(clip(shots=shots), 0.5)
        assert [(s["start_frame"], s["num_frames"]) for s in result.shots] == [
            (0, 40),
            (40, 56),
        ]
        assert result.shots[1]["hard_cut"] is True
        assert "segment_file" not in result.shots[1]
        assert sum(s["num_samples"] for s in result.shots) == result.audio.shape[1]

    def test_a_shot_sped_past_is_dropped_and_the_rest_cover_the_clip(self):
        shots = [
            shot_record("a", 0, 4),
            shot_record("b", 4, 1),
            shot_record("c", 5, 43),
        ]
        result = change_speed(clip(shots=shots), 8)
        assert sum(s["num_frames"] for s in result.shots) == len(result.frames)
        assert "b" not in [s["name"] for s in result.shots]

    def test_a_dropped_shot_leaves_its_cut_to_the_next(self):
        shots = [
            shot_record("a", 0, 24),
            shot_record("b", 24, 2, hard_cut=True),
            shot_record("c", 26, 22),
        ]
        result = change_speed(clip(shots=shots), 3.3)
        assert [s["name"] for s in result.shots] == ["a", "c"]
        assert result.shots[1]["hard_cut"] is True

    @pytest.mark.parametrize("keep_pitch", [True, False])
    @pytest.mark.parametrize("samples", [1, 100])
    def test_a_track_of_almost_nothing_is_silence(self, samples, keep_pitch):
        source = clip()
        source.audio = np.ones((2, 2400), np.float32) * 0.1
        source.audio[:, samples:] = 0
        source.audio = source.audio[:, : max(samples, 2)]
        track = change_speed(source, 10, keep_pitch=keep_pitch).audio
        assert track.shape == (2, 10000) and not track.any()

    def test_an_empty_track_is_no_track(self):
        source = clip()
        source.audio = source.audio[:, :0]
        assert change_speed(source, 2).audio is None

    def test_a_clip_with_no_track_stays_silent(self):
        assert change_speed(clip(audio=False), 2).audio is None

    def test_refusals(self):
        for arguments in ({"speed": 0.05}, {"speed": 11}, {"speed": 0}):
            with pytest.raises(ValueError, match="speed"):
                change_speed(clip(4), **arguments)
        with pytest.raises(ValueError, match="in_between"):
            change_speed(clip(4), 2, in_between="flow")
        with pytest.raises(ValueError, match="frame rate"):
            change_speed(frames(4), 2, fps=24)


class TestReverse:
    def test_the_picture_and_the_track_run_backwards(self):
        source = clip(4)
        source.audio = np.zeros_like(source.audio)
        source.audio[:, 0] = 1.0
        result = reverse_video(source)
        assert order(result) == [3, 2, 1, 0]
        assert result.audio[0, -1] == 1.0 and result.audio[0, 0] == 0

    def test_the_sound_can_be_left_running_forwards(self):
        source = clip(4)
        assert np.array_equal(reverse_video(source, sound="keep").audio, source.audio)

    def test_twice_is_the_clip_again(self):
        shots = [
            shot_record("a", 0, 10),
            shot_record("b", 10, 20, overlap_frames=4),
            shot_record("c", 30, 18, hard_cut=True),
        ]
        source = clip(shots=shots)
        once = reverse_video(source)
        assert [s["name"] for s in once.shots] == ["c", "b", "a"]
        # the cut is now b's to open, and the dissolved frames lead into a
        assert [(s["start_frame"], s["num_frames"]) for s in once.shots] == [
            (0, 18),
            (18, 16),
            (34, 14),
        ]
        assert once.shots[1]["hard_cut"] is True and "hard_cut" not in once.shots[0]
        assert once.shots[2]["overlap_frames"] == 4
        again = reverse_video(once)
        assert order(again) == order(source)
        assert np.array_equal(again.audio, source.audio)
        keys = ("name", "start_frame", "num_frames", "overlap_frames", "hard_cut")
        assert [[s.get(k) for k in keys] for s in again.shots] == [
            [s.get(k) for k in keys] for s in shots
        ]

    def test_an_unknown_sound_is_refused(self):
        with pytest.raises(ValueError, match="sound"):
            reverse_video(clip(4), sound="off")


@pytest.mark.parametrize(
    "arguments, refused",
    [({"speed": 20}, True), ({"speed": -1}, True), ({"speed": 0.5}, False)],
)
def test_validation_refuses_a_speed_a_run_would(arguments, refused):
    step = {
        "name": "slow",
        "task": {"command": "change_speed", "arguments": {"clip": "x", **arguments}},
    }
    assert bool(task_argument_errors({"steps": [step]})) is refused
