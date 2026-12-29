"""
Unit tests for the concat_videos task - the standalone counterpart of the
chained pipeline step's stitching.
"""

import tempfile
from unittest.mock import patch

import numpy
import pytest
import torch
from PIL import Image

from dw.media_types import AudioVideo
from dw.output_extraction import get_artifact_list
from dw.result import Result
from dw.tasks.concat_videos import concat_videos
from dw.tasks.task import Task


def frames(count, color=(0, 0, 0)):
    return [Image.new("RGB", (8, 8), color) for _ in range(count)]


def audio_video(num_frames, level, fps=4, sample_rate=100):
    samples = int(num_frames / fps * sample_rate)
    audio = numpy.full((2, samples), float(level), dtype=numpy.float32)
    return AudioVideo(frames(num_frames), audio, sample_rate)


class TestConcatVideos:
    def test_joins_plain_frame_lists(self):
        first, second = frames(4), frames(6)

        result = concat_videos([first, second])

        assert isinstance(result, AudioVideo)
        assert len(result.frames) == 10
        assert result.audio is None

    def test_trims_the_head_of_every_later_video(self):
        result = concat_videos([frames(4), frames(4), frames(4)], trim_frames=1)

        assert len(result.frames) == 4 + 3 + 3

    def test_frames_are_carried_by_identity(self):
        first, second = frames(2), frames(2)

        result = concat_videos([first, second])

        assert result.frames[0] is first[0]
        assert result.frames[2] is second[0]

    def test_joins_audio_in_step_with_the_trimmed_video(self):
        videos = [audio_video(8, 1), audio_video(8, 2)]

        result = concat_videos(videos, trim_frames=2, fps=4)

        assert len(result.frames) == 14
        assert result.audio.shape == (2, int(14 / 4 * 100))
        assert result.sample_rate == 100

    def test_untrimmed_audio_concatenates_whole(self):
        videos = [audio_video(8, 1), audio_video(8, 2)]

        result = concat_videos(videos)

        assert result.audio.shape == (2, 400)

    def test_mixed_inputs_keep_the_audio_that_exists(self):
        # #553: the silent first video now fills its own length with
        # silence rather than being skipped, which is why it needs fps -
        # the same requirement trimming or crossfading audio already has
        videos = [frames(4), audio_video(8, 1)]

        result = concat_videos(videos, fps=4)

        assert len(result.frames) == 12
        assert result.audio.shape == (2, 100 + 200)

    def test_mismatched_sample_rates_are_resampled_to_the_highest(self, caplog):
        """#108: a 24 kHz voice clip paired onto a 32 kHz generation used to
        fail the run mid-way, after the earlier steps had already written
        their files, with an error that named neither which shot to fix nor
        the `resample_audio` task that was the remedy. The difference has no
        editorial meaning - unlike a level jump - so it is converted."""
        videos = [audio_video(8, 1), audio_video(8, 2, sample_rate=200)]

        with caplog.at_level("WARNING"):
            result = concat_videos(videos)

        assert result.sample_rate == 200
        # both halves at the joined rate: two 2 s videos at 200 Hz. The
        # first was resampled up from 100, so its 200 samples became 400
        assert result.audio.shape[1] == pytest.approx(800, abs=4)
        assert "resampling them all to 200 Hz" in caplog.text

    def test_the_resample_warning_names_which_video(self, caplog):
        """ "24000 then 32000" does not say which entry of a six-shot list to
        look at."""
        videos = ["first.mp4", audio_video(8, 2, sample_rate=200)]

        with caplog.at_level("WARNING"):
            with patch(
                "dw.tasks.joins.load_audio_video",
                return_value=audio_video(8, 1),
            ):
                concat_videos(videos)

        assert "100 Hz: first.mp4" in caplog.text
        assert "200 Hz: video 2" in caplog.text
        assert "resample_audio" in caplog.text

    def test_a_track_with_no_sample_rate_is_refused_by_name(self):
        """Joined unscaled it would play at the wrong speed and pitch; the
        refusal names the input and the remedy the generation warning gives."""
        unrated = audio_video(8, 1)
        unrated.sample_rate = None
        videos = [unrated, audio_video(8, 2, sample_rate=200)]

        with pytest.raises(ValueError) as raised:
            concat_videos(videos)

        message = str(raised.value)
        assert message.startswith(
            "concat_videos: 'video 1' has audio with no sample rate"
        )
        assert "join the saved file through an output: reference" in message

    def test_an_explicit_sample_rate_pins_the_target(self):
        videos = [audio_video(8, 1), audio_video(8, 2, sample_rate=200)]

        result = concat_videos(videos, sample_rate=100)

        assert result.sample_rate == 100

    def test_matching_rates_are_left_alone(self, caplog):
        videos = [audio_video(8, 1), audio_video(8, 2)]

        with caplog.at_level("WARNING"):
            result = concat_videos(videos)

        assert result.sample_rate == 100
        assert "resampling" not in caplog.text

    def test_trimmed_audio_without_fps_raises(self):
        videos = [audio_video(8, 1), audio_video(8, 2)]

        with pytest.raises(ValueError, match="fps"):
            concat_videos(videos, trim_frames=2)

    def test_an_empty_list_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            concat_videos([])

    def test_mismatched_frame_sizes_raise(self):
        # Shots of different sizes were once "normalized" by a stabilize pass
        # that actually rescaled every frame; refusing them names the real
        # problem instead of quietly producing a film that jumps size mid-cut
        wide = [Image.new("RGB", (16, 8)) for _ in range(3)]

        with pytest.raises(ValueError, match="8x8.*16x8"):
            concat_videos([frames(3), wide])

    def test_the_result_is_a_single_artifact(self):
        # add_result flattens lists - the joined video must never be one
        result = concat_videos([frames(3), frames(3)])

        assert len(get_artifact_list(result)) == 1


class TestPreviousResultChainAudioFit:
    """#197 reopened: a per-shot artifact's own saved file could be correct
    while the artifact object still held unfitted audio, because the fit in
    save_audio_video only ever adjusted a local variable used for muxing. A
    later previous_result: consumer such as concat_videos reads the artifact
    straight out of the result store, bypassing save() entirely - so the
    regression has to be proven at the concat output, not the per-shot file.
    """

    def shot(self, num_frames, sample_count, fps=24, sample_rate=1000):
        # Mirrors what a codec mux leaves behind: audio slightly off the
        # exact frame-derived length, the drift save_audio_video is meant
        # to absorb before the artifact is handed to a later step.
        audio = torch.zeros((2, sample_count))
        artifact = AudioVideo(frames(num_frames), audio, sample_rate)
        result = Result({"content_type": "video/mp4", "fps": fps})
        result.add_result(artifact)
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video"),
            patch("dw.result.is_av_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")
        # What a previous_result: reference resolves to: the same artifact
        # object save() just mutated, not a copy.
        return artifact

    def test_concat_output_reflects_the_fit_not_the_raw_shots(self):
        # 48 frames @ 24fps @ 1000Hz -> 2000 samples exactly, each shot
        # generated with codec-padding drift on either side of that.
        first = self.shot(48, 1900)  # padded up to 2000
        second = self.shot(48, 2100)  # trimmed down to 2000

        result = concat_videos([first, second], fps=24)

        assert result.audio.shape == (2, 4000)


class TestTaskDispatch:
    def test_concat_videos_runs_through_task(self):
        task = Task({"command": "concat_videos", "arguments": {}}, "cpu")

        result = task.run({"videos": [frames(2), frames(2)]})

        assert isinstance(result, AudioVideo)
        assert len(result.frames) == 4

    def test_slice_audio_runs_through_task(self):
        task = Task({"command": "slice_audio", "arguments": {}}, "cpu")

        result = task.run(
            {
                "audio": numpy.ones((2, 400), dtype=numpy.float32),
                "sample_rate": 100,
                "start_seconds": 1,
                "duration_seconds": 2,
            }
        )

        assert result.audio.shape == (2, 200)
        assert result.sample_rate == 100

    def test_crossfade_audio_runs_through_task(self):
        task = Task({"command": "crossfade_audio", "arguments": {}}, "cpu")

        result = task.run(
            {
                "audios": [
                    numpy.ones((2, 200), dtype=numpy.float32),
                    numpy.ones((2, 200), dtype=numpy.float32),
                ],
                "sample_rate": 100,
                "crossfade_ms": 100,  # 10 samples of overlap
            }
        )

        assert result.audio.shape == (2, 390)


class TestAudioBleed:
    def silent_head(self, num_frames, tail_level, fps=4, sample_rate=100):
        """A shot that opens on silence and ends on sound, the way H3 renders one."""
        samples = int(num_frames / fps * sample_rate)
        audio = numpy.zeros((2, samples), dtype=numpy.float32)
        audio[:, samples // 2 :] = tail_level
        return AudioVideo(frames(num_frames), audio, sample_rate)

    def test_the_tail_fills_the_next_shots_silent_head(self):
        first = self.silent_head(8, 0.5)
        second = self.silent_head(8, 0.5)

        result = concat_videos([first, second], audio_bleed_ms=500, fps=4)

        seam = first.audio.shape[1]
        assert result.audio[0, seam] == pytest.approx(0.5, abs=1e-3)
        assert result.audio[0, seam + 10] > 0.0  # the hole is filled

    def test_the_default_leaves_the_seam_alone(self):
        first = self.silent_head(8, 0.5)
        second = self.silent_head(8, 0.5)

        result = concat_videos([first, second], fps=4)

        seam = first.audio.shape[1]
        assert result.audio[0, seam + 10] == 0.0

    def test_it_does_not_change_the_length(self):
        first = self.silent_head(8, 0.5)
        second = self.silent_head(8, 0.5)

        bled = concat_videos([first, second], audio_bleed_ms=500, fps=4)
        plain = concat_videos([first, second], fps=4)

        assert bled.audio.shape == plain.audio.shape
        assert len(bled.frames) == len(plain.frames)

    def test_trimmed_seams_still_crossfade_instead(self):
        first = audio_video(8, 0.5)
        second = audio_video(8, 0.5)

        result = concat_videos(
            [first, second], trim_frames=2, crossfade_ms=100, audio_bleed_ms=500, fps=4
        )

        # trimmed material means a real crossfade; length loses the trim only
        expected = first.audio.shape[1] + second.audio.shape[1] - 50
        assert result.audio.shape[1] == expected

    def test_it_reaches_every_seam_of_a_longer_cut(self):
        shots = [self.silent_head(8, 0.5) for _ in range(3)]

        result = concat_videos(shots, audio_bleed_ms=500, fps=4)

        for index in (1, 2):
            seam = shots[0].audio.shape[1] * index
            assert result.audio[0, seam + 10] > 0.0

    def test_it_survives_the_task_layer(self):
        first = self.silent_head(8, 0.5)
        second = self.silent_head(8, 0.5)
        task = Task({"command": "concat_videos", "arguments": {}}, "cpu")

        result = task.run({"videos": [first, second], "audio_bleed_ms": 500, "fps": 4})

        seam = first.audio.shape[1]
        assert result.audio[0, seam + 10] > 0.0


class TestSeamFade:
    def test_the_default_seam_is_only_declicked(self):
        first, second = audio_video(8, 0.5), audio_video(8, 0.5)

        result = concat_videos([first, second], fps=4)

        # 3 ms at 100 Hz rounds to no ramp at all - the seam is untouched
        seam = first.audio.shape[1]
        assert result.audio[0, seam - 1] == pytest.approx(0.5)
        assert result.audio[0, seam] == pytest.approx(0.5)

    def test_a_longer_fade_eases_both_sides_of_the_seam(self):
        first, second = audio_video(8, 0.5), audio_video(8, 0.5)

        result = concat_videos([first, second], seam_fade_ms=200, fps=4)

        seam = first.audio.shape[1]
        assert result.audio[0, seam - 1] < 0.1  # faded out into the cut
        assert result.audio[0, seam] < 0.1  # and back in after it
        assert result.audio[0, seam - 25] == pytest.approx(0.5)  # before the ramp
        assert result.audio[0, seam + 25] == pytest.approx(0.5)  # after it

    def test_it_does_not_change_the_length(self):
        first, second = audio_video(8, 0.5), audio_video(8, 0.5)

        faded = concat_videos([first, second], seam_fade_ms=200, fps=4)
        plain = concat_videos([first, second], fps=4)

        assert faded.audio.shape == plain.audio.shape

    def test_a_bleed_takes_precedence_over_the_fade(self):
        first = AudioVideo(frames(8), numpy.full((2, 200), 0.5, numpy.float32), 100)
        second = AudioVideo(frames(8), numpy.zeros((2, 200), numpy.float32), 100)

        result = concat_videos(
            [first, second], audio_bleed_ms=500, seam_fade_ms=200, fps=4
        )

        # the bleed fills the seam, so nothing is faded away
        assert result.audio[0, 200] == pytest.approx(0.5, abs=1e-3)

    def test_the_fade_backs_up_a_bleed_with_no_material(self):
        first = AudioVideo(frames(8), numpy.full((2, 200), 0.5, numpy.float32), 100)
        second = AudioVideo(frames(8), numpy.full((2, 200), 0.5, numpy.float32), 100)

        result = concat_videos(
            [first, second], audio_bleed_ms=0, seam_fade_ms=200, fps=4
        )

        assert result.audio[0, 199] < 0.1


class TestResampleAudioTask:
    def test_resample_audio_runs_through_task(self):
        task = Task({"command": "resample_audio", "arguments": {}}, "cpu")

        result = task.run(
            {
                "audio": numpy.zeros((2, 44100), dtype=numpy.float32),
                "sample_rate": 44100,
                "target_sample_rate": 32000,
            }
        )

        assert result.audio.shape == (2, 32000)
        assert result.sample_rate == 32000


class TestVideoFiles:
    """A shot an earlier run already wrote, named by path rather than passed in."""

    def write_shot(self, path, level, num_frames=4, fps=4, sample_rate=8000):
        from diffusers.utils.export_utils import encode_video

        encode_video(
            frames(num_frames, color=(level, 0, 0)),
            fps=fps,
            output_path=str(path),
            audio=torch.full(
                (2, int(num_frames / fps * sample_rate)),
                level / 255,
                dtype=torch.float32,
            ),
            audio_sample_rate=sample_rate,
        )
        return str(path)

    def test_a_path_is_loaded_with_its_audio(self, tmp_path):
        first = self.write_shot(tmp_path / "shot_1.mp4", 40)
        second = self.write_shot(tmp_path / "shot_2.mp4", 200)

        result = concat_videos([first, second], fps=4)

        assert len(result.frames) == 8
        assert result.sample_rate == 8000
        assert result.audio.shape == (2, 8 / 4 * 8000)

    def test_a_path_joins_a_video_passed_in_directly(self, tmp_path):
        path = self.write_shot(tmp_path / "shot.mp4", 40)

        result = concat_videos(
            [path, audio_video(4, 1, fps=4, sample_rate=8000)], fps=4
        )

        assert len(result.frames) == 8
        assert result.audio.shape[1] == 8 / 4 * 8000

    def test_a_location_dict_is_loaded_with_its_audio(self, tmp_path):
        """The {"location": ...} idiom get_last_frame(video=...) already
        accepts, unwrapped inside the videos list too (#510)."""
        first = self.write_shot(tmp_path / "shot_1.mp4", 40)
        second = self.write_shot(tmp_path / "shot_2.mp4", 200)

        result = concat_videos([{"location": first}, second], fps=4)

        assert len(result.frames) == 8
        assert result.sample_rate == 8000
        assert result.audio.shape == (2, 8 / 4 * 8000)


class TestSilentInputAmongSoundedOnes:
    """#553: a silent input contributed zero duration to the joined track,
    shifting every later shot's audio early instead of the gap it actually
    left in the picture."""

    def test_a_silent_middle_shot_does_not_shift_the_third_shots_audio(self):
        sound, silent, more_sound = (
            audio_video(8, 0.5),
            frames(8),
            audio_video(8, 0.25),
        )

        result = concat_videos([sound, silent, more_sound], fps=4)

        # Each shot is 8 frames @ 4fps @ 100Hz = 200 samples; the silent shot
        # must still occupy its own 200 samples rather than contributing none
        assert result.audio.shape == (2, 600)
        third = result.shots[-1]
        assert third["start_sample"] == 400
        assert third["start_frame"] == 16

    def test_shots_stay_contiguous_across_the_silent_gap(self):
        sound, silent, more_sound = (
            audio_video(8, 0.5),
            frames(8),
            audio_video(8, 0.25),
        )

        result = concat_videos([sound, silent, more_sound], fps=4)

        for earlier, later in zip(result.shots, result.shots[1:]):
            assert (
                earlier["start_sample"] + earlier["num_samples"]
                == later["start_sample"]
            )

    def test_a_silent_first_shot_is_also_filled(self):
        silent, sound = frames(8), audio_video(8, 0.5)

        result = concat_videos([silent, sound], fps=4)

        assert result.audio.shape == (2, 400)
        assert result.shots[-1]["start_sample"] == 200

    def test_no_input_carrying_audio_still_leaves_audio_none(self):
        result = concat_videos([frames(4), frames(4)], fps=4)

        assert result.audio is None


class TestLevelMatching:
    """Independently generated shots land at whatever level the model chose,
    and cutting a -2.6 dBFS shot against a -12.6 dBFS one is audible as a
    drop no fade control can hide - see issue #82."""

    def test_off_by_default(self):
        loud, quiet = audio_video(4, 0.5), audio_video(4, 0.05)

        result = concat_videos([loud, quiet])

        assert result.audio[0][0] == pytest.approx(0.5)
        assert result.audio[0][-1] == pytest.approx(0.05)

    @pytest.mark.parametrize("measure", ["rms", "peak"])
    def test_matching_brings_the_shots_to_one_level(self, measure):
        loud, quiet = audio_video(4, 0.5), audio_video(4, 0.05)

        result = concat_videos([loud, quiet], match_levels=measure)

        # A steady tone's peak and rms are the same figure, so either
        # measure lands both shots on the same sample value
        head, tail = abs(result.audio[0][0]), abs(result.audio[0][-1])
        assert head == pytest.approx(tail, rel=1e-3)

    def test_the_target_level_is_the_callers_to_set(self):
        result = concat_videos(
            [audio_video(4, 0.5), audio_video(4, 0.05)],
            match_levels="peak",
            match_levels_dbfs=-6.0,
        )

        assert abs(result.audio[0][0]) == pytest.approx(10 ** (-6.0 / 20), rel=1e-3)

    def test_a_gain_that_would_clip_is_held_below_full_scale(self, caplog):
        # A track whose peak is far above its rms - matching the rms would
        # ask for a gain that puts the peak past 0 dBFS
        spiky = numpy.full((2, 100), 0.02, dtype=numpy.float32)
        spiky[:, 50] = 0.9
        video = AudioVideo(frames(4), spiky, 100)

        result = concat_videos([video, audio_video(4, 0.02)], match_levels="rms")

        assert float(numpy.abs(result.audio).max()) <= 1.0
        assert "held to" in caplog.text

    def test_a_silent_shot_is_left_alone(self):
        silent = AudioVideo(frames(4), numpy.zeros((2, 100), dtype=numpy.float32), 100)

        result = concat_videos([silent, audio_video(4, 0.5)], match_levels="rms")

        assert float(numpy.abs(result.audio[:, :100]).max()) == 0.0

    def test_a_shot_with_no_soundtrack_joins_as_before(self):
        # #553: fps is now required to fill the silent shot's own length
        result = concat_videos(
            [frames(4), audio_video(4, 0.5)], match_levels="rms", fps=4
        )

        assert result.audio is not None
        assert len(result.frames) == 8

    def test_an_unknown_measure_is_refused(self):
        with pytest.raises(ValueError, match="match_levels"):
            concat_videos([audio_video(4, 0.5)] * 2, match_levels="loudness")

    def test_a_target_above_full_scale_is_refused(self):
        with pytest.raises(ValueError, match="full scale"):
            concat_videos(
                [audio_video(4, 0.5)] * 2, match_levels="peak", match_levels_dbfs=3.0
            )

    def test_an_unmatched_join_warns_when_the_shots_are_levels_apart(self, caplog):
        concat_videos([audio_video(4, 0.5), audio_video(4, 0.05)])

        assert "level jump" in caplog.text
        assert "match_levels" in caplog.text

    def test_shots_already_at_one_level_draw_no_warning(self, caplog):
        concat_videos([audio_video(4, 0.5), audio_video(4, 0.45)])

        assert "level jump" not in caplog.text

    def test_gaining_a_near_silent_shot_up_to_target_warns(self, caplog):
        # #434: -46 dBFS is well below the -40 dBFS a job's own near-silent
        # check treats as having no real content, and matching it to the
        # default -20 dBFS rms target asks for +26 dB - a noise floor raised
        # to dialogue level with only a log line to show for it
        near_silent = audio_video(4, 10 ** (-46.0 / 20))

        concat_videos([audio_video(4, 0.1), near_silent], match_levels="rms")

        assert "near-silent" in caplog.text


class TestInnerLevelStep:
    """#876: match_levels levels a multi-shot input as one unit."""

    def _events(self, call):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            call()
        finally:
            deactivate_context(token)
        return [e for e in events if "inner_level_step" in str(e)]

    def test_a_joined_input_with_a_step_between_its_shots_warns(self):
        inner = concat_videos([audio_video(4, 0.5), audio_video(4, 0.1)])
        assert len(inner.shots) == 2

        found = self._events(
            lambda: concat_videos([inner, audio_video(4, 0.3)], match_levels="rms")
        )

        assert found

    def test_an_even_joined_input_draws_no_warning(self):
        inner = concat_videos([audio_video(4, 0.3), audio_video(4, 0.3)])

        found = self._events(
            lambda: concat_videos([inner, audio_video(4, 0.3)], match_levels="rms")
        )

        assert not found

    def test_a_trimmed_joined_input_still_warns(self):
        inner = concat_videos([audio_video(4, 0.5), audio_video(4, 0.1)])
        inner.fps = 4
        for shot in inner.shots:
            shot.pop("start_sample", None)
            shot.pop("num_samples", None)

        found = self._events(
            lambda: concat_videos([inner, audio_video(4, 0.3)], match_levels="rms")
        )

        assert found

    def test_a_track_replaced_downstream_draws_no_warning(self):
        from dw.events import RunContext, activate_context, deactivate_context

        inner = concat_videos([audio_video(4, 0.5), audio_video(4, 0.1)])
        events = []
        context = RunContext(on_event=events.append)
        context.audio_replaced_downstream = True
        token = activate_context(context)
        try:
            concat_videos([inner, audio_video(4, 0.3)], match_levels="rms")
        finally:
            deactivate_context(token)

        assert not [e for e in events if "inner_level_step" in str(e)]


class TestWarningsReachTheCaller:
    """A warning that only reaches the server's log does not exist from
    outside it - see issue #82, where match_levels verified but the spread
    warning was invisible over MCP."""

    def test_the_level_spread_warning_is_emitted_as_an_event(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([audio_video(4, 0.5), audio_video(4, 0.05)])
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e["event"] == "warning"]
        assert len(warnings) == 1
        assert warnings[0]["kind"] == "level_spread"
        assert warnings[0]["command"] == "concat_videos"
        assert warnings[0]["spread_db"] == pytest.approx(20.0, abs=0.2)
        assert "match_levels" in warnings[0]["message"]

    def test_matched_shots_emit_nothing(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [audio_video(4, 0.5), audio_video(4, 0.05)], match_levels="rms"
            )
        finally:
            deactivate_context(token)

        assert [e for e in events if e["event"] == "warning"] == []

    def test_the_resample_warning_is_emitted_as_an_event(self):
        """#108 again: the conversion shipped, the warning that says it
        happened only reached the server's log, so a caller had every track
        resampled on their behalf with nothing in the job saying so."""
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            with patch(
                "dw.tasks.joins.load_audio_video",
                return_value=audio_video(8, 0.5),
            ):
                concat_videos(["first.mp4", audio_video(8, 0.5, sample_rate=200)])
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e.get("kind") == "sample_rate_mismatch"]
        assert len(warnings) == 1
        assert warnings[0]["command"] == "concat_videos"
        assert warnings[0]["sample_rate"] == 200
        assert warnings[0]["sample_rates"] == {"first.mp4": 100, "video 2": 200}
        assert "resampling them all to 200 Hz" in warnings[0]["message"]
        assert "resample_audio" in warnings[0]["message"]

    def test_mixed_rates_resampled_to_a_pinned_rate_draw_no_warning(self):
        """#594: a pinned sample_rate is the target; no advice to pass it."""
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            result = concat_videos(
                [audio_video(8, 0.5), audio_video(8, 0.5, sample_rate=200)],
                sample_rate=150,
            )
        finally:
            deactivate_context(token)

        assert result.sample_rate == 150
        assert [e for e in events if e.get("event") == "warning"] == []

    def test_agreeing_rates_resampled_to_a_pinned_rate_draw_no_warning(self):
        """#453: inputs that agree, converted to the rate the caller pinned,
        are not 'videos at different sample rates'."""
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            result = concat_videos(
                [audio_video(8, 0.5), audio_video(8, 0.5)], sample_rate=200
            )
        finally:
            deactivate_context(token)

        assert result.sample_rate == 200
        assert [e for e in events if e.get("kind") == "sample_rate_mismatch"] == []

    def test_the_clip_hold_is_emitted_as_a_warning_event(self):
        """#214: match_levels applied silently - a shot held short of the
        target only ever reached the server's log."""
        from dw.events import RunContext, activate_context, deactivate_context

        spiky = numpy.full((2, 100), 0.02, dtype=numpy.float32)
        spiky[:, 50] = 0.9
        video = AudioVideo(frames(4), spiky, 100)

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([video, audio_video(4, 0.02)], match_levels="rms")
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e.get("kind") == "match_levels_held"]
        assert len(warnings) == 1
        assert warnings[0]["command"] == "concat_videos"
        assert warnings[0]["index"] == 0
        assert warnings[0]["shortfall_db"] > 0
        assert "held to" in warnings[0]["message"]
        # #1248: the rms hold leaves room for the join's own AAC overshoot
        assert warnings[0]["ceiling_dbfs"] == -3.0
        # #681: a positional label says its count starts at 1
        assert "video 1 (counting from 1, in join order)" in warnings[0]["message"]

    def test_an_inaudible_clip_hold_draws_no_warning(self):
        """#1416: a hold that falls 0.02 dB short of the target printed as
        '0.0 dB short' - noise a consumer can't tell from a real hold."""
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [audio_video(4, 0.5), audio_video(4, 0.5)],
                match_levels="rms",
                match_levels_dbfs=-2.98,
            )
        finally:
            deactivate_context(token)

        assert [e for e in events if e.get("kind") == "match_levels_held"] == []

    def test_a_clip_held_match_warns_of_the_spread_it_leaves(self):
        """#1368: the held shot stays quiet and the other reaches the target,
        so the join is not matched - the warning says by how much and what
        target every shot can reach."""
        from dw.events import RunContext, activate_context, deactivate_context

        spiky = numpy.full((2, 100), 0.02, dtype=numpy.float32)
        spiky[:, 50] = 0.9
        video = AudioVideo(frames(4), spiky, 100)

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [video, audio_video(4, 0.02)],
                match_levels="rms",
                match_levels_dbfs=-18,
            )
        finally:
            deactivate_context(token)

        spread = [e for e in events if e.get("kind") == "match_levels_spread"]
        assert len(spread) == 1
        assert spread[0]["spread_db"] >= 3.0
        assert "match_levels_dbfs" in spread[0]["message"]
        # #2329: no remedy concat_videos cannot carry out
        assert "lufs" not in spread[0]["message"]
        assert "limiter" not in spread[0]["message"]
        assert spread[0]["suggested_target_dbfs"] < -18

    def test_the_spread_warning_shares_the_seam_level_step_threshold(self):
        """#1368: one owner for the number, one comparator (strict >), so the
        join-time warning and assess_output's seam_level_step agree."""
        from dw import assessment_rules
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.tasks import joins

        spiky = numpy.full((2, 100), 0.02, dtype=numpy.float32)
        spiky[:, 50] = 0.9

        def spreads():
            events = []
            token = activate_context(RunContext(on_event=events.append))
            try:
                concat_videos(
                    [AudioVideo(frames(4), spiky, 100), audio_video(4, 0.02)],
                    match_levels="rms",
                    match_levels_dbfs=-18,
                )
            finally:
                deactivate_context(token)
            return [e for e in events if e.get("kind") == "match_levels_spread"]

        assert not hasattr(joins, "MATCH_RESIDUAL_SPREAD_DB")
        assert (
            assessment_rules.INNER_LEVEL_STEP_WARN_DB is joins.INNER_LEVEL_STEP_WARN_DB
        )
        found = spreads()
        assert len(found) == 1
        spread = found[0]["spread_db"]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(joins, "INNER_LEVEL_STEP_WARN_DB", spread + 0.5)
            assert spreads() == []
            mp.setattr(joins, "INNER_LEVEL_STEP_WARN_DB", spread - 0.5)
            assert len(spreads()) == 1

    def test_an_unheld_match_draws_no_spread_warning(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [audio_video(4, 0.05), audio_video(4, 0.02)], match_levels="rms"
            )
        finally:
            deactivate_context(token)

        assert [e for e in events if e.get("kind") == "match_levels_spread"] == []

    def test_the_near_silent_gain_is_emitted_as_a_warning_event(self):
        """#434: a near-silent input gained up to the target only ever
        reached the server's log, so job.warnings looked clean while the
        noise floor was raised 26 dB toward dialogue level."""
        from dw.events import RunContext, activate_context, deactivate_context

        near_silent = audio_video(4, 10 ** (-46.0 / 20))

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([audio_video(4, 0.1), near_silent], match_levels="rms")
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e.get("kind") == "match_levels_near_silent"]
        assert len(warnings) == 1
        assert warnings[0]["command"] == "concat_videos"
        assert warnings[0]["index"] == 1
        assert warnings[0]["gain_db"] > 20
        assert "near-silent" in warnings[0]["message"]

    def test_per_shot_gain_is_emitted_as_a_log_event(self):
        """#214: neither shot's applied gain reached the caller at all."""
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [audio_video(4, 0.5), audio_video(4, 0.05)], match_levels="rms"
            )
        finally:
            deactivate_context(token)

        logs = [e for e in events if e["event"] == "log"]
        assert len(logs) == 2
        assert all("gain" in log["message"] for log in logs)
        assert {log["index"] for log in logs} == {0, 1}

    def test_one_rate_emits_no_resample_warning(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([audio_video(4, 0.5), audio_video(4, 0.5)])
        finally:
            deactivate_context(token)

        assert [e for e in events if e.get("kind") == "sample_rate_mismatch"] == []


class TestJoinedAudioFitsTheFrameGrid:
    """#435: a joined track was only ever as long as its inputs measured,
    with nothing reconciling it against the frame count - so an input
    already short of its own frame grid (an ltx2/keyframes clip, in the
    reported repro) carried its shortfall into the join, and a further join
    built on that output compounded it. See #428 for the same remedy on
    pair_audio's single-track case."""

    def test_a_short_input_is_padded_to_the_frame_grid(self, caplog):
        from dw.task_domains import frames_to_samples

        short = AudioVideo(
            frames(4), numpy.full((2, 70), 0.5, dtype=numpy.float32), 100
        )

        result = concat_videos([short, audio_video(4, 0.5)], fps=4)

        expected = frames_to_samples(8, 4, 100)
        assert result.audio.shape[1] == expected
        assert "joined_audio_padded_to_frames" in caplog.text or "padded" in caplog.text

    def test_the_shot_map_lands_exactly_on_the_frame_grid_after_padding(self):
        from dw.task_domains import frames_to_samples

        short = AudioVideo(
            frames(4), numpy.full((2, 90), 0.5, dtype=numpy.float32), 100
        )

        result = concat_videos([short, audio_video(4, 0.5)], fps=4)

        expected = frames_to_samples(8, 4, 100)
        assert result.shots[-1]["start_sample"] + result.shots[-1]["num_samples"] == (
            expected
        )

    def test_padding_is_emitted_as_a_warning_event(self):
        from dw.events import RunContext, activate_context, deactivate_context

        short = AudioVideo(
            frames(4), numpy.full((2, 70), 0.5, dtype=numpy.float32), 100
        )

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([short, audio_video(4, 0.5)], fps=4)
        finally:
            deactivate_context(token)

        warnings = [
            e for e in events if e.get("kind") == "joined_audio_padded_to_frames"
        ]
        assert len(warnings) == 1
        assert warnings[0]["command"] == "concat_videos"
        assert warnings[0]["pad_samples"] == 30

    def test_a_sub_frame_pad_is_logged_not_warned(self):
        """#454: a pad under one frame is rounding between the rate and the
        grid, and warned on every stock assemble-and-score run."""
        from dw.events import RunContext, activate_context, deactivate_context

        short = AudioVideo(
            frames(4), numpy.full((2, 90), 0.5, dtype=numpy.float32), 100
        )

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            result = concat_videos([short, audio_video(4, 0.5)], fps=4)
        finally:
            deactivate_context(token)

        assert result.audio.shape[1] == 200
        assert [e for e in events if e["event"] == "warning"] == []
        assert any(e["event"] == "log" and e.get("pad_samples") == 10 for e in events)

    def test_a_track_already_on_the_grid_draws_no_warning(self, caplog):
        result = concat_videos([audio_video(4, 0.5), audio_video(4, 0.5)], fps=4)

        assert "padded" not in caplog.text
        assert "trimmed" not in caplog.text
        assert result.audio.shape[1] == 200

    def test_no_fps_leaves_the_track_alone(self):
        short = AudioVideo(
            frames(4), numpy.full((2, 90), 0.5, dtype=numpy.float32), 100
        )

        result = concat_videos([short, audio_video(4, 0.5)], crossfade_ms=0)

        assert result.audio.shape[1] == 90 + 100


class TestPerInputAudioConforming:
    """#562: only the aggregate joined track was reconciled against the
    frame grid, at the very end (see TestJoinedAudioFitsTheFrameGrid) - so a
    middle input's own shortfall against its own frame grid shifted every
    seam after it before that final catch-up, small enough per seam to miss
    analyze_sync_drift's single-seam threshold but compounding across
    however many joins came after it."""

    def test_a_middle_inputs_own_shortfall_lands_the_next_seam_on_grid(self):
        from dw.task_domains import frames_to_samples

        short = AudioVideo(
            frames(4), numpy.full((2, 70), 0.5, dtype=numpy.float32), 100
        )

        result = concat_videos([audio_video(4, 0.5), short, audio_video(4, 0.5)], fps=4)

        third_shot = result.shots[-1]
        assert third_shot["start_sample"] == frames_to_samples(8, 4, 100)

    def test_a_middle_inputs_shortfall_is_still_warned(self):
        from dw.events import RunContext, activate_context, deactivate_context

        short = AudioVideo(
            frames(4), numpy.full((2, 70), 0.5, dtype=numpy.float32), 100
        )

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([audio_video(4, 0.5), short, audio_video(4, 0.5)], fps=4)
        finally:
            deactivate_context(token)

        warnings = [
            e for e in events if e.get("kind") == "joined_audio_padded_to_frames"
        ]
        assert len(warnings) == 1
        assert warnings[0]["pad_samples"] == 30

    def test_an_over_length_input_warns_and_is_left_unaligned(self):
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.task_domains import frames_to_samples

        long = AudioVideo(
            frames(4), numpy.full((2, 130), 0.5, dtype=numpy.float32), 100
        )

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            result = concat_videos([audio_video(4, 0.5), long], fps=4)
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e.get("kind") == "audio_frame_drift"]
        assert len(warnings) == 1
        assert warnings[0]["video"] == "video 2"
        assert warnings[0]["drift_samples"] == 30
        # #378: an overrun is measured, never trimmed
        assert result.audio.shape[1] == 100 + 130
        assert result.shots[-1]["num_samples"] == frames_to_samples(4, 4, 100) + 30

    def test_a_sub_frame_overrun_draws_no_warning(self):
        from dw.events import RunContext, activate_context, deactivate_context

        barely_long = AudioVideo(
            frames(4), numpy.full((2, 105), 0.5, dtype=numpy.float32), 100
        )

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([audio_video(4, 0.5), barely_long], fps=4)
        finally:
            deactivate_context(token)

        assert [e for e in events if e.get("kind") == "audio_frame_drift"] == []


class TestFrameRateTravelsWithTheJoin:
    """result.fps defaults to 8, so a 24 fps cut that says nothing there
    used to be written three times slow against audio of the right length -
    see issue #84."""

    def test_the_tasks_fps_is_carried_to_the_result(self):
        result = concat_videos([frames(4), frames(4)], fps=24)

        assert result.fps == 24

    def test_an_input_videos_rate_is_carried_when_the_task_is_told_nothing(self):
        first = AudioVideo(frames(4), None, None, fps=30)

        result = concat_videos([first, frames(4)])

        assert result.fps == 30

    def test_the_tasks_own_fps_wins_over_its_inputs(self):
        first = AudioVideo(frames(4), None, None, fps=30)

        result = concat_videos([first, frames(4)], fps=24)

        assert result.fps == 24

    def test_nothing_is_carried_when_nothing_knows(self):
        assert concat_videos([frames(4), frames(4)]).fps is None


class TestBleedWithOneInput:
    """A bleed needs a seam between inputs; one input has none, and the
    request must not vanish silently (#565)."""

    def _warnings(self, videos, **kwargs):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(videos, **kwargs)
        finally:
            deactivate_context(token)
        return [e for e in events if e["event"] == "warning"]

    def test_one_input_with_a_bleed_warns(self):
        warnings = self._warnings([audio_video(4, 0.5)], audio_bleed_ms=100)
        assert [w["kind"] for w in warnings] == ["bleed_no_seam"]
        assert "audio_bleed_ms" in warnings[0]["message"]

    def test_one_input_without_a_bleed_is_quiet(self):
        assert self._warnings([audio_video(4, 0.5)]) == []

    def test_two_inputs_with_a_bleed_do_not_get_the_warning(self):
        warnings = self._warnings(
            [audio_video(8, 0.5), audio_video(8, 0.5)], audio_bleed_ms=100
        )
        assert "bleed_no_seam" not in [w.get("kind") for w in warnings]


class TestBleedTrace:
    """#566: a bleed that applied leaves a log line naming its seams."""

    def test_each_bled_seam_is_logged_with_what_it_joins(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos(
                [audio_video(8, 0.5), audio_video(8, 0.5), audio_video(8, 0.5)],
                audio_bleed_ms=200,
                audio_bleed_gain_db=-6,
                fps=4,
            )
        finally:
            deactivate_context(token)

        logs = [e for e in events if e.get("command") == "audio_bleed"]
        assert [e["seam"] for e in logs] == [1, 2]
        assert all(e["gain_db"] == -6 and e["bleed_ms"] == 200 for e in logs)
        assert "seam 1 (" in logs[0]["message"] and "-6 dB" in logs[0]["message"]

    def test_the_tonal_warning_names_its_seam(self):
        from dw.events import RunContext, activate_context, deactivate_context

        rate = 8000
        tone = numpy.sin(2 * numpy.pi * 200 * numpy.arange(2 * rate) / rate)
        first = AudioVideo(frames(8), numpy.tile(tone, (2, 1)).astype("float32"), rate)
        second = AudioVideo(frames(8), numpy.zeros((2, 2 * rate), numpy.float32), rate)
        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            concat_videos([first, second], audio_bleed_ms=500, fps=4)
        finally:
            deactivate_context(token)

        warnings = [e for e in events if e.get("kind") == "bleed_tonal_material"]
        assert warnings and warnings[0]["seam"] == 1
        assert "seam 1 (" in warnings[0]["message"]


def test_fps_overriding_an_input_rate_warns():
    """#673: concat_videos(fps=24) re-timed an 8 fps input without a word."""
    from dw.events import RunContext, activate_context, deactivate_context

    messages = []
    token = activate_context(
        RunContext(
            on_event=lambda e: (
                messages.append(e["message"]) if e["event"] == "warning" else None
            )
        )
    )
    try:
        slow = AudioVideo(frames(4), None, None, fps=8)
        same = AudioVideo(frames(4), None, None, fps=24)
        concat_videos([slow, same], fps=24)
    finally:
        deactivate_context(token)
    assert len(messages) == 1
    assert "8 fps" in messages[0] and "24" in messages[0]


class TestContinuousJoins:
    """#1169: a repaired chain segment is spliced back between its neighbours.
    Those joins continue the take rather than cut it, so they must not be
    recorded hard_cut - analyze_seams skips seam_frame_jump at a hard cut."""

    def test_default_joins_are_hard_cuts(self):
        result = concat_videos([audio_video(4, 0.1), audio_video(4, 0.2)], fps=4)
        assert result.shots[1]["hard_cut"] is True

    def test_continuous_joins_record_no_hard_cut(self):
        result = concat_videos(
            [audio_video(4, 0.1), audio_video(4, 0.2), audio_video(4, 0.3)],
            fps=4,
            continuous_joins=True,
        )
        assert [shot.get("hard_cut") for shot in result.shots] == [None] * 3
        assert all("seam_fade_ms" not in shot for shot in result.shots)

    def test_continuous_joins_keep_the_default_declick(self):
        result = concat_videos(
            [
                audio_video(4, 0.1, sample_rate=8000),
                audio_video(4, 0.2, sample_rate=8000),
            ],
            fps=4,
            continuous_joins=True,
        )
        # The few-ms declick, so the seam does not click - and no
        # seam_fade_ms recorded, so seam_hole still measures the seam
        assert result.audio[0, 7999] < 0.1
        assert result.audio[0, 8000] < 0.2
        assert numpy.allclose(result.audio[:, :7900], 0.1)
        assert numpy.allclose(result.audio[:, 8100:], 0.2)
        assert "seam_fade_ms" not in result.shots[1]

    def test_continuous_joins_take_a_zero_fade_as_a_butt_join(self):
        result = concat_videos(
            [audio_video(4, 0.1), audio_video(4, 0.2)],
            fps=4,
            continuous_joins=True,
            seam_fade_ms=0,
        )
        assert numpy.allclose(result.audio[:, :100], 0.1)
        assert numpy.allclose(result.audio[:, 100:], 0.2)

    def test_an_inner_join_keeps_its_own_seams_continuous(self):
        inner = concat_videos(
            [audio_video(4, 0.1), audio_video(4, 0.2)], fps=4, continuous_joins=True
        )
        outer = concat_videos(
            [inner, audio_video(4, 0.3)], fps=4, continuous_joins=True
        )
        assert len(outer.shots) == 3
        assert not any(shot.get("hard_cut") for shot in outer.shots)

    def test_the_seams_are_measured_by_analyze_seams(self):
        from dw.tasks.assess import analyze_seams

        result = concat_videos(
            [audio_video(4, 0.1), audio_video(4, 0.2)], fps=4, continuous_joins=True
        )
        answer = analyze_seams(result)
        assert answer["seams"][0]["hard_cut"] is False

    @pytest.mark.parametrize("extra", [{"seam_fade_ms": 50}, {"audio_bleed_ms": 300}])
    def test_a_cut_device_is_refused(self, extra):
        with pytest.raises(ValueError, match="continuous_joins"):
            concat_videos(
                [audio_video(4, 0.1), audio_video(4, 0.2)],
                fps=4,
                continuous_joins=True,
                **extra,
            )

    def test_the_fade_refusal_names_the_declick(self):
        # Continuous joins declick by default; the refusal must not say they
        # join with no fade
        with pytest.raises(ValueError, match="declick") as raised:
            concat_videos(
                [audio_video(4, 0.1), audio_video(4, 0.2)],
                fps=4,
                continuous_joins=True,
                seam_fade_ms=50,
            )
        assert "no fade" not in str(raised.value)

    def test_a_non_boolean_is_refused(self):
        with pytest.raises(ValueError, match="continuous_joins"):
            concat_videos(
                [audio_video(4, 0.1), audio_video(4, 0.2)], continuous_joins="yes"
            )


def test_a_lufs_spread_warning_leaves_out_a_shot_matched_by_rms():
    """A shot too short for LUFS is matched by rms to a dBFS target: its
    level is not set beside the others' LUFS, and the remedy names the
    argument the lufs mode takes (0.21.0 review)."""
    from dw.events import RunContext, activate_context, deactivate_context
    from dw.tasks.joins import match_levels

    rate = 32000

    def tone(seconds, amplitude=0.1):
        t = numpy.arange(int(rate * seconds)) / rate
        wave = (amplitude * numpy.sin(2 * numpy.pi * 440 * t)).astype(numpy.float32)
        return numpy.stack([wave, wave])

    peaky = tone(3.0)
    peaky[:, ::8000] = 0.99

    def spreads(shots):
        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            match_levels(shots, "lufs", sample_rate=rate, target_lufs=-16)
        finally:
            deactivate_context(token)
        return [e for e in events if e.get("kind") == "match_levels_spread"]

    (event,) = spreads([tone(3.0), tone(0.3), peaky])
    assert "match_levels_lufs" in event["message"]
    assert "match_levels_dbfs" not in event["message"]
    assert event["unit"] == "LUFS"
    # the short shot's -20 dBFS alone makes no spread among LUFS shots
    assert spreads([tone(3.0), tone(0.3), tone(3.0)]) == []
