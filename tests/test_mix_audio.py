"""Tests for dw.tasks.audio_utils.mix_audio - layering tracks rather than joining them."""

import numpy
import pytest

from dw.events import RunContext, activate_context, deactivate_context
from dw.tasks.audio_utils import mix_audio


def _tone(samples, level, channels=2):
    return numpy.full((channels, samples), level, dtype=numpy.float32)


def _samples(track):
    """The (samples, channels) waveform mix_audio's AudioTrack carries."""
    return numpy.asarray(track.audio).T


class TestMixAudio:
    def test_tracks_are_summed(self):
        mixed = _samples(
            mix_audio([_tone(100, 0.2), _tone(100, 0.3)], sample_rate=44100)
        )
        assert mixed.shape == (100, 2)
        assert mixed[0, 0] == pytest.approx(0.5)

    def test_gains_are_plain_multipliers(self):
        mixed = _samples(
            mix_audio(
                [_tone(100, 0.4), _tone(100, 0.4)], gains=[1.0, 0.5], sample_rate=44100
            )
        )
        assert mixed[0, 0] == pytest.approx(0.6)

    def test_the_shorter_track_is_padded_with_silence(self):
        mixed = _samples(
            mix_audio([_tone(100, 0.5), _tone(40, 0.25)], sample_rate=44100)
        )
        assert mixed.shape == (100, 2)
        assert mixed[0, 0] == pytest.approx(0.75)
        assert mixed[-1, 0] == pytest.approx(0.5)

    def test_mono_is_tiled_up_to_the_widest_track(self):
        mixed = _samples(
            mix_audio(
                [_tone(50, 0.5, channels=1), _tone(50, 0.25, channels=2)],
                sample_rate=44100,
            )
        )
        assert mixed.shape == (50, 2)
        assert mixed[0, 0] == pytest.approx(0.75)
        assert mixed[0, 1] == pytest.approx(0.75)

    def test_the_sum_is_not_rescaled(self):
        mixed = _samples(mix_audio([_tone(10, 0.8), _tone(10, 0.8)], sample_rate=44100))
        assert mixed.max() == pytest.approx(1.6)

    def test_an_empty_list_is_refused(self):
        with pytest.raises(ValueError, match="non-empty"):
            mix_audio([], sample_rate=44100)

    def test_a_gain_per_track_is_required(self):
        with pytest.raises(ValueError, match="one gain per track"):
            mix_audio([_tone(10, 0.1), _tone(10, 0.1)], gains=[1.0], sample_rate=44100)

    def test_a_raw_waveform_needs_a_sample_rate(self):
        with pytest.raises(ValueError, match="sample_rate"):
            mix_audio([_tone(10, 0.1)])

    def test_a_negative_gain_is_refused(self):
        # #292: a negative gain is a phase inversion times a boost, not a
        # dB figure - it used to reach the mix silently
        with pytest.raises(ValueError, match=r"gains\[1\]"):
            mix_audio(
                [_tone(10, 0.1), _tone(10, 0.1)], gains=[1.0, -12], sample_rate=44100
            )

    def events_of(self, call, event_type):
        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            call()
        finally:
            deactivate_context(token)
        return [e for e in events if e.get("event") == event_type]

    def test_a_gain_that_looks_like_db_warns_it_is_not(self):
        warnings = [
            e
            for e in self.events_of(
                lambda: mix_audio(
                    [_tone(10, 0.1), _tone(10, 0.1)],
                    gains=[1.0, 12],
                    sample_rate=44100,
                ),
                "warning",
            )
            if e.get("kind") == "mix_audio_gain_not_db"
        ]
        assert len(warnings) == 1
        assert "decibels" in warnings[0]["message"]
        assert warnings[0]["gains"] == [1.0, 12]

    def test_a_modest_boost_does_not_warn(self):
        # #306: templates/assemble-and-score and templates/dissolve-between-shots
        # both ship a stock world_gain of 1.8 - a deliberate multiplier, not a
        # dB figure typed into the wrong unit
        warnings = [
            e
            for e in self.events_of(
                lambda: mix_audio(
                    [_tone(10, 0.1), _tone(10, 0.1)],
                    gains=[1.0, 1.8],
                    sample_rate=44100,
                ),
                "warning",
            )
            if e.get("kind") == "mix_audio_gain_not_db"
        ]
        assert warnings == []

    def test_a_computed_multiplier_does_not_warn(self):
        # #555: find_loop_bed hands back a non-integer gain (e.g. 10.374) as
        # mix_audio's documented multiplier - a hand-typed dB figure is a
        # round number, so only an integer above the threshold is a likely typo.
        warnings = [
            e
            for e in self.events_of(
                lambda: mix_audio(
                    [_tone(10, 0.1), _tone(10, 0.1)],
                    gains=[1.0, 10.374],
                    sample_rate=44100,
                ),
                "warning",
            )
            if e.get("kind") == "mix_audio_gain_not_db"
        ]
        assert warnings == []

    def test_the_applied_gains_are_logged(self):
        logs = self.events_of(
            lambda: mix_audio(
                [_tone(10, 0.1), _tone(10, 0.2)], gains=[1.0, 0.5], sample_rate=44100
            ),
            "log",
        )
        assert any(e["gains"] == [1.0, 0.5] for e in logs)

    def test_mismatched_rates_are_resampled_not_refused(self):
        # #293: same reasoning as concat_videos (#108) and dissolve_videos
        # (#287) - a rate disagreement among tracks carries no editorial
        # meaning, so it is converted (to the highest rate found) rather
        # than raised, with a warning naming which
        from dw.media_types import AudioVideo

        low = AudioVideo([], _tone(100, 0.2), 32000)
        high = AudioVideo([], _tone(100, 0.3), 44100)

        warnings = [
            e
            for e in self.events_of(lambda: mix_audio([low, high]), "warning")
            if e.get("kind") == "sample_rate_mismatch"
        ]
        assert len(warnings) == 1
        assert warnings[0]["command"] == "mix_audio"
        assert warnings[0]["sample_rate"] == 44100
        assert warnings[0]["sample_rates"] == {"track 1": 32000, "track 2": 44100}

        mixed = mix_audio([low, high])
        assert mixed.sample_rate == 44100


RATE = 48000


def _step_errors(arguments, variables=None):
    """workflow_errors for one mix_audio step with these arguments."""
    from dw.validation import workflow_errors
    from dw.workflow import Workflow

    definition = {
        "id": "mix",
        "variables": variables or {},
        "steps": [
            {"name": "mix", "task": {"command": "mix_audio", "arguments": arguments}}
        ],
    }
    return workflow_errors(Workflow(definition, "outputs", None))


def _events(call, event_type):
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        call()
    finally:
        deactivate_context(token)
    return [e for e in events if e.get("event") == event_type]


def _past_end_warnings(call):
    return [
        e for e in _events(call, "warning") if e.get("kind") == "mix_offset_past_end"
    ]


class TestOffsets:
    """#2055: `offsets` places each track at a start time in seconds."""

    def test_a_track_is_placed_sample_exact_at_its_offset(self):
        base = _tone(3 * RATE, 0.25)
        clip = _tone(RATE // 2, 0.5)
        mixed = _samples(mix_audio([base, clip], offsets=[0, 2.2], sample_rate=RATE))
        start = int(round(2.2 * RATE))
        assert start == 105600
        assert mixed[start - 1, 0] == pytest.approx(0.25)
        assert mixed[start, 0] == pytest.approx(0.75)
        assert mixed[start + RATE // 2 - 1, 0] == pytest.approx(0.75)
        assert mixed[start + RATE // 2, 0] == pytest.approx(0.25)
        assert mixed.shape == (3 * RATE, 2)

    def test_the_gap_before_a_placed_track_is_digital_silence(self):
        mixed = _samples(mix_audio([_tone(100, 0.5)], offsets=[0.5], sample_rate=RATE))
        assert mixed.shape == (RATE // 2 + 100, 2)
        assert not mixed[: RATE // 2].any()
        assert mixed[RATE // 2, 0] == pytest.approx(0.5)

    def test_the_length_is_the_latest_track_end(self):
        tracks = [_tone(RATE, 0.1), _tone(RATE // 4, 0.1), _tone(RATE // 2, 0.1)]
        mixed = _samples(mix_audio(tracks, offsets=[0, 0.5, 1.25], sample_rate=RATE))
        assert mixed.shape[0] == max(
            int(round(o * RATE)) + n
            for o, n in ((0, RATE), (0.5, RATE // 4), (1.25, RATE // 2))
        )
        assert mixed.shape[0] == int(1.75 * RATE)

    def test_all_zero_offsets_equal_omitted(self):
        tracks = [_tone(300, 0.5), _tone(120, 0.25)]
        placed = _samples(mix_audio(tracks, offsets=[0, 0], sample_rate=RATE))
        plain = _samples(mix_audio(tracks, sample_rate=RATE))
        numpy.testing.assert_array_equal(placed, plain)

    def test_offsets_apply_after_a_resample(self):
        # The 32 kHz track is resampled up to 48 kHz first; its offset is
        # counted at the mix's rate, so it keeps its seconds
        from dw.media_types import AudioVideo

        base = AudioVideo([], _tone(RATE, 0.25), RATE)
        clip = AudioVideo([], _tone(16000, 0.5), 32000)
        mixed = mix_audio([base, clip], offsets=[0, 0.25])
        assert mixed.sample_rate == RATE
        waveform = _samples(mixed)
        start = int(round(0.25 * RATE))
        assert waveform[start - 1, 0] == pytest.approx(0.25)
        assert waveform[start + 100, 0] == pytest.approx(0.75, abs=0.02)

    def test_a_negative_offset_is_refused_at_run(self):
        with pytest.raises(ValueError, match=r"offsets\[1\]"):
            mix_audio(
                [_tone(10, 0.1), _tone(10, 0.1)], offsets=[0, -1], sample_rate=RATE
            )

    def test_a_negative_offset_is_refused_at_validate(self):
        errors = _step_errors(
            {"audios": ["asset:a.wav", "asset:b.wav"], "offsets": [0, -1]}
        )
        assert any(
            e["path"] == "steps[0].task.arguments.offsets[1]"
            and "offsets[1]" in e["message"]
            for e in errors
        ), errors

    @pytest.mark.parametrize(
        "name, value, noun",
        [("offsets", [0], "offset"), ("gains", [1.0], "gain")],
    )
    def test_a_short_literal_list_is_refused_at_validate(self, name, value, noun):
        errors = _step_errors({"audios": ["asset:a.wav", "asset:b.wav"], name: value})
        assert any(
            e["path"] == f"steps[0].task.arguments.{name}"
            and f"one {noun} per track - got 1 for 2 tracks" in e["message"]
            for e in errors
        ), errors

    @pytest.mark.parametrize("name, noun", [("offsets", "offset"), ("gains", "gain")])
    def test_a_list_from_a_variable_is_refused_at_run(self, name, noun):
        # Validation cannot count a list it has no value for (an `audios`
        # from gather:, a variable set only at run): the task counts it again
        from dw.task_domains import task_argument_errors

        unknown = {
            "id": "mix",
            "steps": [
                {
                    "name": "mix",
                    "task": {
                        "command": "mix_audio",
                        "arguments": {"audios": "gather:lines", name: [1.0]},
                    },
                }
            ],
        }
        assert task_argument_errors(unknown) == []
        with pytest.raises(
            ValueError, match=f"one {noun} per track - got 1 for 2 tracks"
        ):
            mix_audio(
                [_tone(10, 0.1), _tone(10, 0.1)], sample_rate=RATE, **{name: [1.0]}
            )

    def test_a_list_from_a_known_variable_is_refused_at_validate_too(self):
        errors = _step_errors(
            {"audios": ["asset:a.wav", "asset:b.wav"], "offsets": "variable:offs"},
            variables={"offs": [0]},
        )
        assert any(
            "one offset per track" in e["message"] and "variable 'offs'" in e["message"]
            for e in errors
        ), errors

    def test_matching_lists_pass_validate(self):
        errors = _step_errors(
            {
                "audios": ["asset:a.wav", "asset:b.wav"],
                "gains": [1.0, 0.5],
                "offsets": [0, 2.2],
            }
        )
        assert not [e for e in errors if "per track" in e["message"]], errors

    def test_a_track_running_past_the_base_warns(self):
        warnings = _past_end_warnings(
            lambda: mix_audio(
                [_tone(3 * RATE, 0.1), _tone(RATE // 2, 0.1)],
                offsets=[0, 2.8],
                sample_rate=RATE,
            )
        )
        assert len(warnings) == 1
        warning = warnings[0]
        assert warning["tracks"] == [
            {"track": 1, "offset": 2.8, "past_seconds": pytest.approx(0.3)}
        ]
        assert warning["seconds"] == pytest.approx(3.3)
        assert "track 1" in warning["message"]
        assert "2.8 s" in warning["message"]
        assert "0.30 s past the end" in warning["message"]

    @pytest.mark.parametrize(
        "offsets",
        [
            [1.0, 1.0],  # no track starts at 0
            [0, 0],  # nothing placed
            [0, 2.2],  # ends inside the base
            [0, 2.502],  # within the few-ms tolerance
        ],
    )
    def test_no_overrun_warning(self, offsets):
        assert (
            _past_end_warnings(
                lambda: mix_audio(
                    [_tone(3 * RATE, 0.1), _tone(RATE // 2, 0.1)],
                    offsets=offsets,
                    sample_rate=RATE,
                )
            )
            == []
        )

    def test_the_log_is_unchanged_without_offsets(self):
        logs = _events(
            lambda: mix_audio(
                [_tone(RATE, 0.1), _tone(RATE // 2, 0.2)],
                gains=[1.0, 0.5],
                sample_rate=RATE,
            ),
            "log",
        )
        mix = [e for e in logs if e.get("command") == "mix_audio"]
        assert len(mix) == 1
        assert mix[0]["message"] == (
            "mix_audio: 2 tracks, gains [1.0, 0.5], track seconds [1.0, 0.5] - "
            "shorter tracks are padded with silence to 1.00 s"
        )
        assert "offsets" not in mix[0]

    def test_the_log_reports_the_applied_offsets(self):
        logs = _events(
            lambda: mix_audio(
                [_tone(3 * RATE, 0.1), _tone(RATE // 2, 0.2)],
                offsets=[0, 2.2],
                sample_rate=RATE,
            ),
            "log",
        )
        mix = [e for e in logs if e.get("command") == "mix_audio"]
        assert mix[0]["offsets"] == [0.0, 2.2]
        assert "offsets [0.0, 2.2]" in mix[0]["message"]

    def test_get_task_lists_offsets(self):
        from dw.introspection import describe_task

        described = describe_task("mix_audio")
        assert "offsets" in str(described)
