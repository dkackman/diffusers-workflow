"""Numeric domains on task arguments, refused before a run rather than
interpreted during one.

`slice_audio(num_frames=-10)` used to reach Python's slice semantics and
return the track minus its last ten frames, reported succeeded with no
warnings (#139); `resample_audio(target_sample_rate=0)` fell through to the
44100 Hz save default and re-headered the samples unresampled, 38% off in
duration (#140). Both are now refused twice over: statically by
validate_workflow for a literal, and by the command itself for a value that
arrived from a variable or an earlier step.
"""

import json

import numpy
import pytest

from dw.task_domains import (
    TASK_ARGUMENT_DOMAINS,
    AT_LEAST_ONE,
    CHANNEL_LEVEL,
    SEED,
    CLOSED_UNIT,
    FINITE,
    NON_NEGATIVE,
    NON_POSITIVE,
    POSITIVE,
    UNIT,
    as_number,
    slice_region,
    task_argument_errors,
)
from dw.dsp import resample_waveform
from dw.tasks.audio_slice import slice_audio
from dw.tasks.audio_utils import resample_audio
from dw.workflow import Workflow


def tone(seconds=1.0, sample_rate=32000):
    return numpy.zeros((1, int(seconds * sample_rate)), dtype=numpy.float32)


def task_step(command, arguments, name="step"):
    return {
        "name": name,
        "task": {"command": command, "arguments": arguments},
        "result": {"content_type": "audio/wav"},
    }


def errors_for(command, arguments):
    definition = {"id": "domains", "steps": [task_step(command, arguments)]}
    return task_argument_errors(definition)


class TestTheRegistryNamesRealArguments:
    """A domain declared against an argument that no longer exists checks
    nothing, silently - so every entry is pinned to the signature the
    dispatch actually forwards into."""

    def test_every_command_is_a_task_command(self):
        from dw.introspection import describe_task

        for command in TASK_ARGUMENT_DOMAINS:
            assert describe_task(command)["name"] == command

    def test_every_argument_is_a_parameter_of_its_command(self):
        from dw.introspection import describe_task

        for command, domains in TASK_ARGUMENT_DOMAINS.items():
            parameters = {p["name"] for p in describe_task(command)["parameters"]}
            assert set(domains) <= parameters, command

    def test_every_domain_is_one_of_the_declared_kinds(self):
        for domains in TASK_ARGUMENT_DOMAINS.values():
            assert set(domains.values()) <= {
                POSITIVE,
                NON_NEGATIVE,
                NON_POSITIVE,
                CLOSED_UNIT,
                UNIT,
                AT_LEAST_ONE,
                CHANNEL_LEVEL,
                SEED,
                FINITE,
            }


class TestAsNumber:
    def test_a_number_supplied_as_a_string_is_read(self):
        # A variable declared null carries no type, so a value given for it on
        # the command line arrives as a string
        assert as_number("-10") == -10.0

    def test_a_reference_is_left_to_another_pass(self):
        assert as_number("variable:num_frames") is None
        assert as_number("previous_result:shot") is None

    def test_a_bool_is_not_a_number(self):
        assert as_number(True) is None

    def test_a_fraction_is(self):
        from fractions import Fraction

        assert as_number(Fraction(24000, 1001)) == pytest.approx(23.976, abs=1e-3)


class TestTheStaticPass:
    def test_a_negative_frame_count_is_refused_at_its_path(self):
        errors = errors_for(
            "slice_audio",
            {"audio": "asset:bed.wav", "start_frame": 0, "num_frames": -10, "fps": 24},
        )
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.num_frames"
        assert "num_frames" in errors[0]["message"]

    def test_a_zero_target_rate_is_refused(self):
        errors = errors_for(
            "resample_audio", {"audio": "asset:bed.wav", "target_sample_rate": 0}
        )
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.target_sample_rate"

    def test_a_positive_target_lufs_is_refused(self):
        errors = errors_for(
            "normalize_audio", {"audio": "asset:bed.wav", "target_lufs": 3.0}
        )
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.target_lufs"

    @pytest.mark.parametrize("name", ["shadows", "temperature"])
    def test_a_non_numeric_string_is_refused_as_not_a_number(self, name):
        errors = errors_for("grade", {"media": "asset:a.png", name: "abc"})
        assert len(errors) == 1
        assert errors[0]["path"] == f"steps[0].task.arguments.{name}"
        assert "to be a number" in errors[0]["message"]

    def test_a_numeric_string_and_a_reference_are_still_left_alone(self):
        assert errors_for("grade", {"media": "asset:a.png", "shadows": "0.5"}) == []
        assert (
            errors_for("grade", {"media": "asset:a.png", "shadows": "variable:s"}) == []
        )

    def test_an_out_of_range_temperature_is_refused(self):
        errors = errors_for("grade", {"media": "asset:a.png", "temperature": 5.0})
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.temperature"
        assert "-1.0 and 1.0" in errors[0]["message"]

    def test_an_out_of_range_tint_is_refused(self):
        errors = errors_for("grade", {"media": "asset:a.png", "tint": -1.5})
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.tint"

    def test_the_unit_domain_accepts_its_ends_and_refuses_outside_them(self):
        from dw.task_domains import in_domain

        assert in_domain(0, UNIT) and in_domain(1, UNIT)
        assert not in_domain(-0.1, UNIT) and not in_domain(1.1, UNIT)
        for value in (0, 1, 0.5):
            assert errors_for("grade", {"media": "asset:a.png", "fade": value}) == []
        for value in (-0.1, 1.1):
            errors = errors_for("grade", {"media": "asset:a.png", "fade": value})
            assert [e["path"] for e in errors] == ["steps[0].task.arguments.fade"]
            assert "between 0.0 and 1.0" in errors[0]["message"]

    def test_select_index_has_no_domain_its_range_is_select_errors(self):
        # One owner for the index's range: select_index_problem, which names
        # both ends when the candidate count is known (#639)
        errors = errors_for(
            "select",
            {"candidates": ["a"], "scores": [1], "rule": "index", "index": -1},
        )
        assert errors == []

    def test_a_boundary_temperature_is_fine(self):
        assert errors_for("grade", {"media": "asset:a.png", "temperature": 1.0}) == []

    def test_a_zero_offset_is_fine(self):
        assert (
            errors_for(
                "slice_audio",
                {"audio": "a.wav", "start_frame": 0, "num_frames": 24, "fps": 24},
            )
            == []
        )

    def test_a_hard_cut_is_fine(self):
        # trim_frames 0 and crossfade_ms 0 are both ordinary requests
        assert (
            errors_for(
                "concat_videos",
                {"videos": [], "trim_frames": 0, "crossfade_ms": 0},
            )
            == []
        )

    def test_a_referenced_value_is_not_this_passs_business(self):
        assert (
            errors_for(
                "slice_audio",
                {
                    "audio": "a.wav",
                    "num_frames": "variable:frames",
                    "fps": "item:fps",
                },
            )
            == []
        )

    def test_analyze_phrases_declares_its_ranges(self):
        from dw.task_domains import TASK_ARGUMENT_DOMAINS

        assert dict(TASK_ARGUMENT_DOMAINS["analyze_phrases"]) == {
            "min_gap_seconds": "non_negative",
            "min_phrase_seconds": "positive",
            "floor_db": "non_positive",
            "sample_rate": "positive",
        }
        errors = errors_for(
            "analyze_phrases",
            {"audio": "a.wav", "min_gap_seconds": -1, "min_phrase_seconds": 0},
        )
        assert {e["path"].rsplit(".", 1)[-1] for e in errors} == {
            "min_gap_seconds",
            "min_phrase_seconds",
        }

    def test_an_untouched_command_is_left_alone(self):
        assert errors_for("compose_text", {"parts": ["a"]}) == []

    def test_every_bad_argument_is_reported_not_just_the_first(self):
        errors = errors_for(
            "slice_audio",
            {"audio": "a.wav", "start_frame": -1, "num_frames": -1, "fps": 0},
        )
        assert {e["path"].rsplit(".", 1)[-1] for e in errors} == {
            "start_frame",
            "num_frames",
            "fps",
        }


class TestSliceLeadFrames:
    """#627: lead_frames is extra audio before the cut, frame form only."""

    FRAMES = {"audio": "asset:bed.wav", "num_frames": 24, "fps": 24}

    def test_a_lead_reaching_before_the_head_is_refused_statically(self):
        errors = errors_for(
            "slice_audio", {**self.FRAMES, "start_frame": 6, "lead_frames": 12}
        )
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.lead_frames"]
        assert "start_frame" in errors[0]["message"]

    def test_a_lead_with_no_start_is_refused_statically(self):
        errors = errors_for("slice_audio", {**self.FRAMES, "lead_frames": 1})
        assert len(errors) == 1

    def test_a_lead_with_the_seconds_form_is_refused_statically(self):
        errors = errors_for(
            "slice_audio",
            {"audio": "asset:bed.wav", "start_seconds": 1, "lead_frames": 2},
        )
        assert len(errors) == 1
        assert "start_seconds" in errors[0]["message"]

    def test_a_lead_inside_the_track_is_accepted(self):
        assert (
            errors_for(
                "slice_audio", {**self.FRAMES, "start_frame": 48, "lead_frames": 12}
            )
            == []
        )

    def test_a_reference_is_unknown_and_says_nothing(self):
        assert (
            errors_for(
                "slice_audio",
                {**self.FRAMES, "start_frame": "variable:s", "lead_frames": 12},
            )
            == []
        )

    def test_a_fractional_lead_is_refused(self):
        errors = errors_for("slice_audio", {**self.FRAMES, "lead_frames": 1.5})
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.lead_frames"]

    def test_the_run_refuses_a_negative_start(self):
        with pytest.raises(ValueError, match="start_frame.*lead_frames"):
            slice_audio(
                tone(),
                start_frame=6,
                lead_frames=12,
                num_frames=24,
                fps=24,
                sample_rate=32000,
            )

    def test_the_run_refuses_a_lead_with_seconds(self):
        with pytest.raises(ValueError, match="lead_frames"):
            slice_audio(
                tone(),
                start_seconds=0.5,
                duration_seconds=0.25,
                lead_frames=2,
                sample_rate=32000,
            )

    def test_the_run_starts_the_slice_lead_frames_earlier(self):
        rate = 24000
        ramp = numpy.arange(rate * 4, dtype=numpy.float32).reshape(1, -1)
        track = slice_audio(
            ramp,
            start_frame=48,
            lead_frames=12,
            num_frames=24,
            fps=24,
            sample_rate=rate,
        )
        expected = ramp[:, 36 * 1000 : 60 * 1000]
        assert track.audio.shape == (1, 24 * 1000)
        assert numpy.array_equal(numpy.asarray(track.audio), expected)

    def test_slice_region_starts_at_start_minus_lead(self):
        lead = slice_region(
            24000, start_frame=48, lead_frames=12, num_frames=24, fps=24
        )
        assert lead == (36000, 24000)
        assert slice_region(24000, start_frame=48, num_frames=24, fps=24) == (
            48000,
            24000,
        )

    def test_start_in_seconds_with_length_in_frames_is_that_long(self):
        """#990: num_frames was dropped and the slice ran to the track's end"""
        track = slice_audio(
            numpy.zeros((1, 100 * 1000), dtype="float32") + 0.1,
            start_seconds=42.5,
            num_frames=124,
            fps=24,
            sample_rate=1000,
        )
        assert track.audio.shape == (1, 5167)
        assert slice_region(1000, start_seconds=42.5, num_frames=124, fps=24) == (
            42500,
            5167,
        )


class TestTheOriginOfARefusedValue:
    """A refusal names what the caller set, not only the inner argument it
    fed (#1719, and a for_each entry's field, #2227)."""

    def _origin(self, offsets, for_each="variable:layers"):
        from dw.for_each import expand_for_each

        written = {
            "variables": {"layers": [{"at": -0.5}], "late": -0.5},
            "steps": [
                {
                    "name": "placed",
                    "for_each": for_each,
                    "task": {
                        "command": "mix_audio",
                        "arguments": {"tracks": ["a.wav", "b.wav"], "offsets": offsets},
                    },
                }
            ],
        }
        substituted = json.loads(
            json.dumps(written)
            .replace('"variable:layers"', '[{"at": -0.5}]')
            .replace('"variable:late"', "-0.5")
        )
        sources = []
        expanded = expand_for_each(substituted, sources)
        (error,) = task_argument_errors(expanded, sources, written=written)
        assert error["path"] == "steps[0].task.arguments.offsets[1]"
        assert "in member 'placed@0'" in error["message"]
        return error["message"].partition("in member 'placed@0'")[2]

    @pytest.mark.parametrize("read", ["item:at", {"item": "at", "default": 0.0}])
    def test_an_entry_field_and_the_list_variable_are_named(self, read):
        assert self._origin([0.0, read]) == (
            " (set by field 'at' of each entry in variable 'layers')."
        )

    def test_a_literal_list_is_named_as_the_steps_own(self):
        assert self._origin([0.0, "item:at"], for_each=[{"at": -0.5}]) == (
            " (set by field 'at' of each entry in the step's for_each list)."
        )

    def test_a_variable_inside_a_list_argument_is_named(self):
        assert self._origin([0.0, "variable:late"]) == " (set by variable 'late')."

    def test_a_literal_names_nothing(self):
        assert self._origin([0.0, -0.5]) == "."


class TestThroughValidateWorkflow:
    def _workflow(self, arguments):
        return Workflow(
            {
                "id": "domains",
                "steps": [task_step("slice_audio", arguments)],
            },
            "outputs",
            None,
        )

    def test_a_run_that_would_slice_backwards_never_starts(self):
        errors = self._workflow(
            {"audio": "asset:bed.wav", "start_frame": 0, "num_frames": -10, "fps": 24}
        ).validation_errors()
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.num_frames"]

    def test_a_good_slice_validates(self):
        assert (
            self._workflow(
                {
                    "audio": "asset:bed.wav",
                    "start_frame": 0,
                    "num_frames": 24,
                    "fps": 24,
                }
            ).validation_errors()
            == []
        )

    def test_a_bad_value_supplied_as_an_argument_is_caught(self):
        # The static pass runs on the substituted definition, so a caller's
        # argument is checked as it will run
        workflow = Workflow(
            {
                "id": "domains",
                "variables": {"frames": 24},
                "steps": [
                    task_step(
                        "slice_audio",
                        {
                            "audio": "asset:bed.wav",
                            "start_frame": 0,
                            "num_frames": "variable:frames",
                            "fps": 24,
                        },
                    )
                ],
            },
            "outputs",
            None,
        )
        assert workflow.validation_errors() == []
        errors = workflow.validation_errors({"frames": -10})
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.num_frames"]


class TestAtRunTime:
    """The static pass cannot see a computed value, so the command refuses
    too - and refuses with the same words."""

    def test_slice_audio_refuses_a_negative_count(self):
        with pytest.raises(ValueError, match="num_frames"):
            slice_audio(
                tone(), start_frame=0, num_frames=-10, fps=24, sample_rate=32000
            )

    def test_slice_audio_refuses_a_zero_length(self):
        with pytest.raises(ValueError, match="num_frames"):
            slice_audio(tone(), start_frame=0, num_frames=0, fps=24, sample_rate=32000)

    def test_slice_audio_refuses_a_negative_start(self):
        with pytest.raises(ValueError, match="start_seconds"):
            slice_audio(
                tone(), start_seconds=-1, duration_seconds=0.5, sample_rate=32000
            )

    def test_slice_audio_still_slices(self):
        track = slice_audio(
            tone(), start_frame=0, num_frames=24, fps=24, sample_rate=32000
        )
        assert track.audio.shape == (1, 32000)
        assert track.sample_rate == 32000

    def test_resample_audio_refuses_a_zero_rate(self):
        with pytest.raises(ValueError, match="target_sample_rate"):
            resample_audio(tone(), 0, sample_rate=32000)

    def test_resample_audio_refuses_a_negative_rate(self):
        with pytest.raises(ValueError, match="target_sample_rate"):
            resample_audio(tone(), -44100, sample_rate=32000)

    def test_resample_audio_still_resamples(self):
        track = resample_audio(tone(), 16000, sample_rate=32000)
        assert track.audio.shape == (1, 16000)
        assert track.sample_rate == 16000

    def test_a_rate_given_as_a_string_is_read(self):
        track = resample_audio(tone(), "16000", sample_rate=32000)
        assert track.sample_rate == 16000

    def test_resample_waveform_refuses_a_rate_that_is_not_one(self):
        # The conversion the chained-video code reaches directly, without the
        # task's argument handling
        with pytest.raises(ValueError, match="above zero"):
            resample_waveform(tone(), 32000, 0)
        with pytest.raises(ValueError, match="above zero"):
            resample_waveform(tone(), 0, 32000)

    def test_a_track_is_never_relabelled_at_a_rate_it_is_not_at(self):
        from dw.tasks.audio_utils import as_track

        with pytest.raises(ValueError, match="not a rate"):
            as_track(tone(), 0, "slice_audio")


class TestTheDomainIsVisibleOverTheApi:
    """`get_task` reported 'annotation: null' and no domain, so an agent
    composing a call had nothing to read - which is how the negative frame
    count got written in the first place."""

    def test_get_task_reports_the_domain_beside_the_parameter(self):
        from dw.introspection import describe_task

        parameters = {p["name"]: p for p in describe_task("slice_audio")["parameters"]}
        assert parameters["num_frames"]["domain"] == POSITIVE
        assert parameters["start_frame"]["domain"] == NON_NEGATIVE

    def test_an_unconstrained_parameter_carries_no_domain_key(self):
        from dw.introspection import describe_task

        parameters = {p["name"]: p for p in describe_task("slice_audio")["parameters"]}
        assert "domain" not in parameters["audio"]

    def test_get_task_reports_the_range_in_words_beside_the_domain(self):
        from dw.introspection import describe_task

        parameters = {p["name"]: p for p in describe_task("grade")["parameters"]}
        assert parameters["fade"]["domain"] == UNIT
        assert parameters["fade"]["range"] == "between 0.0 and 1.0"
        assert parameters["tint"]["range"] == "between -1.0 and 1.0"
        parameters = {p["name"]: p for p in describe_task("slice_audio")["parameters"]}
        assert parameters["num_frames"]["range"] == "above zero"
        assert "range" not in parameters["audio"]


class TestFaceTrackGrid:
    """crop_face_track's frame grid is the workflow's to declare (#775)."""

    def test_the_default_multiple_keeps_todays_message(self):
        from dw.task_problems import face_track_problems

        assert face_track_problems(crop_size=500) == [
            (
                "crop_size",
                "crop_face_track needs 'crop_size' as a multiple of 32, got 500 - "
                "the crops feed a video model whose frame size moves in steps of 32",
            )
        ]

    @pytest.mark.parametrize("multiple", [32.0, "32"])
    def test_a_whole_multiple_prints_without_a_fraction(self, multiple):
        from dw.task_problems import face_track_problems

        [(_, message)] = face_track_problems(crop_size=48, multiple=multiple)
        assert "multiple of 32," in message and "steps of 32" in message

    def test_a_declared_multiple_replaces_the_default(self):
        from dw.task_problems import face_track_problems

        assert face_track_problems(crop_size=48, multiple=16) == []
        assert face_track_problems(crop_size=48) != []

    def test_remainder_must_be_below_modulus(self):
        from dw.task_problems import face_track_problems

        [(name, message)] = face_track_problems(modulus=4, remainder=4)
        assert name == "remainder"
        assert message == "crop_face_track needs 'remainder' (4) below 'modulus' (4)"
        assert face_track_problems(modulus=16, remainder=0) == []

    def test_what_the_domain_check_owns_is_skipped(self):
        from dw.task_problems import face_track_problems

        assert face_track_problems(modulus=0, remainder=3) == []
        assert face_track_problems(modulus=8, remainder=-1) == []
        assert face_track_problems(crop_size=48, multiple=0) == []


def test_transcript_problem_lives_in_task_problems_and_names_plan_cuts():
    from dw.task_problems import transcript_problem

    assert transcript_problem({"chunks": []}) is None
    assert transcript_problem("plain").startswith(
        "plan_cuts needs a timestamped transcript - {text, chunks: "
    )
    assert transcript_problem({"text": "x"}).startswith(
        "plan_cuts's 'transcript' has no 'chunks' list"
    )
    assert transcript_problem(3).endswith("not int")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("value", ["abc", "", "inf", "nan"])
def test_a_whole_number_argument_refusal_says_a_whole_number_for(value):
    from dw.task_domains import domain_violation, POSITIVE

    _, message = domain_violation("window_video", "num_frames", value, POSITIVE, True)
    assert "needs a whole number for 'num_frames'" in message
