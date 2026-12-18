"""gain_audio's `regions` and `ramp_ms` (#1972, stage 1 of #1966): several
stretches muted in one pass, merged where they overlap, with a linear ramp at
each edge - and every refusal named, at validation and at run time alike."""

import numpy
import pytest

from dw.events import RunContext, activate_context, deactivate_context
from dw.task_domains import task_argument_errors
from dw.tasks.audio_utils import gain_audio
from dw.tasks.task import Task
from dw.workflow import Workflow

RATE = 1000


def ones(seconds=1.0):
    return numpy.ones((1, int(seconds * RATE)), dtype=numpy.float32)


def region(start, duration):
    return {"start_seconds": start, "duration_seconds": duration}


def run(*args, **kwargs):
    """gain_audio's samples (1-D) and the events it emitted."""
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        track = gain_audio(*args, sample_rate=RATE, **kwargs)
    finally:
        deactivate_context(token)
    return numpy.asarray(track.audio)[0], events


def kinds(events, event):
    return [e for e in events if e.get("event") == event]


class TestRegions:
    def test_two_regions_are_muted_and_the_rest_keeps_its_level(self):
        gained, _ = run(
            ones(),
            gain_db=-120,
            regions=[region(0.1, 0.2), region(0.6, 0.1)],
        )
        assert numpy.all(numpy.abs(gained[100:300]) < 1e-5)
        assert numpy.all(numpy.abs(gained[600:700]) < 1e-5)
        assert numpy.all(gained[:100] == 1.0)
        assert numpy.all(gained[300:600] == 1.0)
        assert numpy.all(gained[700:] == 1.0)

    def test_overlapping_and_touching_regions_merge_and_log_as_one(self):
        gained, events = run(
            ones(),
            gain_db=-120,
            ramp_ms=20,
            regions=[region(0.1, 0.2), region(0.25, 0.15), region(0.4, 0.1)],
        )
        logs = kinds(events, "log")
        assert len(logs) == 1
        assert len(logs[0]["regions"]) == 1
        assert logs[0]["regions"][0]["start_seconds"] == pytest.approx(0.1)
        assert logs[0]["regions"][0]["duration_seconds"] == pytest.approx(0.4)
        assert logs[0]["regions_asked"] == 3
        assert "3 regions merged into 1" in logs[0]["message"]
        # one ramp down at 0.1 and one up at 0.5 - none at the seams
        assert numpy.all(numpy.abs(gained[120:480]) < 1e-5)

    def test_the_log_names_every_region_and_the_ramp(self):
        _, events = run(
            ones(),
            gain_db=-120,
            ramp_ms=30,
            regions=[region(0.1, 0.2), region(0.6, 0.1)],
        )
        log = kinds(events, "log")[0]
        assert "0.100-0.300 s" in log["message"]
        assert "0.600-0.700 s" in log["message"]
        assert "30 ms ramp" in log["message"]
        assert log["ramp_ms"] == 30
        assert [r["ramp_ms"] for r in log["regions"]] == [
            pytest.approx(30),
            pytest.approx(30),
        ]

    def test_a_region_past_the_end_is_clipped(self):
        gained, _ = run(ones(), gain_db=-120, regions=[region(0.9, 5.0)])
        assert gained.shape == (1000,)
        assert numpy.all(numpy.abs(gained[900:]) < 1e-5)


class TestRamp:
    def test_edges_fade_rather_than_step(self):
        gained, _ = run(ones(), gain_db=-120, ramp_ms=30, regions=[region(0.1, 0.2)])
        down = gained[100:130]
        up = gained[270:300]
        assert numpy.all(numpy.diff(down) < 0)
        assert numpy.all(numpy.diff(up) > 0)
        # no step larger than one ramp increment anywhere
        assert numpy.max(numpy.abs(numpy.diff(gained))) < 0.04
        # the ramp is inside the region: outside it untouched
        assert gained[99] == 1.0 and gained[300] == 1.0
        assert numpy.all(numpy.abs(gained[130:270]) < 1e-5)

    def test_a_ramp_longer_than_half_a_region_is_clamped_and_warned(self):
        gained, events = run(
            ones(), gain_db=-120, ramp_ms=30, regions=[region(0.5, 0.02)]
        )
        warnings = kinds(events, "warning")
        assert [w["kind"] for w in warnings] == ["gain_ramp_clamped"]
        assert "clamped" in warnings[0]["message"]
        assert warnings[0]["regions"][0]["ramp_ms"] == pytest.approx(10)
        # the ramp is 10 samples down and 10 up, reaching near-silence midway
        assert gained[509] < 0.1
        assert gained[499] == 1.0 and gained[520] == 1.0

    def test_no_ramp_means_no_clamp_warning(self):
        _, events = run(ones(), gain_db=-120, regions=[region(0.5, 0.002)])
        assert kinds(events, "warning") == []

    def test_the_single_region_form_takes_a_ramp_too(self):
        gained, _ = run(
            ones(), gain_db=-120, ramp_ms=10, start_seconds=0.2, duration_seconds=0.2
        )
        assert 0 < gained[205] < 1
        assert numpy.all(numpy.abs(gained[210:390]) < 1e-5)

    def test_an_edge_at_the_tracks_end_takes_no_ramp(self):
        # #1975: a region reaching the end stays down to the last sample
        gained, events = run(
            ones(), gain_db=-120, ramp_ms=30, regions=[region(0.7, 0.3)]
        )
        assert numpy.all(numpy.diff(gained[700:730]) < 0)
        assert numpy.all(numpy.abs(gained[730:]) < 1e-5)
        assert kinds(events, "warning") == []
        assert "none at the track's start or end" in kinds(events, "log")[0]["message"]

    def test_an_edge_at_the_tracks_start_takes_no_ramp(self):
        gained, _ = run(ones(), gain_db=-120, ramp_ms=30, regions=[region(0.0, 0.3)])
        assert numpy.all(numpy.abs(gained[:270]) < 1e-5)
        assert numpy.all(numpy.diff(gained[270:300]) > 0)
        assert gained[300] == 1.0

    def test_a_region_past_the_end_takes_no_ramp_there(self):
        gained, _ = run(ones(), gain_db=-120, ramp_ms=30, regions=[region(0.9, 5.0)])
        assert numpy.all(numpy.abs(gained[930:]) < 1e-5)

    def test_one_ramped_edge_clamps_to_the_whole_region(self):
        gained, events = run(
            ones(), gain_db=-120, ramp_ms=30, regions=[region(0.99, 0.01)]
        )
        (warning,) = kinds(events, "warning")
        assert warning["regions"][0]["ramp_ms"] == pytest.approx(10)
        assert numpy.all(numpy.diff(gained[990:]) < 0)

    def test_a_region_over_the_whole_track_takes_no_ramp_or_warning(self):
        gained, events = run(ones(), gain_db=-120, ramp_ms=30, regions=[region(0, 1)])
        assert numpy.all(numpy.abs(gained) < 1e-5)
        assert kinds(events, "warning") == []

    def test_the_whole_track_form_takes_no_ramp(self):
        gained, _ = run(ones(), gain_db=-6.0, ramp_ms=50)
        assert numpy.allclose(gained, 10 ** (-6.0 / 20))


class TestTheOldFormIsUnchanged:
    """`ramp_ms` defaults to 0, so a saved workflow gets the same samples."""

    def _legacy(self, waveform, gain_db, start, end):
        gained = waveform.copy()
        gained[:, start:end] = (gained[:, start:end] * 10 ** (gain_db / 20)).astype(
            waveform.dtype
        )
        return gained[0]

    def test_seconds_form_is_bit_for_bit(self):
        rng = numpy.random.default_rng(1)
        waveform = rng.uniform(-1, 1, (1, 1000)).astype(numpy.float32)
        gained, _ = run(waveform, gain_db=-7.3, start_seconds=0.1, duration_seconds=0.5)
        assert numpy.array_equal(gained, self._legacy(waveform, -7.3, 100, 600))

    def test_one_region_matches_the_seconds_form(self):
        rng = numpy.random.default_rng(2)
        waveform = rng.uniform(-1, 1, (1, 1000)).astype(numpy.float32)
        old, _ = run(waveform, gain_db=-12, start_seconds=0.2, duration_seconds=0.3)
        new, _ = run(waveform, gain_db=-12, regions=[region(0.2, 0.3)])
        assert numpy.array_equal(old, new)


REFUSALS = [
    ({"regions": []}, "empty"),
    ({"regions": [region(0.1, 0.2)], "start_seconds": 0.1}, "start_seconds"),
    ({"regions": [region(-0.1, 0.2)]}, "regions[0].start_seconds"),
    ({"regions": [region(0.1, 0.0)]}, "regions[0].duration_seconds"),
    ({"regions": [region(0.1, -1.0)]}, "regions[0].duration_seconds"),
    ({"regions": [region(0.01 * i, 0.005) for i in range(33)]}, "at most 32"),
    ({"regions": [region(0.1, float("inf"))]}, "finite"),
    (
        {"regions": [region("abc", 0.2)]},
        "needs a number for 'regions[0].start_seconds'",
    ),
    ({"regions": [region(True, 0.2)]}, "regions[0].start_seconds"),
    ({"regions": [region(0.1, None)]}, "regions[0].duration_seconds"),
    ({"regions": [{"start_seconds": 0.1}]}, "duration_seconds"),
    ({"regions": [{"start": 0.1, "duration_seconds": 1}]}, "unknown 'start'"),
    ({"regions": "0.1-0.3"}, "list"),
]


class TestRefusals:
    @pytest.mark.parametrize("value", ["abc", True, float("nan"), [1], "inf"])
    def test_an_entry_number_is_refused_by_the_shared_rule(self, value):
        """The number check is `number_problem`'s, word for word (the map's
        Task argument domains row): one rule at validation and at run time."""
        from dw.task_domains import number_problem

        label = "regions[0].start_seconds"
        expected = number_problem(value, label, "gain_audio")
        assert expected is not None
        with pytest.raises(ValueError) as caught:
            gain_audio(
                ones(), gain_db=-120, sample_rate=RATE, regions=[region(value, 0.2)]
            )
        assert str(caught.value) == expected

    @pytest.mark.parametrize("arguments,named", REFUSALS)
    def test_refused_at_run_time_naming_the_argument(self, arguments, named):
        with pytest.raises(ValueError) as caught:
            gain_audio(ones(), gain_db=-120, sample_rate=RATE, **arguments)
        assert "regions" in str(caught.value)
        assert named in str(caught.value)

    @pytest.mark.parametrize("arguments,named", REFUSALS)
    def test_refused_at_validation_with_the_same_words(self, arguments, named):
        definition = {
            "id": "regions",
            "steps": [
                {
                    "name": "mute",
                    "task": {
                        "command": "gain_audio",
                        "arguments": {
                            "audio": "asset:clip.wav",
                            "gain_db": -120,
                            **arguments,
                        },
                    },
                }
            ],
        }
        errors = task_argument_errors(definition)
        assert errors, arguments
        assert any(
            e["path"] == "steps[0].task.arguments.regions" and named in e["message"]
            for e in errors
        ), errors

    def test_32_regions_are_accepted(self):
        regions = [region(0.02 * i, 0.01) for i in range(32)]
        gained, _ = run(ones(), gain_db=-120, regions=regions)
        assert abs(gained[5]) < 1e-5

    def test_a_negative_ramp_is_refused(self):
        with pytest.raises(ValueError, match="ramp_ms"):
            gain_audio(
                ones(), gain_db=-6, ramp_ms=-5, regions=[region(0, 1)], sample_rate=RATE
            )

    def test_a_reference_in_a_region_waits_for_the_run(self):
        definition = {
            "id": "regions",
            "steps": [
                {
                    "name": "mute",
                    "task": {
                        "command": "gain_audio",
                        "arguments": {
                            "audio": "asset:clip.wav",
                            "gain_db": -120,
                            "regions": [
                                {
                                    "start_seconds": "previous_result:find",
                                    "duration_seconds": 1,
                                }
                            ],
                        },
                    },
                }
            ],
        }
        assert task_argument_errors(definition) == []


class TestThroughAWorkflow:
    """The real path: a task-only workflow whose regions arrive through a
    variable, validated and then run through Task's dispatch."""

    DEFINITION = {
        "id": "mute",
        "variables": {
            "regions": [region(0.1, 0.2)],
            "ramp_ms": 0,
        },
        "steps": [
            {
                "name": "muted",
                "task": {
                    "command": "gain_audio",
                    "arguments": {
                        "audio": "asset:clip.wav",
                        "gain_db": -120,
                        "regions": "variable:regions",
                        "ramp_ms": "variable:ramp_ms",
                    },
                },
                "result": {"content_type": "audio/wav"},
            }
        ],
    }

    def test_a_supplied_regions_list_validates_and_an_empty_one_is_refused(self):
        workflow = Workflow(self.DEFINITION, "outputs", None)
        assert (
            workflow.validation_errors(
                {"regions": [region(0.1, 0.2), region(0.6, 0.1)], "ramp_ms": 30}
            )
            == []
        )
        errors = workflow.validation_errors({"regions": []})
        assert any("regions" in e["message"] for e in errors), errors
        assert any("variable 'regions'" in e["message"] for e in errors), errors

    def test_the_task_dispatch_coerces_and_mutes(self):
        task = Task({"command": "gain_audio", "arguments": {}}, "cpu")
        track = task.run(
            {
                "audio": ones(),
                "gain_db": "-120",
                "regions": [region(0.1, 0.2), region("0.6", "0.1")],
                "ramp_ms": "30",
                "sample_rate": RATE,
            }
        )
        gained = numpy.asarray(track.audio)[0]
        assert numpy.all(numpy.abs(gained[130:270]) < 1e-5)
        assert numpy.all(numpy.abs(gained[630:670]) < 1e-5)
        assert gained[400] == 1.0
