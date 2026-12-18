"""`loop_audio`'s `rms_dbfs` and assemble-and-score's external bed (#1967).

A bed's own level depends on where it came from - room tone sliced from the
cut sits near -60 dBFS, a generated one 7-25 dB hotter - so `rms_dbfs` names
the level the looped bed lands on, read the way find_loop_bed reads it (RMS
over 50 ms bins). The template passes `bed_dbfs` to it and takes an external
bed through `bed_audio`, which skips the cut slice.
"""

import json
from pathlib import Path

import numpy
import pytest

from dw import dsp
from dw.events import RunContext, activate_context, deactivate_context
from dw.task_domains import task_argument_errors
from dw.tasks.audio_utils import loop_audio, mix_audio, resample_audio

RATE = 48000
ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "workflows" / "templates" / "assemble-and-score.json"


def noise(seconds, dbfs, channels=1, seed=3):
    """Gaussian room tone at roughly `dbfs` RMS."""
    rng = numpy.random.default_rng(seed)
    count = int(round(seconds * RATE))
    data = rng.standard_normal((channels, count))
    data *= 10.0 ** (dbfs / 20.0) / numpy.sqrt(numpy.mean(numpy.square(data)))
    return data.astype(numpy.float32)


def events_of(call):
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        result = call()
    finally:
        deactivate_context(token)
    return result, events


def warnings_of(events, kind):
    return [e for e in events if e.get("event") == "warning" and e.get("kind") == kind]


def level(track):
    return dsp.binned_rms_dbfs(numpy.asarray(track.audio), track.sample_rate)


class TestRmsDbfs:
    @pytest.mark.parametrize("source_dbfs", [-35.0, -80.0])
    def test_a_hot_and_a_quiet_source_land_on_the_target(self, source_dbfs):
        source = noise(2.0, source_dbfs)
        bed, events = events_of(
            lambda: loop_audio(
                source, duration_seconds=7.0, sample_rate=RATE, rms_dbfs=-60
            )
        )
        assert abs(level(bed) - -60.0) <= 0.5, level(bed)
        assert [e for e in events if e.get("event") == "warning"] == []

    def test_a_correlated_source_still_lands_on_the_target(self):
        # a sine's crossfades add level a source reading would miss
        t = numpy.arange(RATE) / RATE
        source = (0.3 * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
        bed = loop_audio(
            source[None, :], duration_seconds=3.0, sample_rate=RATE, rms_dbfs=-50
        )
        assert abs(level(bed) - -50.0) <= 0.5, level(bed)

    def test_the_reading_is_find_loop_bed_s(self):
        from dw.tasks.loop_bed import BIN_SECONDS, PEAKS_PER_BIN

        assert BIN_SECONDS == dsp.LEVEL_BIN_SECONDS
        assert PEAKS_PER_BIN == dsp.LEVEL_BIN_MIN_SAMPLES

    def test_unset_is_byte_identical(self):
        source = noise(2.0, -40.0, channels=2)
        plain = loop_audio(source, duration_seconds=5.0, sample_rate=RATE)
        unset = loop_audio(
            source, duration_seconds=5.0, sample_rate=RATE, rms_dbfs=None
        )
        assert (
            numpy.asarray(plain.audio).tobytes() == numpy.asarray(unset.audio).tobytes()
        )
        assert numpy.asarray(plain.audio).dtype == numpy.asarray(unset.audio).dtype

    def test_a_gain_past_the_peak_ceiling_is_held_and_warned(self):
        source = noise(2.0, -20.0)
        bed, events = events_of(
            lambda: loop_audio(
                source, duration_seconds=4.0, sample_rate=RATE, rms_dbfs=0
            )
        )
        peak = dsp.level_dbfs(numpy.asarray(bed.audio), "peak")
        assert peak <= -1.0 + 0.01, peak
        (warning,) = warnings_of(events, "bed_level_capped")
        assert warning["rms_dbfs"] == 0
        assert abs(warning["reached_dbfs"] - level(bed)) <= 0.1, warning
        assert level(bed) < 0.0

    def test_a_silent_source_is_returned_unchanged_with_a_warning(self):
        silent = numpy.zeros((1, RATE), dtype=numpy.float32)
        bed, events = events_of(
            lambda: loop_audio(
                silent, duration_seconds=3.0, sample_rate=RATE, rms_dbfs=-60
            )
        )
        assert not numpy.any(numpy.asarray(bed.audio))
        assert numpy.asarray(bed.audio).shape == (1, 3 * RATE)
        assert len(warnings_of(events, "bed_silent")) == 1

    def test_a_positive_value_is_refused_at_run_time(self):
        with pytest.raises(ValueError, match="rms_dbfs"):
            loop_audio(
                noise(1.0, -40.0), duration_seconds=2.0, sample_rate=RATE, rms_dbfs=3
            )

    def test_a_positive_value_is_refused_at_validate_time(self):
        workflow = {
            "steps": [
                {
                    "name": "bed",
                    "task": {
                        "command": "loop_audio",
                        "arguments": {
                            "audio": "asset:room.wav",
                            "duration_seconds": 5,
                            "rms_dbfs": 3,
                        },
                    },
                }
            ]
        }
        (error,) = task_argument_errors(workflow)
        assert error["path"] == "steps[0].task.arguments.rms_dbfs", error

    def test_a_template_bed_dbfs_above_zero_names_the_variable(self, tmp_path):
        from dw.validation import workflow_errors
        from dw.workflow import workflow_from_file

        workflow = workflow_from_file(str(TEMPLATE), str(tmp_path))
        errors = workflow_errors(workflow, {"bed_dbfs": 6})
        bed = [e for e in errors if "rms_dbfs" in e["path"]]
        assert bed, errors
        assert "bed_dbfs" in bed[0]["message"], bed


def load_template():
    with open(TEMPLATE) as f:
        return json.load(f)


class TestTemplateExternalBed:
    def test_variables(self):
        variables = load_template()["variables"]
        assert variables["bed_audio"] == "previous_result:bed_slice"
        assert variables["bed_dbfs"] is None
        assert variables["bed_gain"] == 0.0

    def test_wiring(self):
        steps = {s["name"]: s for s in load_template()["steps"]}
        assert steps["bed_resampled"]["task"]["arguments"]["audio"] == (
            "variable:bed_audio"
        )
        assert steps["bed"]["task"]["arguments"]["rms_dbfs"] == "variable:bed_dbfs"

    def test_the_description_names_the_external_bed(self):
        description = load_template()["description"]
        for word in ("bed_audio", "bed_dbfs", "text-to-sound-effect"):
            assert word in description, word

    def test_an_external_bed_elides_the_cut_slice(self, tmp_path):
        from dw.elision import elide_definition
        from dw.workflow import workflow_from_file

        workflow = workflow_from_file(str(TEMPLATE), str(tmp_path))
        definition = workflow.workflow_definition
        default = elide_definition(workflow.expanded_definition({}), definition)
        assert default == []
        for reference in ("asset:room_tone.wav", "output:job/room_tone.wav"):
            elided = elide_definition(
                workflow.expanded_definition({"bed_audio": reference}), definition
            )
            assert [e["step"] for e in elided] == ["bed_slice"], elided

    def test_a_mono_bed_under_a_stereo_score(self):
        """The template's chain from the resample on: a hot mono generated
        bed levelled to -60 and mixed under a stereo score and world."""
        generated = noise(2.0, -30.0, channels=1)
        score = noise(5.0, -20.0, channels=2, seed=5)
        world = noise(5.0, -40.0, channels=2, seed=6)
        resampled = resample_audio(generated, RATE, sample_rate=RATE)
        bed = loop_audio(resampled, target_frames=120, fps=24, rms_dbfs=-60)
        assert numpy.asarray(bed.audio).shape[0] == 1
        assert abs(level(bed) - -60.0) <= 0.5
        mixed = mix_audio([score, world, bed], gains=[1.0, 1.0, 1.0], sample_rate=RATE)
        mixed = numpy.asarray(getattr(mixed, "audio", mixed))
        assert mixed.shape == (2, 5 * RATE)
        two = mix_audio([score, world], gains=[1.0, 1.0], sample_rate=RATE)
        two = numpy.asarray(getattr(two, "audio", two))
        # the bed reaches both channels at its level
        for channel in range(2):
            difference = mixed[channel] - two[channel]
            assert abs(dsp.binned_rms_dbfs(difference[None, :], RATE) - -60.0) <= 1.0

    def test_twenty_db_quieter_source_lands_at_the_same_level(self):
        hot = noise(2.0, -30.0)
        quiet = hot * numpy.float32(0.1)
        a = loop_audio(hot, target_frames=120, fps=24, sample_rate=RATE, rms_dbfs=-60)
        b = loop_audio(quiet, target_frames=120, fps=24, sample_rate=RATE, rms_dbfs=-60)
        assert abs(level(a) - level(b)) <= 0.1
