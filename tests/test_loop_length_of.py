"""loop_audio's `length_of` (#1973, stage 2 of #1966): a bed looped to the
length of another track's audio - an audio file, a video's soundtrack, or a
result - converted to the bed's rate, and refused beside another length or on
media with no audio, at validation and at run time alike."""

import numpy
import pytest
import torch

from dw.events import RunContext, activate_context, deactivate_context
from dw.task_domains import task_argument_errors
from dw.tasks.audio_utils import loop_audio
from dw.tasks.bed_length import length_problems

BED_RATE = 8000


def tone(seconds=0.5, rate=BED_RATE):
    return numpy.full((1, int(seconds * rate)), 0.1, dtype=numpy.float32)


def write_audio(path, seconds, rate):
    import soundfile

    soundfile.write(
        str(path), numpy.full(int(seconds * rate), 0.1, dtype=numpy.float32), rate
    )
    return str(path)


def write_video(path, seconds=2, fps=4, rate=16000, audio=True):
    from diffusers.utils.export_utils import encode_video
    from PIL import Image

    frames = [Image.new("RGB", (16, 16), (i, 0, 0)) for i in range(seconds * fps)]
    track = torch.full((2, seconds * rate), 0.25) if audio else None
    encode_video(
        frames,
        fps=fps,
        output_path=str(path),
        audio=track,
        audio_sample_rate=rate if audio else None,
    )
    return str(path)


def run(**kwargs):
    """loop_audio's samples (channels x samples) and the events it emitted."""
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        bed = loop_audio(tone(), sample_rate=BED_RATE, crossfade_ms=10, **kwargs)
    finally:
        deactivate_context(token)
    return numpy.asarray(bed.audio), bed.sample_rate, events


class TestLengthOf:
    def test_the_bed_takes_an_audio_files_length(self, tmp_path):
        clip = write_audio(tmp_path / "clip.wav", 3.0, BED_RATE)
        bed, rate, _ = run(length_of=clip)
        assert rate == BED_RATE
        assert bed.shape[-1] == 3 * BED_RATE

    def test_a_clip_at_another_rate_is_converted_to_the_beds(self, tmp_path):
        # 2.5 s at 22050 Hz is 2.5 s at 8000 Hz, not 55125 samples
        clip = write_audio(tmp_path / "clip.wav", 2.5, 22050)
        bed, rate, _ = run(length_of=clip)
        assert rate == BED_RATE
        assert bed.shape[-1] == int(2.5 * BED_RATE)

    def test_the_bed_takes_a_videos_soundtrack_length(self, tmp_path):
        clip = write_video(tmp_path / "clip.mp4", seconds=2, rate=16000)
        bed, _, _ = run(length_of=clip)
        # the encoder may pad the soundtrack by a codec frame; within 1/8 s
        assert abs(bed.shape[-1] - 2 * BED_RATE) < BED_RATE // 8

    def test_a_result_object_is_measured_by_its_audio(self):
        from dw.media_types import AudioTrack

        clip = AudioTrack(numpy.zeros((1, 48000), dtype=numpy.float32), 24000)
        bed, _, _ = run(length_of=clip)
        assert bed.shape[-1] == 2 * BED_RATE

    def test_the_log_says_where_the_length_came_from(self, tmp_path):
        clip = write_audio(tmp_path / "clip.wav", 1.0, BED_RATE)
        _, _, events = run(length_of=clip)
        logs = [e for e in events if e.get("length_from")]
        assert logs, events
        assert "length_of" in logs[-1]["length_from"]
        assert "clip.wav" in logs[-1]["length_from"]
        assert "length_of" in logs[-1]["message"]

    def test_duration_seconds_still_says_where_it_came_from(self):
        bed, _, events = run(duration_seconds=1.0)
        assert bed.shape[-1] == BED_RATE
        assert any(e.get("length_from") == "duration_seconds" for e in events)


class TestLengthOfName:
    """#1973's bounce: a `previous_result:` reached the log as "the result it
    names". The log names the reference as the step wrote it."""

    def test_a_previous_result_is_named_by_its_reference(self):
        from dw.media_types import AudioTrack
        from dw.tasks.bed_length import length_of_name

        track = AudioTrack(numpy.zeros((1, 10), dtype=numpy.float32), 8000)
        assert length_of_name("previous_result:short", track) == (
            "previous_result:short"
        )

    def test_a_variable_names_itself_and_the_location_it_held(self):
        from dw.tasks.bed_length import length_of_name

        assert length_of_name("variable:clip", "asset:shot.mp4") == (
            "variable:clip (asset:shot.mp4)"
        )
        assert length_of_name("asset:shot.mp4", "asset:shot.mp4") == "asset:shot.mp4"
        assert length_of_name(None, "asset:shot.mp4") == "asset:shot.mp4"

    def test_a_workflow_logs_the_previous_result_it_measured(self, tmp_path):
        from dw.step_cache import step_cache
        from dw.workflow import Workflow

        source = write_audio(tmp_path / "tone.wav", 0.5, BED_RATE)
        short = write_audio(tmp_path / "short.wav", 2.0, 16000)
        definition = {
            "id": "length_of_result",
            "steps": [
                {
                    "name": "short",
                    "task": {
                        "command": "slice_audio",
                        "arguments": {
                            "audio": short,
                            "start_seconds": 0.0,
                            "duration_seconds": 2.0,
                        },
                    },
                },
                {
                    "name": "bed",
                    "task": {
                        "command": "loop_audio",
                        "arguments": {
                            "audio": source,
                            "length_of": "previous_result:short",
                        },
                    },
                },
            ],
        }
        events = []
        token = activate_context(RunContext(on_event=events.append))
        step_cache.clear()
        try:
            Workflow(definition, str(tmp_path / "out"), "inline").run({})
        finally:
            deactivate_context(token)
        logs = [e for e in events if e.get("length_from")]
        assert logs, events
        assert logs[-1]["length_from"].startswith(
            "length_of previous_result:short (2.00 s at 16000 Hz)"
        )
        assert "previous_result:short" in logs[-1]["message"]
        assert logs[-1]["output_samples"] == 2 * BED_RATE

    def test_length_of_name_is_not_a_workflow_argument(self):
        from dw.introspection import describe_task

        names = [p["name"] for p in describe_task("loop_audio")["parameters"]]
        assert "length_of" in names
        assert "length_of_name" not in names


class TestRefusals:
    def test_media_with_no_audio_is_refused_naming_length_of(self, tmp_path):
        clip = write_video(tmp_path / "mute.mp4", audio=False)
        with pytest.raises(ValueError) as caught:
            run(length_of=clip)
        assert "length_of" in str(caught.value)

    @pytest.mark.parametrize(
        "lengths",
        [
            {"duration_seconds": 2.0},
            {"target_frames": 48, "fps": 24},
            {"duration_seconds": 2.0, "target_frames": 48, "fps": 24},
        ],
    )
    def test_length_of_beside_another_length_is_refused(self, tmp_path, lengths):
        clip = write_audio(tmp_path / "clip.wav", 1.0, BED_RATE)
        with pytest.raises(ValueError) as caught:
            run(length_of=clip, **lengths)
        message = str(caught.value)
        assert "length_of" in message and "not several" in message

    def test_a_refused_step_loads_nothing(self):
        # the problem is found before length_of is opened: a missing file
        # is not what the caller is told
        with pytest.raises(ValueError, match="not several"):
            run(length_of="/no/such/file.wav", duration_seconds=1.0)

    def test_no_length_at_all_names_length_of(self):
        with pytest.raises(ValueError, match="length_of"):
            run()

    @pytest.mark.parametrize(
        "lengths",
        [
            {"duration_seconds": 2.0},
            {"target_frames": 48, "fps": 24},
        ],
    )
    def test_refused_at_validation_with_the_same_words(self, lengths):
        arguments = {
            "audio": "asset:tone.wav",
            "length_of": "asset:clip.mp4",
            **lengths,
        }
        definition = {
            "id": "bed",
            "steps": [
                {
                    "name": "bed",
                    "task": {"command": "loop_audio", "arguments": arguments},
                }
            ],
        }
        errors = task_argument_errors(definition)
        expected = length_problems(arguments)
        assert expected
        assert any(
            e["path"] == "steps[0].task.arguments.length_of"
            and expected[0][1] in e["message"]
            for e in errors
        ), errors

    def test_one_length_passes_validation(self):
        definition = {
            "id": "bed",
            "steps": [
                {
                    "name": "bed",
                    "task": {
                        "command": "loop_audio",
                        "arguments": {
                            "audio": "asset:tone.wav",
                            "length_of": "asset:clip.mp4",
                        },
                    },
                }
            ],
        }
        assert task_argument_errors(definition) == []


class TestMuteRegionTemplate:
    """The real path (#1973 2b): the `mute-region` template run end to end on
    a clip with a steady tone, through Workflow.run and every task in it."""

    TEMPLATE = "workflows/templates/mute-region.json"
    RATE = 16000

    def _clip(self, tmp_path):
        from diffusers.utils.export_utils import encode_video
        from PIL import Image

        fps, seconds = 8, 2
        t = numpy.arange(seconds * self.RATE) / self.RATE
        tone = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * 440 * t)] * 2)
        frames = [Image.new("RGB", (16, 16), (i * 10, 0, 0)) for i in range(16)]
        path = str(tmp_path / "clip.mp4")
        encode_video(
            frames,
            fps=fps,
            output_path=path,
            audio=torch.tensor(tone, dtype=torch.float32),
            audio_sample_rate=self.RATE,
        )
        return path

    def _run(self, tmp_path, **arguments):
        import json

        from dw.step_cache import step_cache
        from dw.tasks.audio_utils import load_audio
        from dw.workflow import Workflow

        clip = self._clip(tmp_path)
        with open(self.TEMPLATE) as handle:
            definition = json.load(handle)
        step_cache.clear()
        workflow = Workflow(definition, str(tmp_path / "out"), self.TEMPLATE)
        workflow.run(
            {
                "clip": clip,
                "regions": [{"start_seconds": 0.75, "duration_seconds": 0.5}],
                **arguments,
            }
        )
        final = [e for e in workflow.manifest if e["step"] == "final"][0]
        assert final["subfolder"] == "final"
        assert all(not e["files"] for e in workflow.manifest if e["step"] != "final")
        source, _ = load_audio(clip)
        audio, rate = load_audio(final["files"][0])
        return numpy.asarray(source), numpy.asarray(audio), rate

    def _rms(self, audio, rate, start, end):
        part = audio[..., int(start * rate) : int(end * rate)]
        return float(numpy.sqrt(numpy.mean(part**2)))

    def test_the_defaults_are_the_plans(self):
        import json

        with open(self.TEMPLATE) as handle:
            variables = json.load(handle)["variables"]
        assert variables["regions"] == [{"start_seconds": 0.0, "duration_seconds": 1.0}]
        assert variables["gain_db"] == -120
        assert variables["ramp_ms"] == 30
        assert variables["bed_start_seconds"] == 0.0
        assert variables["bed_seconds"] == 1.0
        assert variables["bed_gain"] == 0

    def test_bed_gain_zero_mutes_the_region_and_keeps_the_rest(self, tmp_path):
        source, audio, rate = self._run(tmp_path)
        # the clip keeps its own length: the bed is looped to it, not past it
        assert abs(audio.shape[-1] - source.shape[-1]) < rate // 20
        assert self._rms(audio, rate, 0.85, 1.15) < 1e-3
        assert self._rms(audio, rate, 0.2, 0.6) > 0.1
        assert self._rms(audio, rate, 1.4, 1.8) > 0.1

    def test_a_bed_fills_the_muted_region(self, tmp_path):
        source, audio, rate = self._run(tmp_path, bed_gain=1.0, bed_seconds=0.5)
        assert abs(audio.shape[-1] - source.shape[-1]) < rate // 20
        # the bed runs under the whole shot, so the muted stretch carries it
        assert self._rms(audio, rate, 0.85, 1.15) > 0.05
