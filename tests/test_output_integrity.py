"""A NaN or Inf output is refused before anything is saved (#2018)."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy
import pytest
import torch
from PIL import Image

from dw.audio_qc import warn_without_headroom
from dw.events import RunContext, activate_context, deactivate_context
from dw.media_types import AudioTrack, AudioVideo
from dw.output_integrity import (
    NonFiniteOutputError,
    describe_dtypes,
    describe_quantization,
    refuse_non_finite,
)
from dw.result import Result
from dw.writers import frames_for_encoding

CONTEXT = {
    "source": "unit",
    "pipeline_dtype": "bfloat16",
    "quantization": "transformer=BitsAndBytesConfig",
    "device": "cpu",
}


def refuse(value, component="image", context=CONTEXT):
    refuse_non_finite(value, component=component, context=context)


def with_bad_values(shape=(2, 4)):
    array = numpy.zeros(shape, dtype=numpy.float32)
    array.flat[0] = numpy.nan
    array.flat[1] = numpy.nan
    array.flat[2] = numpy.inf
    return array


class TestNonFiniteInputs:
    def test_numpy_nan(self):
        with pytest.raises(NonFiniteOutputError):
            refuse(numpy.full((2, 2), numpy.nan, dtype=numpy.float32))

    def test_numpy_inf(self):
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(numpy.array([1.0, -numpy.inf], dtype=numpy.float64))
        assert raised.value.details["inf"] == 1

    def test_torch_cpu_nan(self):
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(torch.tensor([0.0, float("nan")]))
        assert raised.value.details["nan"] == 1

    def test_torch_cpu_half_inf(self):
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(torch.tensor([65504.0, float("inf")], dtype=torch.float16))
        assert raised.value.details["dtype"] == "float16"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_torch_cuda_nan(self):
        tensor = torch.tensor([0.0, float("nan")], device="cuda")
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(tensor, context={})
        assert raised.value.details["device"].startswith("cuda")

    @pytest.mark.skipif(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        reason="needs MPS",
    )
    def test_torch_mps_inf(self):
        tensor = torch.tensor([0.0, float("inf")], device="mps")
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(tensor, context={})
        assert raised.value.details["device"].startswith("mps")

    def test_audio_track(self):
        track = AudioTrack(with_bad_values((1, 8)), 24000)
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(track, component="image")
        assert raised.value.details["component"] == "audio"

    def test_audio_video_frames_nan(self):
        frames = numpy.full((2, 4, 4, 3), numpy.nan, dtype=numpy.float32)
        value = AudioVideo(frames, numpy.zeros((1, 16), dtype=numpy.float32), 16000)
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(value)
        assert raised.value.details["component"] == "video frames"

    def test_audio_video_audio_inf(self):
        frames = numpy.zeros((2, 4, 4, 3), dtype=numpy.float32)
        audio = numpy.zeros((1, 16), dtype=numpy.float32)
        audio[0, 3] = numpy.inf
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(AudioVideo(frames, audio, 16000))
        assert raised.value.details["component"] == "audio"
        assert raised.value.details["inf"] == 1

    def test_one_bad_in_a_batch(self):
        good = numpy.zeros((2, 2), dtype=numpy.float32)
        bad = numpy.full((2, 2), numpy.nan, dtype=numpy.float32)
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse([good, good, bad, good])
        assert raised.value.details["nan"] == 4

    def test_diffusers_output_names_its_field(self):
        from diffusers.pipelines.stable_diffusion import StableDiffusionPipelineOutput

        output = StableDiffusionPipelineOutput(
            images=numpy.full((1, 4, 4, 3), numpy.nan, dtype=numpy.float32),
            nsfw_content_detected=None,
        )
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(output, component="video frames")
        assert raised.value.details["component"] == "image"


class TestMessage:
    def test_every_field_is_named(self):
        array = with_bad_values()
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(array)
        error = raised.value
        message = str(error)
        assert error.details == {
            "component": "image",
            "nan": 2,
            "inf": 1,
            "total": 8,
            "dtype": "float32",
            "source": "unit",
            "pipeline_dtype": "bfloat16",
            "quantization": "transformer=BitsAndBytesConfig",
            "device": "cpu",
        }
        for expected in (
            "image",
            "2 NaN",
            "1 Inf",
            "of 8 values",
            "float32",
            "bfloat16",
            "quantization: transformer=BitsAndBytesConfig",
            "device cpu",
            "from unit",
        ):
            assert expected in message
        assert not message.startswith("Step")

    def test_defaults_without_context(self):
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(with_bad_values(), context={})
        details = raised.value.details
        assert details["pipeline_dtype"] == "n/a"
        assert details["quantization"] == "none"
        assert details["device"] == "cpu"

    def test_tensor_dtype_has_no_torch_prefix(self):
        with pytest.raises(NonFiniteOutputError) as raised:
            refuse(torch.tensor([float("nan")], dtype=torch.bfloat16))
        assert raised.value.details["dtype"] == "bfloat16"


class TestFiniteOutputsPass:
    @pytest.mark.parametrize(
        "value",
        [
            numpy.zeros((3, 3), dtype=numpy.float32),
            numpy.zeros((0,), dtype=numpy.float32),
            torch.zeros(3, 3),
            torch.tensor([1.0, -2.5, 65000.0]),
            torch.zeros(3, dtype=torch.float16),
            numpy.zeros((2, 2), dtype=numpy.uint8),
            numpy.arange(4),
            torch.arange(4),
            torch.zeros(3, dtype=torch.bool),
            True,
            7,
            2.5,
            Image.new("RGB", (4, 4)),
            None,
            "text",
            b"bytes",
            [],
            [Image.new("RGB", (2, 2)), numpy.zeros(2, dtype=numpy.float32)],
            AudioTrack(numpy.zeros((1, 8), dtype=numpy.float32), 16000),
            AudioVideo(
                numpy.zeros((1, 2, 2, 3), dtype=numpy.float32),
                numpy.zeros((1, 8), dtype=numpy.float32),
                16000,
            ),
        ],
    )
    def test_passes(self, value):
        refuse(value)

    def test_uint8_with_extreme_values_passes(self):
        refuse(numpy.full((2, 2), 255, dtype=numpy.uint8))


class DtypedModule(torch.nn.Module):
    """A torch module with a `.dtype`, as diffusers and transformers models have."""

    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype


class TestDescribe:
    def test_quantization_on_a_component(self):
        class BitsAndBytesConfig:
            pass

        definition = {
            "components": {
                "transformer": {
                    "quantization_config": {
                        "configuration": {"config_type": BitsAndBytesConfig}
                    }
                }
            }
        }
        assert describe_quantization(definition) == "transformer=BitsAndBytesConfig"

    def test_quantization_config_type_as_a_string(self):
        definition = {
            "vae": {
                "quantization_config": {
                    "configuration": {"config_type": "diffusers.TorchAoConfig"}
                }
            }
        }
        assert describe_quantization(definition) == "vae=TorchAoConfig"

    def test_quantization_map_under_from_pretrained_arguments(self):
        definition = {
            "from_pretrained_arguments": {
                "quantization_config": {
                    "transformer": {"configuration": {"config_type": "GGUFConfig"}},
                    "text_encoder": {"configuration": {"config_type": "NF4Config"}},
                }
            }
        }
        assert (
            describe_quantization(definition)
            == "transformer=GGUFConfig, text_encoder=NF4Config"
        )

    def test_no_quantization(self):
        assert describe_quantization({"from_pretrained_arguments": {"a": 1}}) == "none"
        assert describe_quantization({}) == "none"

    def test_dtypes_name_the_components_that_differ(self):
        pipeline = SimpleNamespace(
            dtype=torch.bfloat16,
            components={
                "transformer": DtypedModule(torch.bfloat16),
                "vae": DtypedModule(torch.float16),
                "scheduler": object(),
            },
        )
        assert describe_dtypes(pipeline) == "bfloat16 (vae float16)"

    def test_dtypes_when_all_agree(self):
        pipeline = SimpleNamespace(
            dtype=torch.float16,
            components={"vae": DtypedModule(torch.float16)},
        )
        assert describe_dtypes(pipeline) == "float16"

    def test_dtypes_without_a_pipeline_dtype(self):
        assert describe_dtypes(SimpleNamespace()) is None


def capture_events(action):
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        action()
    finally:
        deactivate_context(token)
    return events


class TestEvent:
    def test_non_finite_output_event_carries_the_counts(self):
        def attempt():
            with pytest.raises(NonFiniteOutputError):
                refuse(with_bad_values())

        events = capture_events(attempt)
        warnings = [
            e
            for e in events
            if e.get("event") == "warning" and e.get("kind") == "non_finite_output"
        ]
        assert len(warnings) == 1
        event = warnings[0]
        assert (event["nan"], event["inf"], event["total"]) == (2, 1, 8)
        assert event["component"] == "image"
        assert event["quantization"] == "transformer=BitsAndBytesConfig"
        assert "not finite" in event["message"]

    def test_a_finite_output_emits_nothing(self):
        assert capture_events(lambda: refuse(numpy.zeros(3, dtype=numpy.float32))) == []


def bare_pipeline(output, output_type=None, quantized=False):
    """A dw Pipeline wrapper whose model call returns `output`."""
    from dw.pipeline_processors.pipeline import Pipeline

    step = Pipeline.__new__(Pipeline)
    step.pipeline_definition = {
        "configuration": {},
        "from_pretrained_arguments": {"model_name": "generate"},
    }
    if quantized:
        step.pipeline_definition["from_pretrained_arguments"].update(
            {
                "quantization_config": {
                    "transformer": {"configuration": {"config_type": "GGUFConfig"}}
                }
            }
        )
    step.device = "cpu"
    step.segment_label = None
    step.pipeline = SimpleNamespace(dtype=torch.float16, components={})
    step._execute_pipeline = lambda arguments: output
    return step


class TestPipelinePath:
    def nan_output(self):
        from diffusers.pipelines.stable_diffusion import StableDiffusionPipelineOutput

        return StableDiffusionPipelineOutput(
            images=numpy.full((1, 4, 4, 3), numpy.nan, dtype=numpy.float32),
            nsfw_content_detected=None,
        )

    def test_nan_output_fails_the_call(self):
        step = bare_pipeline(self.nan_output(), quantized=True)
        with pytest.raises(NonFiniteOutputError) as raised:
            step._run_once({"prompt": "p"})
        details = raised.value.details
        assert details["source"] == "generate"
        assert details["pipeline_dtype"] == "float16"
        assert details["quantization"] == "transformer=GGUFConfig"
        assert details["component"] == "image"
        assert not str(raised.value).startswith("Step '")

    def test_finite_output_passes(self):
        from diffusers.pipelines.stable_diffusion import StableDiffusionPipelineOutput

        output = StableDiffusionPipelineOutput(
            images=numpy.zeros((1, 4, 4, 3), dtype=numpy.float32),
            nsfw_content_detected=None,
        )
        assert bare_pipeline(output)._run_once({"prompt": "p"}) is output

    def test_latent_output_type_is_not_checked(self):
        output = SimpleNamespace(images=torch.full((1, 4, 2, 2), float("nan")))
        result = bare_pipeline(output)._run_once(
            {"prompt": "p", "output_type": "latent"}
        )
        assert result is output

    def test_raw_tensor_output_is_not_checked(self):
        latents = torch.full((1, 4, 2, 2), float("nan"))
        result = bare_pipeline(latents)._run_once({"prompt": "p"})
        assert torch.isnan(result).all()


def nan_track():
    audio = numpy.zeros((1, 100), dtype=numpy.float32)
    audio[0, 5] = numpy.nan
    return AudioTrack(audio, 16000)


def audio_result(source, artifact=None):
    result = Result({"content_type": "audio/wav", "file_base_name": "x"})
    result.add_result(artifact if artifact is not None else nan_track())
    result.source = source
    return result


class TestTaskPath:
    def test_save_refuses_and_writes_nothing(self, tmp_path):
        result = audio_result("task 'x'")
        with pytest.raises(NonFiniteOutputError) as raised:
            result.save(str(tmp_path), "base")
        assert os.listdir(tmp_path) == []
        message = str(raised.value)
        assert "audio" in message
        assert "quantization: n/a" in message
        assert "task 'x'" in message
        assert not message.startswith("Step")

    def test_a_pipeline_result_is_not_checked_here(self, tmp_path):
        """A pipeline's output was checked in _run_once; Result leaves it."""
        result = audio_result(None)
        assert result._artifacts_for(result.result_list)
        assert result.source is None

    def test_a_finite_task_result_saves(self, tmp_path):
        track = AudioTrack(numpy.zeros((1, 1600), dtype=numpy.float32), 16000)
        result = audio_result("task 'x'", track)
        assert result.save(str(tmp_path), "base")

    def test_step_marks_a_task_result(self):
        """dw/step.py stamps the source a task's refusal names."""
        import inspect

        from dw import step

        assert "task '{step_action.name}'" in inspect.getsource(step)

    def test_nothing_reaches_the_step_cache(self, tmp_path):
        from dw import workflow_run

        workflow = MagicMock()
        workflow.step_output_dir.return_value = str(tmp_path)
        workflow.step_save_name.return_value = "base"
        loop = SimpleNamespace(workflow_id="wf")
        result = audio_result("task 'x'")
        cache_entry = ({"name": "s"}, 42, True, False)
        with patch.object(workflow_run.step_cache, "put") as put:
            with pytest.raises(NonFiniteOutputError):
                workflow_run.save_step(
                    workflow, loop, 0, {"name": "s"}, MagicMock(), result, cache_entry
                )
        put.assert_not_called()
        assert os.listdir(tmp_path) == []


class TestFramesForEncoding:
    def test_nan_frames_are_refused(self):
        frames = numpy.full((1, 2, 2, 3), 0.5, dtype=numpy.float32)
        frames[0, 0, 0, 0] = numpy.nan
        with pytest.raises(NonFiniteOutputError) as raised:
            frames_for_encoding(frames)
        assert raised.value.details["component"] == "video frames"

    def test_inf_frames_are_refused(self):
        frames = numpy.full((1, 2, 2, 3), numpy.inf, dtype=numpy.float32)
        with pytest.raises(NonFiniteOutputError):
            frames_for_encoding(frames)

    def test_finite_out_of_range_frames_are_untouched(self):
        frames = numpy.full((1, 2, 2, 3), 255.0, dtype=numpy.float32)
        assert frames_for_encoding(frames) is frames

    def test_finite_unit_range_frames_convert(self):
        frames = numpy.full((1, 2, 2, 3), 1.0, dtype=numpy.float32)
        converted = frames_for_encoding(frames)
        assert isinstance(converted, torch.Tensor)
        assert converted.dtype == torch.uint8
        assert converted.max().item() == 255


class TestWarnWithoutHeadroom:
    def test_nan_waveform_is_refused(self):
        wave = numpy.zeros((1, 100), dtype=numpy.float32)
        wave[0, 3] = numpy.nan
        with pytest.raises(NonFiniteOutputError):
            warn_without_headroom(wave, "out.wav")

    def test_inf_waveform_is_refused(self):
        wave = numpy.zeros((1, 100), dtype=numpy.float32)
        wave[0, 3] = -numpy.inf
        with pytest.raises(NonFiniteOutputError) as raised:
            warn_without_headroom(wave, "out.wav")
        assert raised.value.details["inf"] == 1

    def test_nan_in_a_torch_track_is_refused(self):
        with pytest.raises(NonFiniteOutputError):
            warn_without_headroom(torch.tensor([[0.1, float("nan")]]), "out.wav")

    def test_finite_quiet_waveform_returns_none(self):
        wave = numpy.full((1, 100), 0.1, dtype=numpy.float32)
        assert warn_without_headroom(wave, "out.wav", emit=False) is None

    def test_finite_hot_waveform_still_reports_its_peak(self):
        wave = numpy.full((1, 100), 1.0, dtype=numpy.float32)
        peak = warn_without_headroom(wave, "out.wav", emit=False)
        assert peak is not None and peak >= -0.1


class TestAacLongAudio:
    """A 180 s AAC mux whose sample count is not a multiple of the 1024-sample
    AAC frame must come out 180 s long, not short by the unfilled tail."""

    RATE = 48000
    SECONDS = 180

    def test_decoded_audio_duration_matches(self, tmp_path):
        av = pytest.importorskip("av")
        from dw.writers import encode_video

        samples = self.RATE * self.SECONDS + 517
        assert samples % 1024 != 0
        t = numpy.arange(samples) / self.RATE
        tone = (0.1 * numpy.sin(2 * numpy.pi * 440 * t)).astype(numpy.float32)
        audio = torch.from_numpy(numpy.stack([tone, tone]))
        video = torch.zeros((8, 64, 64, 3), dtype=torch.uint8)
        path = str(tmp_path / "long.mp4")

        encode_video(
            video,
            fps=8,
            audio=audio,
            audio_sample_rate=self.RATE,
            output_path=path,
        )

        with av.open(path) as container:
            stream = container.streams.audio[0]
            decoded = 0
            for frame in container.decode(stream):
                decoded += frame.samples
        expected = samples / self.RATE
        seconds = decoded / stream.codec_context.sample_rate
        # One AAC frame of padding either way (1024/48000 = 21 ms) plus the
        # encoder's 1024-sample priming delay that the decoder may emit
        tolerance = 2 * 1024 / self.RATE
        assert abs(seconds - expected) <= tolerance, (seconds, expected)
