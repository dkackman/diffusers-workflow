"""
Unit tests for result module
Tests result storage, artifact management, and file saving
"""

import av
import pytest
import os
import tempfile
import json
import logging
import types
from dataclasses import dataclass

import numpy
import soundfile
import torch
from PIL import Image
from unittest.mock import patch
from dw.previous_results import get_previous_results
from dw.media_types import AudioVideo
from dw.content_types import guess_extension
from dw.output_extraction import get_artifact_list
from dw import result as result_module
from dw.result import Result
from dw.writers import as_audio_track, normalize_audio
from dw.security import SecurityError
from dw.shots import shot_record
from dw.tasks.video_utils import loop_frames


class TestResult:
    """Test Result class functionality"""

    def test_add_single_result(self):
        result = Result({})
        result.add_result("test_value")
        assert result.result_list == ["test_value"]

    def test_add_list_result(self):
        result = Result({})
        result.add_result(["item1", "item2", "item3"])
        assert result.result_list == ["item1", "item2", "item3"]
        assert result.get_artifacts() == ["item1", "item2", "item3"]

    def test_add_string_strips_quotes(self):
        result = Result({})
        result.add_result('"test_string"  ')
        assert result.result_list == ["test_string"]

    def test_add_selected_unwraps_value_and_records_metadata(self):
        from dw.media_types import Selected

        result = Result({})
        result.add_result(Selected(value="b", position=1, score=0.9))

        assert result.result_list == ["b"]
        assert result.selected == {"position": 1, "score": 0.9}

    def test_get_artifact_properties(self):
        result = Result({})
        result.add_result(
            [
                {"prop1": "value1", "prop2": "data1"},
                {"prop1": "value2", "prop2": "data2"},
            ]
        )

        prop_values = result.get_artifact_properties("prop1")
        assert prop_values == ["value1", "value2"]

    def test_get_artifact_properties_missing_key(self):
        result = Result({})
        result.add_result([{"prop1": "value1"}, {"prop2": "value2"}])  # Missing prop1

        prop_values = result.get_artifact_properties("prop1")
        assert len(prop_values) == 1
        assert prop_values == ["value1"]

    def test_get_artifact_properties_raises_on_string_result_substring_present(self):
        # "prop1" is a substring of the caption - a membership test would wrongly
        # treat that as the property being present and then fail trying to index a
        # string with a non-integer key
        result = Result({})
        result.add_result("a caption mentioning prop1 by name")

        with pytest.raises(ValueError, match="prop1"):
            result.get_artifact_properties("prop1")

    def test_get_artifact_properties_raises_on_string_result_substring_absent(self):
        # Not a substring either - previously this silently produced an empty list
        # instead of surfacing that the referenced step has no such property
        result = Result({})
        result.add_result("a plain caption")

        with pytest.raises(ValueError, match="text"):
            result.get_artifact_properties("text")

    def test_get_artifact_properties_reads_audio_video_attributes(self):
        # How a step hands one half of a video-with-audio artifact to the next -
        # LTX-2's frames into a latent upsampler, its soundtrack into the mux
        from dw.media_types import AudioVideo

        result = Result({})
        result.add_result([AudioVideo(["frame"], "waveform", 24000)])

        assert result.get_artifact_properties("frames") == [["frame"]]
        assert result.get_artifact_properties("audio") == ["waveform"]
        assert result.get_artifact_properties("sample_rate") == [24000]

    def test_get_artifact_properties_keeps_an_attribute_holding_none(self):
        # A pipeline that reported no sample rate carries None, which is the
        # answer - not a missing property
        from dw.media_types import AudioVideo

        result = Result({})
        result.add_result([AudioVideo(["frame"], "waveform", None)])

        assert result.get_artifact_properties("sample_rate") == [None]

    def test_get_artifact_properties_raises_on_a_method(self):
        # 'previous_result:step.index' on a list result names a method, not
        # anything the workflow meant by it
        result = Result({})
        result.add_result([["frame1", "frame2"]])

        with pytest.raises(ValueError, match="index"):
            result.get_artifact_properties("index")

    def test_get_artifact_properties_error_names_the_actual_type(self):
        result = Result({})
        result.add_result("a caption")

        with pytest.raises(ValueError, match="str"):
            result.get_artifact_properties("text")

    def test_save_json_content(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {"content_type": "application/json", "save": True}
            result = Result(result_def)
            result.add_result({"key": "value", "number": 42})

            result.save(temp_dir, "test_output")

            output_file = os.path.join(temp_dir, "test_output-0.json")
            assert os.path.exists(output_file)

            with open(output_file, "r") as f:
                loaded = json.load(f)
                assert loaded == {"key": "value", "number": 42}

    def test_save_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {"content_type": "application/json", "save": False}
            result = Result(result_def)
            result.add_result({"key": "value"})

            result.save(temp_dir, "test_output")

            # Should not create any files
            files = os.listdir(temp_dir)
            assert len(files) == 0

    def test_save_no_content_type(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {"save": True}  # No content_type
            result = Result(result_def)
            result.add_result("test")

            result.save(temp_dir, "test_output")

            # Should not create any files
            files = os.listdir(temp_dir)
            assert len(files) == 0

    def test_save_with_custom_base_name(self):
        """A file_base_name replaces the derived name rather than prefixing
        it - the whole point of setting one is a name the caller can predict
        without reading it back out of the manifest (#100)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {
                "content_type": "application/json",
                "save": True,
                "file_base_name": "ep5-episode",
            }
            result = Result(result_def)
            result.add_result({"data": "test"})

            result.save(temp_dir, "qa-ep5-episode-episode.0")

            output_file = os.path.join(temp_dir, "ep5-episode-0.json")
            assert os.path.exists(output_file)
            assert os.listdir(temp_dir) == ["ep5-episode-0.json"]

    def test_two_steps_sharing_a_base_name_do_not_overwrite_each_other(self):
        """Replacing the derived name drops what made it unique per step, so
        the existing de-duplication is what keeps a second step's file (#100)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            for step in ("a", "b"):
                result = Result(
                    {
                        "content_type": "application/json",
                        "save": True,
                        "file_base_name": "shared",
                    }
                )
                result.add_result({"step": step})
                result.save(temp_dir, f"wf-{step}.0")

            assert sorted(os.listdir(temp_dir)) == ["shared-0-2.json", "shared-0.json"]

    def test_a_traversing_file_base_name_cannot_escape_the_output_directory(self):
        """Every part of a result's file name comes from the workflow - a
        file_base_name carrying '..' would otherwise write outside outputs."""
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = os.path.join(temp_dir, "outputs")
            os.makedirs(outputs)
            result = Result(
                {
                    "content_type": "text/plain",
                    "save": True,
                    "file_base_name": "../escaped-",
                }
            )
            result.add_result("payload")

            with pytest.raises(SecurityError):
                result.save(outputs, "wf-step.0")

            assert os.listdir(temp_dir) == ["outputs"]

    def test_a_traversing_workflow_or_step_name_cannot_escape_either(self):
        """The default base name is '{workflow id}-{step name}.{i}', both of
        them free-form strings from the workflow JSON."""
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = os.path.join(temp_dir, "outputs")
            os.makedirs(outputs)
            result = Result({"content_type": "text/plain", "save": True})
            result.add_result("payload")

            with pytest.raises(SecurityError):
                result.save(outputs, "../escaped-step.0")

            assert os.listdir(temp_dir) == ["outputs"]

    def test_save_creates_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            nested_dir = os.path.join(temp_dir, "nested", "path")
            result_def = {"content_type": "application/json", "save": True}
            result = Result(result_def)
            result.add_result({"data": "test"})

            result.save(nested_dir, "test_output")

            assert os.path.exists(nested_dir)
            output_file = os.path.join(nested_dir, "test_output-0.json")
            assert os.path.exists(output_file)


class TestTranscribeAudioTimestampsAtSave:
    """#498: static validation (test_scalar_result_validation.py) catches a
    literal `timestamps` against the wrong content_type before the queue, but
    a `timestamps` reached through a `variable:` is literal only at run time -
    this is the real save_artifact path a transcribe_audio 'chunks' list (a
    list, under content_type text/plain) reaches, which used to die with a
    bare `write() argument must be str, not list` TypeError."""

    def test_a_list_under_text_content_type_names_the_cause(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "text/plain", "save": True})
            result.add_result({"text": "hello world", "chunks": [{"start": 0.0}]})

            with pytest.raises(ValueError) as excinfo:
                result.save(temp_dir, "transcript")

            message = str(excinfo.value)
            assert "application/json" in message
            assert "transcribe_audio" in message
            assert not os.path.exists(
                os.path.join(temp_dir, "transcript-0.0-chunks.txt")
            )

    def test_the_text_half_alone_still_saves(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "text/plain", "save": True})
            result.add_result("plain transcript")

            result.save(temp_dir, "transcript")

            output_file = os.path.join(temp_dir, "transcript-0.0.txt")
            assert os.path.exists(output_file)
            with open(output_file) as file:
                assert file.read() == "plain transcript"

    def test_the_same_dict_under_application_json_is_fine(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "application/json", "save": True})
            result.add_result({"text": "hello world", "chunks": [{"start": 0.0}]})

            result.save(temp_dir, "transcript")

            # A JSON content_type is handled by save() itself, ahead of
            # save_artifact's own dict recursion - the whole {text, chunks}
            # document is written to one file, not exploded key by key
            output_file = os.path.join(temp_dir, "transcript-0.json")
            assert os.path.exists(output_file)
            with open(output_file) as file:
                saved = json.load(file)
            assert saved == {"text": "hello world", "chunks": [{"start": 0.0}]}


@dataclass
class _LatentOutput:
    """The shape LTX2PipelineOutput has when output_type is 'latent': two
    tensors, video latents under 'frames' and audio latents under 'audio'."""

    frames: torch.Tensor
    audio: torch.Tensor


class TestLatentHandoff:
    """A step that returns latents hands each tensor to the next step by name,
    which is what a two-stage flow needs: the upsampler takes the video latents
    and the refinement pass takes the audio latents the base step made."""

    def _base_result(self):
        result = Result({"content_type": "video/mp4", "save": False})
        result.add_result(
            _LatentOutput(
                frames=torch.zeros(1, 128, 16, 14, 24), audio=torch.zeros(1, 8, 50, 16)
            )
        )
        return result

    def test_the_video_latents_are_reached_by_name(self):
        values = get_previous_results({"base": self._base_result()}, "base.frames")

        assert len(values) == 1
        assert values[0].shape == (1, 128, 16, 14, 24)

    def test_the_audio_latents_are_reached_by_name(self):
        values = get_previous_results({"base": self._base_result()}, "base.audio")

        assert len(values) == 1
        assert values[0].shape == (1, 8, 50, 16)


class TestGetArtifactList:
    """Test artifact extraction from various result types"""

    def test_result_with_images(self):
        class MockResult:
            images = ["img1", "img2", "img3"]

        artifacts = get_artifact_list(MockResult())
        assert artifacts == ["img1", "img2", "img3"]

    def test_result_with_frames(self):
        class MockResult:
            frames = ["frame1", "frame2"]

        artifacts = get_artifact_list(MockResult())
        assert artifacts == ["frame1", "frame2"]

    def test_result_with_list(self):
        result = ["item1", "item2"]
        artifacts = get_artifact_list(result)
        assert artifacts == ["item1", "item2"]

    def test_result_single_item(self):
        result = "single_item"
        artifacts = get_artifact_list(result)
        assert artifacts == ["single_item"]

    def test_result_with_image_embeds(self):
        class MockResult:
            image_embeds = ["embed1", "embed2"]

        artifacts = get_artifact_list(MockResult())
        assert artifacts == ["embed1", "embed2"]

    def test_result_with_numpy_audios(self):
        # Under the diffusers default output_type='np', AudioPipelineOutput.audios is
        # already a numpy ndarray (AudioLDM2/StableAudio call .numpy() before returning),
        # so it has no .float()/.cpu() - only .T/.astype()
        class MockResult:
            audios = numpy.zeros((1, 2, 100), dtype=numpy.float32)

        artifacts = get_artifact_list(MockResult())
        assert len(artifacts) == 1
        assert isinstance(artifacts[0], numpy.ndarray)
        assert artifacts[0].shape == (100, 2)
        assert artifacts[0].dtype == numpy.float32

    def test_result_with_torch_audios(self):
        class MockResult:
            audios = torch.zeros((1, 2, 100), dtype=torch.bfloat16)

        artifacts = get_artifact_list(MockResult())
        assert len(artifacts) == 1
        assert isinstance(artifacts[0], numpy.ndarray)
        assert artifacts[0].shape == (100, 2)
        assert artifacts[0].dtype == numpy.float32

    def test_audios_with_a_recorded_rate_become_audio_tracks(self):
        # attach_audio_sample_rate put the rate on the output; each item
        # carries it from here on, so a workflow declares nothing
        from dw.media_types import AudioTrack

        class MockResult:
            audios = numpy.zeros((2, 2, 100), dtype=numpy.float32)
            audio_sample_rate = 16000

        artifacts = get_artifact_list(MockResult())

        assert len(artifacts) == 2
        assert all(isinstance(a, AudioTrack) for a in artifacts)
        assert artifacts[0].sample_rate == 16000
        # channels-first, the layout AudioTrack documents
        assert artifacts[0].audio.shape == (2, 100)

    def test_images_take_precedence_over_frames(self):
        # The output-field registry is consulted in order - a result exposing both
        # (which nothing real does, but the registry order must still be deterministic)
        # is dispatched on "images", matching the old hasattr chain's ordering.
        class MockResult:
            images = ["img1", "img2"]
            frames = ["frame1", "frame2"]

        artifacts = get_artifact_list(MockResult())
        assert artifacts == ["img1", "img2"]

    def test_unknown_output_logs_a_warning_and_falls_back_to_one_artifact(self, caplog):
        # A diffusers output shaped like BaseOutput (to_tuple + dict-like keys()) whose
        # field ("depth") no registered extractor knows about. The failure this produces
        # downstream is a confusing content-type mismatch on save - the warning here is
        # what makes that diagnosable.
        class UnknownOutput:
            def __init__(self, depth):
                self.depth = depth

            def to_tuple(self):
                return (self.depth,)

            def keys(self):
                return ["depth"]

        result = UnknownOutput(depth=["depth_map"])

        with caplog.at_level(logging.WARNING, logger="dw"):
            artifacts = get_artifact_list(result)

        assert artifacts == [result]
        assert "UnknownOutput" in caplog.text
        assert "depth" in caplog.text


class TestAudioVideoArtifacts:
    """Test pairing of generated video with the audio generated alongside it"""

    class MockResult:
        """Stands in for an LTX2PipelineOutput"""

        def __init__(self, frames, audio, sample_rate=None):
            self.frames = frames
            self.audio = audio
            if sample_rate is not None:
                self.audio_sample_rate = sample_rate

    def test_frames_without_audio_are_unchanged(self):
        artifacts = get_artifact_list(self.MockResult(["frame1", "frame2"], None))
        assert artifacts == ["frame1", "frame2"]

    def test_each_video_is_paired_with_its_own_audio(self):
        result = self.MockResult(["video1", "video2"], ["audio1", "audio2"], 48000)

        artifacts = get_artifact_list(result)

        assert [(a.frames, a.audio, a.sample_rate) for a in artifacts] == [
            ("video1", "audio1", 48000),
            ("video2", "audio2", 48000),
        ]

    def test_missing_sample_rate_is_none(self):
        artifacts = get_artifact_list(self.MockResult(["video1"], ["audio1"]))
        assert artifacts[0].sample_rate is None

    def test_video_without_a_matching_waveform_gets_no_audio(self):
        artifacts = get_artifact_list(self.MockResult(["video1", "video2"], ["audio1"]))
        assert artifacts[1].audio is None

    def test_numpy_waveform_becomes_a_float_tensor(self):
        track = as_audio_track(numpy.zeros((2, 100), dtype=numpy.int16))
        assert isinstance(track, torch.Tensor)
        assert track.dtype == torch.float32
        assert track.shape == (2, 100)

    def test_tensor_waveform_is_converted_to_float(self):
        track = as_audio_track(torch.zeros((2, 100), dtype=torch.bfloat16))
        assert track.dtype == torch.float32
        assert track.device.type == "cpu"


class TestModularOutputs:
    """Test artifacts from the outputs a modular pipeline returns together"""

    def test_videos_are_paired_with_their_own_audio(self):
        artifacts = get_artifact_list(
            {
                "videos": ["video1", "video2"],
                "audio": ["audio1", "audio2"],
                "sampling_rate": 16000,
            }
        )

        assert [(a.frames, a.audio, a.sample_rate) for a in artifacts] == [
            ("video1", "audio1", 16000),
            ("video2", "audio2", 16000),
        ]

    def test_videos_without_audio_are_the_artifacts(self):
        artifacts = get_artifact_list({"videos": ["video1", "video2"]})
        assert artifacts == ["video1", "video2"]

    def test_unrequested_sample_rate_is_none(self):
        artifacts = get_artifact_list({"videos": ["video1"], "audio": ["audio1"]})
        assert artifacts[0].sample_rate is None

    def test_audio_sample_rate_names_the_rate_too(self):
        artifacts = get_artifact_list(
            {"videos": ["video1"], "audio": ["audio1"], "audio_sample_rate": 48000}
        )
        assert artifacts[0].sample_rate == 48000

    def test_outputs_without_video_are_left_alone(self):
        # Saved key by key, as any other dictionary result is
        outputs = {"images": ["image1"], "latents": "latents"}
        assert get_artifact_list(outputs) == [outputs]

    def test_generated_audio_is_muxed_into_the_video(self):
        # A frame count far longer than the audio keeps the mismatch outside
        # fit_codec_padding's codec-padding tolerance, so the audio passes
        # through unchanged and this test stays about muxing, not fitting.
        outputs = {
            "videos": [["frame"] * 1000],
            "audio": torch.zeros((1, 2, 100)),
            "sampling_rate": 16000,
        }
        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(outputs)

        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=True),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            result.save(temp_dir, "test")

        export.assert_not_called()
        assert encode.call_args.kwargs["audio_sample_rate"] == 16000
        assert encode.call_args.kwargs["audio"].shape == (2, 100)

    def test_latents_leftover_beside_video_is_skipped_not_crashed(self, monkeypatch):
        # #507: a modular step asked for output: [..., "latents"] alongside
        # video/audio put the raw latents tensor through export_to_video,
        # which does not accept one - "append_data requires ndarray" deep in
        # the exporter, after the run's only generation was already made.
        # The tensor has no media rendering under this step's content_type,
        # so it is skipped rather than crashing the whole save.
        import dw.result as result_module

        warnings = []
        monkeypatch.setattr(
            result_module,
            "emit_warning",
            lambda message, **data: warnings.append((message, data)),
        )
        outputs = {
            "videos": [["frame"] * 1000],
            "audio": torch.zeros((1, 2, 100)),
            "sampling_rate": 16000,
            "latents": torch.zeros((1, 24, 8, 16, 16)),
        }
        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(outputs)

        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=True),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            saved = result.save(temp_dir, "test")

        export.assert_not_called()
        assert len(saved) == 1
        assert warnings and warnings[0][1]["kind"] == "non_media_artifact_skipped"
        assert warnings[0][1]["key"] == "latents"
        # Still reachable in memory by name, unaffected by the save skip
        assert result.get_artifact_properties("latents")[0].shape == (1, 24, 8, 16, 16)

    def test_outputs_are_still_available_by_name(self):
        # The outputs stay a dictionary, so a later step can reference one of them
        result = Result({"content_type": "video/mp4"})
        result.add_result({"videos": ["video1"], "sampling_rate": 16000})

        assert result.get_artifact_properties("sampling_rate") == [16000]

    def test_extra_outputs_alongside_video_are_not_dropped(self):
        # images/latents are not part of the video/audio pairing, so they must still be
        # saved - not silently lost, as they were before the leftover dict was added
        artifacts = get_artifact_list(
            {
                "videos": ["video1"],
                "audio": ["audio1"],
                "sampling_rate": 16000,
                "images": ["image1"],
            }
        )

        assert len(artifacts) == 2
        assert isinstance(artifacts[0], AudioVideo)
        assert (artifacts[0].frames, artifacts[0].audio, artifacts[0].sample_rate) == (
            "video1",
            "audio1",
            16000,
        )
        assert artifacts[1] == {"images": ["image1"]}

    def test_consumed_keys_do_not_reappear_in_the_leftovers(self):
        # videos/audio/sampling_rate were already saved as the paired AudioVideo -
        # repeating them in the leftover dict would save them a second time
        artifacts = get_artifact_list(
            {
                "videos": ["video1"],
                "audio": ["audio1"],
                "sampling_rate": 16000,
                "latents": "latents",
            }
        )

        leftovers = artifacts[-1]
        assert set(leftovers.keys()) == {"latents"}

    def test_attribute_and_dict_paths_pair_audio_identically(self):
        # Attribute-based pipeline outputs (LTX-2) and modular pipelines' dict outputs
        # both hand frames-plus-audio off to the same frames_with_audio/
        # pair_audio_with_frames logic - equivalent inputs down each route must produce
        # equivalent results.
        class MockResult:
            frames = ["video1", "video2"]
            audio = ["audio1", "audio2"]
            audio_sample_rate = 48000

        attribute_path = get_artifact_list(MockResult())
        dict_path = get_artifact_list(
            {
                "videos": ["video1", "video2"],
                "audio": ["audio1", "audio2"],
                "sampling_rate": 48000,
            }
        )

        def as_tuples(artifacts):
            return [(a.frames, a.audio, a.sample_rate) for a in artifacts]

        assert as_tuples(attribute_path) == as_tuples(dict_path)


class TestSaveAudioVideo:
    """Test muxing generated audio into the saved video file"""

    def save(self, result_definition, artifact, content_type="video/mp4"):
        result = Result(result_definition)
        result.add_result(artifact)
        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")
        return encode, export

    def test_audio_is_muxed_into_the_video(self):
        audio = torch.zeros((2, 100))
        artifact = AudioVideo("frames", audio, 48000)

        encode, export = self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        export.assert_not_called()
        encode.assert_called_once()
        arguments = encode.call_args.kwargs
        assert encode.call_args.args[0] == "frames"
        assert arguments["fps"] == 24
        assert arguments["audio_sample_rate"] == 48000
        assert arguments["output_path"].endswith(".mp4")

    def test_audio_is_trimmed_to_frame_count_for_in_memory_generation(self):
        # #197: a shot generated in memory via previous_result: chaining never
        # passes through _decode_audio_video, so codec-padding drift between
        # the audio and the frame count has to be trimmed here instead.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 2100))  # 48 frames @ 24fps @ 1000Hz -> 2000
        artifact = AudioVideo(frames, audio, 1000)

        encode, _ = self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        assert encode.call_args.kwargs["audio"].shape == (2, 2000)

    def test_audio_is_padded_to_frame_count_for_in_memory_generation(self):
        # #197 reopened: the trim path above happened to work on a torch
        # tensor because slicing is type-agnostic, but the pad path used
        # numpy.pad unconditionally and crashed on a real (GPU) torch tensor
        # - so every in-memory audio+video save that came up short failed
        # outright rather than being fit. A CPU tensor reproduces the same
        # numpy.pad TypeError, since the bug was the type, not the device.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        artifact = AudioVideo(frames, audio, 1000)

        encode, _ = self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        assert encode.call_args.kwargs["audio"].shape == (2, 2000)

    def test_fit_is_written_back_onto_the_artifact(self):
        # #197 reopened again: the fit above only ever adjusted the local
        # `audio` used for muxing, so the AudioVideo instance kept in the
        # result store - the same object a later previous_result: consumer
        # like concat_videos reads directly, without going through save() -
        # still carried the unfitted waveform. A chain built from in-memory
        # shots drifted even though each shot's own saved file was correct.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        artifact = AudioVideo(frames, audio, 1000)

        self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        assert artifact.audio.shape == (2, 2000)

    def test_shots_are_remeasured_against_the_fitted_audio(self):
        # #426: concat_videos measures a shot map against the joined audio it
        # built, before this fit trims or pads it to the frame count - a
        # resampled join left the last shot's num_samples pointing past what
        # actually gets muxed, and assess_output's shot_span_overrun check
        # (#425) then fired on a file that was fine.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        shots = [
            shot_record("a", 0, 24, 0, 1000),
            shot_record("b", 24, 24, 1000, 900),
        ]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        assert artifact.shots[0]["num_samples"] == 1000
        assert artifact.shots[1]["num_samples"] == 1000

    def test_shots_are_remeasured_against_the_written_file(self):
        # #426 follow-up: the fit-based remeasurement above still only
        # predicts what the mux will write - an AAC encode can trim or pad
        # a few more samples off the *actual* decoded length (the #426
        # repro lost 29-30 more samples than fitting alone accounted for).
        # Once the file is probed post-write, the shots are remeasured
        # again against the length that actually decodes from it.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        shots = [
            shot_record("a", 0, 24, 0, 1000),
            shot_record("b", 24, 24, 1000, 900),
        ]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        with patch(
            "dw.media.probe_media",
            # The audio stream decoded 1970 samples, 30 short of the 2000
            # the fit predicted - an encoder trimming its own
            # priming/padding.
            return_value={"audio_stream_seconds": 1.97, "sample_rate": 1000},
        ):
            self.save({"content_type": "video/mp4", "fps": 24}, artifact)

        assert artifact.shots[0]["num_samples"] == 1000
        assert artifact.shots[1]["num_samples"] == 970

    def warnings_from(self, action):
        from dw.events import RunContext, activate_context, deactivate_context

        captured = []
        token = activate_context(RunContext(on_event=captured.append))
        try:
            action()
        finally:
            deactivate_context(token)
        return [e for e in captured if e["event"] == "warning"]

    def test_a_sub_frame_mux_trim_is_logged_not_warned(self):
        # #454: the encoder's alignment leaves every joined deliverable a few
        # samples short; under a frame it is logged, not a warning on every
        # stock template run.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))
        shots = [
            shot_record("a", 0, 24, 0, 1000),
            shot_record("b", 24, 24, 1000, 900),
        ]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        with patch(
            "dw.media.probe_media",
            return_value={"audio_stream_seconds": 1.97, "sample_rate": 1000},
        ):
            warnings = self.warnings_from(
                lambda: self.save({"content_type": "video/mp4", "fps": 24}, artifact)
            )

        assert not [w for w in warnings if w["kind"] == "joined_audio_short_after_mux"]
        assert artifact.shots[1]["num_samples"] == 970

    def test_a_mux_trim_past_the_fitted_grid_warns(self):
        # #435: fit_audio_to_frames already pads the in-memory track to the
        # frame grid before encoding, but a lossy mux can trim further - the
        # #426 repro lost 30 more samples than fitting alone accounted for,
        # and nothing told the caller a residual gap remained.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        shots = [
            shot_record("a", 0, 24, 0, 1000),
            shot_record("b", 24, 24, 1000, 900),
        ]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        with patch(
            "dw.media.probe_media",
            return_value={"audio_stream_seconds": 1.95, "sample_rate": 1000},
        ):
            warnings = self.warnings_from(
                lambda: self.save({"content_type": "video/mp4", "fps": 24}, artifact)
            )

        (warning,) = [
            w for w in warnings if w["kind"] == "joined_audio_short_after_mux"
        ]
        assert warning["shortfall_samples"] == 50
        assert warning["written_samples"] == 1950
        assert warning["expected_samples"] == 2000
        assert warning["file"] == "test-0.0.mp4"

    def test_a_gap_past_the_fit_tolerance_is_not_blamed_on_the_mux(self):
        # A track the save-time fit left alone (a score 2 s short of the
        # cut) is audio_video_length_mismatch's to report; this warning
        # would say it had been padded and the encoder trimmed it.
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1000))  # 1 s of audio under 2 s of picture
        shots = [shot_record("a", 0, 48, 0, 1000)]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        with patch(
            "dw.media.probe_media",
            return_value={"audio_stream_seconds": 1.0, "sample_rate": 1000},
        ):
            warnings = self.warnings_from(
                lambda: self.save({"content_type": "video/mp4", "fps": 24}, artifact)
            )

        assert not [w for w in warnings if w["kind"] == "joined_audio_short_after_mux"]

    def test_a_mux_that_lands_exactly_on_the_grid_draws_no_warning(self):
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        shots = [shot_record("a", 0, 48, 0, 2000)]
        artifact = AudioVideo(frames, audio, 1000, shots=shots)

        with patch(
            "dw.media.probe_media",
            return_value={"audio_stream_seconds": 2.0, "sample_rate": 1000},
        ):
            warnings = self.warnings_from(
                lambda: self.save({"content_type": "video/mp4", "fps": 24}, artifact)
            )

        assert [w["kind"] for w in warnings] == []

    def test_fit_survives_a_second_extraction_of_a_raw_pipeline_output(self):
        # #197, 4th round: write-back (above) lands the fit on the AudioVideo
        # save() itself extracted - but a raw pipeline output (an object
        # with .frames/.audio, not a pre-built AudioVideo, the shape LTX-2
        # actually returns) is re-extracted from scratch by every call to
        # get_artifact_list, including a later get_artifacts() call from a
        # previous_result: consumer tapping the in-memory shot directly
        # (e.g. a per-shot gain_audio step, bypassing any output: decode).
        # That rebuilt a brand new, unfitted AudioVideo from the same raw
        # .frames/.audio attributes, discarding the fit every time.
        frames = ["frame"] * 48
        # .frames/.audio are batched - one entry per generation - so a
        # single video's frames/audio must each be wrapped in a length-1 list
        audio = [torch.zeros((2, 1900))]  # 48 frames @ 24fps @ 1000Hz -> 2000
        pipeline_output = types.SimpleNamespace(
            frames=[frames], audio=audio, audio_sample_rate=1000
        )

        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(pipeline_output)
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video"),
            patch("dw.result.is_av_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")

        artifacts = result.get_artifacts()
        assert len(artifacts) == 1
        assert artifacts[0].audio.shape == (2, 2000)

    def test_result_definition_overrides_the_sample_rate(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        encode, _ = self.save(
            {"content_type": "video/mp4", "audio_sample_rate": 24000}, artifact
        )

        assert encode.call_args.kwargs["audio_sample_rate"] == 24000

    def test_video_without_audio_falls_back_to_export(self):
        artifact = AudioVideo("frames", None, 48000)

        encode, export = self.save({"content_type": "video/mp4"}, artifact)

        encode.assert_not_called()
        export.assert_called_once()

    def test_video_without_a_sample_rate_falls_back_to_export(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), None)

        encode, export = self.save({"content_type": "video/mp4"}, artifact)

        encode.assert_not_called()
        export.assert_called_once()

    def test_other_containers_fall_back_to_export(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        encode, export = self.save({"content_type": "video/webm"}, artifact)

        encode.assert_not_called()
        export.assert_called_once()

    def test_missing_pyav_falls_back_to_export(self):
        result = Result({"content_type": "video/mp4"})
        result.add_result(AudioVideo("frames", torch.zeros((2, 100)), 48000))

        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=False),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")

        encode.assert_not_called()
        export.assert_called_once()


class TestConformArtifacts:
    """#561: a composed child's own last step, when its parent owns saving
    (parent_saves_this in workflow.py), never calls save() - so without a
    way to reach the fps stamp-back and audio-to-frames fit outside of
    save_audio_video, a child's declared fps never lands on the artifact it
    hands up, and the parent (or a previous_result: consumer) falls back to
    DEFAULT_VIDEO_FPS. conform_artifacts is workflow.py's replacement for
    the skipped save() call."""

    def test_declared_fps_is_stamped_without_a_save_call(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)
        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(artifact)

        result.conform_artifacts()

        assert artifact.fps == 24

    def test_audio_is_fit_to_the_frame_count_without_a_save_call(self):
        frames = ["frame"] * 48
        audio = torch.zeros((2, 1900))  # 48 frames @ 24fps @ 1000Hz -> 2000
        artifact = AudioVideo(frames, audio, 1000)
        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(artifact)

        result.conform_artifacts()

        assert artifact.audio.shape == (2, 2000)

    def test_every_audio_video_artifact_in_the_result_is_conformed(self):
        first = AudioVideo("frames", torch.zeros((2, 100)), 48000)
        second = AudioVideo("frames", torch.zeros((2, 100)), 48000)
        result = Result({"content_type": "video/mp4", "fps": 30})
        result.add_result([first, second])

        result.conform_artifacts()

        assert first.fps == 30
        assert second.fps == 30

    def test_a_non_audio_video_artifact_is_left_alone(self):
        result = Result({"content_type": "image/png", "fps": 24})
        result.add_result("not-an-audio-video")

        result.conform_artifacts()  # must not raise

    def test_stamped_fps_survives_a_fresh_result_across_the_workflow_boundary(self):
        # #561 reopened: Workflow.run hands a composed child's result_list to
        # the *parent* step's own, separate Result (Step.run's add_result) -
        # a fresh _artifact_cache. Stamping only the artifact get_artifacts()
        # returned (the original fix) left result_list holding the raw
        # pipeline output; the parent's own get_artifact_list() then rebuilt
        # a brand new, unstamped AudioVideo from it and fell back to
        # DEFAULT_VIDEO_FPS when it wrote the file - the fix has to survive
        # the actual save() call on a *different* Result instance, not just
        # a direct get_artifacts()/attribute check on the same one.
        frames = ["frame"] * 48
        audio = [torch.zeros((2, 1900))]  # 48 frames @ 24fps @ 1000Hz -> 2000
        pipeline_output = types.SimpleNamespace(
            frames=[frames], audio=audio, audio_sample_rate=1000
        )
        child_result = Result({"content_type": "video/mp4", "fps": 24})
        child_result.add_result(pipeline_output)

        child_result.conform_artifacts()

        # What Workflow.run returns to the parent's Step.run, folded via
        # add_result into a fresh Result with no fps of its own declared -
        # the shape of a for_each member's "shot" step result block in #561
        parent_result = Result({"content_type": "video/mp4"})
        parent_result.add_result(child_result.result_list)

        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                parent_result.save(temp_dir, "test")

        export.assert_not_called()
        assert encode.call_args.kwargs["fps"] == 24
        assert encode.call_args.kwargs["audio"].shape == (2, 2000)


class TestNormalizeAudio:
    """Test conversion of pipeline audio output into writable waveforms"""

    def test_mono_waveform_unchanged(self):
        waveform = numpy.zeros(1000, dtype=numpy.float32)
        waveforms = normalize_audio(waveform)
        assert len(waveforms) == 1
        assert waveforms[0].shape == (1000,)

    def test_channels_first_is_transposed(self):
        waveforms = normalize_audio(numpy.zeros((2, 1000), dtype=numpy.float32))
        assert len(waveforms) == 1
        assert waveforms[0].shape == (1000, 2)

    def test_samples_first_is_left_alone(self):
        waveforms = normalize_audio(numpy.zeros((1000, 2), dtype=numpy.float32))
        assert waveforms[0].shape == (1000, 2)

    def test_batch_is_split(self):
        waveforms = normalize_audio(numpy.zeros((3, 2, 1000), dtype=numpy.float32))
        assert len(waveforms) == 3
        assert all(waveform.shape == (1000, 2) for waveform in waveforms)

    def test_torch_tensor_converted(self):
        waveforms = normalize_audio(torch.zeros((2, 1000), dtype=torch.bfloat16))
        assert isinstance(waveforms[0], numpy.ndarray)
        assert waveforms[0].shape == (1000, 2)

    def test_unsupported_shape_raises(self):
        with pytest.raises(ValueError):
            normalize_audio(numpy.zeros((2, 2, 2, 1000), dtype=numpy.float32))


class TestSaveAudio:
    """Test saving audio results"""

    def test_save_channels_first_waveform(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 44100})
            result.add_result(numpy.zeros((2, 4410), dtype=numpy.float32))

            result.save(temp_dir, "song")

            output_file = os.path.join(temp_dir, "song-0.0.wav")
            assert os.path.exists(output_file)
            data, sample_rate = soundfile.read(output_file)
            assert sample_rate == 44100
            assert data.shape == (4410, 2)

    def test_save_batched_waveforms(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav"})
            result.add_result(numpy.zeros((2, 2, 4410), dtype=numpy.float32))

            result.save(temp_dir, "song")

            assert os.path.exists(os.path.join(temp_dir, "song-0.0-0.wav"))
            assert os.path.exists(os.path.join(temp_dir, "song-0.0-1.wav"))

    def test_default_sample_rate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav"})
            result.add_result(numpy.zeros((2, 4410), dtype=numpy.float32))

            result.save(temp_dir, "song")

            _, sample_rate = soundfile.read(os.path.join(temp_dir, "song-0.0.wav"))
            assert sample_rate == 44100

    def test_saving_a_silent_video_as_audio_names_the_problem(self):
        from dw.media_types import AudioVideo
        from dw.writers import normalize_audio

        with pytest.raises(ValueError, match="carries no audio"):
            normalize_audio(AudioVideo([], None, None))

    def test_a_track_saves_at_the_rate_it_carries(self):
        # A generated track knows its own rate - generate_speech produces one at
        # whatever its model runs at - so the workflow does not have to declare it
        from dw.media_types import AudioTrack

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav"})
            result.add_result(
                AudioTrack(numpy.zeros((1, 4410), dtype=numpy.float32), 24000)
            )

            result.save(temp_dir, "line")

            _, sample_rate = soundfile.read(os.path.join(temp_dir, "line-0.0.wav"))
            assert sample_rate == 24000

    def test_a_batched_track_keeps_its_rate_across_the_recursion(self):
        # A batched AudioTrack (several waveforms in one artifact) recurses through
        # save_artifact per waveform - the recursion must keep re-wrapping as an
        # AudioTrack by checking for a carried sample_rate, not by isinstance, so
        # a batch saved this way still saves at the rate it carries
        from dw.media_types import AudioTrack

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav"})
            result.add_result(
                AudioTrack(numpy.zeros((2, 1, 4410), dtype=numpy.float32), 22050)
            )

            result.save(temp_dir, "line")

            for j in (0, 1):
                _, sample_rate = soundfile.read(
                    os.path.join(temp_dir, f"line-0.0-{j}.wav")
                )
                assert sample_rate == 22050

    def test_a_declared_rate_wins_over_the_one_the_track_carries(self):
        # #205: the declared rate still wins - relabeling rather than
        # resampling is what a template asked for - but unlike before, it no
        # longer wins silently. A caller who checks `warnings` sees this one
        # even though the task-argument-level guard (#180) had nothing to
        # object to.
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.media_types import AudioTrack

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 44100})
            result.add_result(
                AudioTrack(numpy.zeros((1, 4410), dtype=numpy.float32), 24000)
            )

            events = []
            token = activate_context(RunContext(on_event=events.append))
            try:
                result.save(temp_dir, "line")
            finally:
                deactivate_context(token)

            _, sample_rate = soundfile.read(os.path.join(temp_dir, "line-0.0.wav"))
            assert sample_rate == 44100

            warnings = [e for e in events if e.get("kind") == "rate_override_mismatch"]
            assert len(warnings) == 1
            assert warnings[0]["file_rate"] == 24000
            assert warnings[0]["given_rate"] == 44100

    def test_a_declared_rate_matching_the_carried_rate_is_not_a_warning(self):
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.media_types import AudioTrack

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 24000})
            result.add_result(
                AudioTrack(numpy.zeros((1, 4410), dtype=numpy.float32), 24000)
            )

            events = []
            token = activate_context(RunContext(on_event=events.append))
            try:
                result.save(temp_dir, "line")
            finally:
                deactivate_context(token)

            assert [
                e for e in events if e.get("kind") == "rate_override_mismatch"
            ] == []

    def test_a_declared_rate_with_no_carried_rate_is_not_a_warning(self):
        # A generated artifact (e.g. a modular pipeline's dict output) carries
        # no sample_rate of its own - declaring one is how it gets one at all,
        # not an override of anything, so there is nothing to warn about.
        from dw.events import RunContext, activate_context, deactivate_context

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 44100})
            result.add_result(numpy.zeros((1, 4410), dtype=numpy.float32))

            events = []
            token = activate_context(RunContext(on_event=events.append))
            try:
                result.save(temp_dir, "line")
            finally:
                deactivate_context(token)

            assert [
                e for e in events if e.get("kind") == "rate_override_mismatch"
            ] == []

    def test_a_batch_of_tracks_each_save_at_the_carried_rate(self):
        # Each item of a batched .audios is its own AudioTrack, so each is saved
        # as its own artifact at the rate it carries
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav"})

            class MockResult:
                audios = numpy.zeros((2, 1, 4410), dtype=numpy.float32)
                audio_sample_rate = 22050

            result.add_result(MockResult())
            result.save(temp_dir, "song")

            for j in (0, 1):
                _, rate = soundfile.read(os.path.join(temp_dir, f"song-0.{j}.wav"))
                assert rate == 22050

    def test_numpy_audios_output_saves_without_attribute_error(self):
        # Regression test: AudioPipelineOutput.audios is a numpy ndarray under the
        # default output_type='np', which has no .float()/.cpu() - saving used to raise
        # AttributeError and the audio was never written
        class MockResult:
            audios = numpy.zeros((1, 2, 4410), dtype=numpy.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 44100})
            result.add_result(MockResult())

            result.save(temp_dir, "song")

            output_file = os.path.join(temp_dir, "song-0.0.wav")
            assert os.path.exists(output_file)
            data, sample_rate = soundfile.read(output_file)
            assert sample_rate == 44100
            assert data.shape == (4410, 2)

    def test_torch_audios_output_still_saves(self):
        class MockResult:
            audios = torch.zeros((1, 2, 4410), dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as temp_dir:
            result = Result({"content_type": "audio/wav", "sample_rate": 44100})
            result.add_result(MockResult())

            result.save(temp_dir, "song")

            output_file = os.path.join(temp_dir, "song-0.0.wav")
            assert os.path.exists(output_file)
            data, sample_rate = soundfile.read(output_file)
            assert sample_rate == 44100
            assert data.shape == (4410, 2)


class TestSaveCompressedAudio:
    """Test saving audio in the compressed formats soundfile supports"""

    def save(self, result_definition):
        """Save a second of noise and return the path of the file it produced"""
        temp_dir = tempfile.mkdtemp()
        result = Result({"sample_rate": 44100, **result_definition})
        # Noise rather than silence so that compression settings change the file size
        waveform = numpy.random.default_rng(7).uniform(-1, 1, (2, 44100))
        result.add_result(waveform.astype(numpy.float32))

        result.save(temp_dir, "song")

        extension = guess_extension(result_definition["content_type"])
        output_file = os.path.join(temp_dir, f"song-0.0{extension}")
        assert os.path.exists(output_file)
        return output_file

    def test_flac(self):
        info = soundfile.info(self.save({"content_type": "audio/flac"}))
        assert info.format == "FLAC"
        assert info.samplerate == 44100
        assert info.channels == 2

    def test_mp3(self):
        assert soundfile.info(self.save({"content_type": "audio/mpeg"})).format == "MP3"

    def test_ogg_vorbis(self):
        info = soundfile.info(self.save({"content_type": "audio/ogg"}))
        assert info.format == "OGG"
        assert info.subtype == "VORBIS"

    def test_opus_uses_the_ogg_container(self):
        # Opus has no extension of its own in libsndfile, and only encodes 48kHz audio
        info = soundfile.info(
            self.save({"content_type": "audio/opus", "sample_rate": 48000})
        )
        assert info.format == "OGG"
        assert info.subtype == "OPUS"

    def test_compressed_is_smaller_than_wav(self):
        wav = self.save({"content_type": "audio/wav"})
        mp3 = self.save({"content_type": "audio/mpeg"})
        assert os.path.getsize(mp3) < os.path.getsize(wav)

    def test_subtype_overrides_the_default(self):
        info = soundfile.info(
            self.save({"content_type": "audio/flac", "subtype": "PCM_24"})
        )
        assert info.subtype == "PCM_24"

    def test_long_audio_does_not_crash_the_vorbis_encoder(self):
        # libsndfile segfaults if handed more than 2**21 frames of vorbis in one call
        temp_dir = tempfile.mkdtemp()
        frames = (1 << 21) + 1000
        result = Result({"content_type": "audio/ogg", "sample_rate": 44100})
        result.add_result(numpy.zeros((2, frames), dtype=numpy.float32))

        result.save(temp_dir, "song")

        info = soundfile.info(os.path.join(temp_dir, "song-0.0.ogg"))
        assert info.frames == frames

    def test_compression_level_reaches_soundfile(self):
        loose = self.save({"content_type": "audio/ogg", "compression_level": 0.1})
        tight = self.save({"content_type": "audio/ogg", "compression_level": 1.0})
        assert os.path.getsize(tight) < os.path.getsize(loose)


class TestGuessExtension:
    """Test MIME type to file extension conversion"""

    def test_image_jpeg(self):
        assert guess_extension("image/jpeg") == ".jpg"

    def test_image_png(self):
        assert guess_extension("image/png") == ".png"

    def test_application_json(self):
        assert guess_extension("application/json") == ".json"

    def test_audio_wav(self):
        assert guess_extension("audio/wav") == ".wav"

    def test_audio_mpeg(self):
        assert guess_extension("audio/mpeg") == ".mp3"

    def test_audio_flac(self):
        assert guess_extension("audio/flac") == ".flac"

    def test_audio_ogg(self):
        # mimetypes suggests '.oga', which soundfile does not recognize
        assert guess_extension("audio/ogg") == ".ogg"

    def test_audio_opus(self):
        assert guess_extension("audio/opus") == ".ogg"

    def test_video_mp4(self):
        ext = guess_extension("video/mp4")
        assert ext in [".mp4", ".mpg4"]  # Both are valid

    def test_unknown_type(self):
        result = guess_extension("unknown/type")
        # Should return empty string or None for unknown types
        assert result in ["", None]

    def test_none_content_type(self):
        assert guess_extension(None) == ""

    def test_empty_content_type(self):
        assert guess_extension("") == ""


class TestMetadataEmbedding:
    """Test opt-in metadata embedding in saved images."""

    def test_png_metadata_embedded(self):
        """When embed_metadata is true, PNG should contain parameters text chunk."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {
                "content_type": "image/png",
                "save": True,
                "embed_metadata": True,
            }
            result = Result(result_def)
            result.set_metadata(
                {
                    "workflow_id": "test_workflow",
                    "step_name": "generate",
                    "model_name": "test/model",
                    "arguments": {"prompt": "a cat", "num_inference_steps": 25},
                }
            )

            img = Image.new("RGB", (64, 64), color=(128, 64, 32))
            result.add_result(img)
            result.save(temp_dir, "test_output")

            output_file = os.path.join(temp_dir, "test_output-0.0.png")
            assert os.path.exists(output_file)

            saved_img = Image.open(output_file)
            assert "parameters" in saved_img.info
            metadata = json.loads(saved_img.info["parameters"])
            assert metadata["workflow_id"] == "test_workflow"
            assert metadata["arguments"]["prompt"] == "a cat"

    def test_no_metadata_when_not_enabled(self):
        """When embed_metadata is absent/false, no metadata should be embedded."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {"content_type": "image/png", "save": True}
            result = Result(result_def)

            img = Image.new("RGB", (64, 64), color=(128, 64, 32))
            result.add_result(img)
            result.save(temp_dir, "test_output")

            output_file = os.path.join(temp_dir, "test_output-0.0.png")
            saved_img = Image.open(output_file)
            assert "parameters" not in saved_img.info

    def test_metadata_with_embed_false(self):
        """When embed_metadata is explicitly false, no metadata embedded even if set."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result_def = {
                "content_type": "image/png",
                "save": True,
                "embed_metadata": False,
            }
            result = Result(result_def)
            result.set_metadata({"workflow_id": "test"})

            img = Image.new("RGB", (64, 64), color=(128, 64, 32))
            result.add_result(img)
            result.save(temp_dir, "test_output")

            output_file = os.path.join(temp_dir, "test_output-0.0.png")
            saved_img = Image.open(output_file)
            assert "parameters" not in saved_img.info


class TestSegmentBackedSave:
    """Saving an AudioVideo whose frames replay from chain segment files."""

    def make_segments(self, tmp_path, counts=(4, 3)):
        from diffusers.utils import encode_video

        from dw.pipeline_processors.chain import SegmentedFrames

        paths = []
        for index, count in enumerate(counts):
            frames = [Image.new("RGB", (16, 16), (index * 80, 0, 0))] * count
            path = str(tmp_path / f"segment-{index}.mp4")
            encode_video(frames, fps=4, output_path=path)
            paths.append(path)
        return SegmentedFrames(paths)

    def decode_frame_count(self, path):
        import av

        with av.open(str(path)) as container:
            return sum(1 for _ in container.decode(video=0))

    def test_size_narration_counts_frames_not_segment_files(self, tmp_path):
        from dw.pipeline_processors.chain import SegmentedFrames
        from dw.writers import _artifact_size

        files = self.make_segments(tmp_path)
        frames = SegmentedFrames(files.paths, stored_frames=7)
        assert len(frames) == 2

        class Artifact:
            pass

        artifact = Artifact()
        artifact.frames = frames
        assert _artifact_size(artifact) == "7 frames"

        trimmed = SegmentedFrames(files.paths, total_frames=5, stored_frames=7)
        artifact.frames = trimmed
        assert _artifact_size(artifact) == "5 frames"

    def test_streams_segments_into_one_video(self, tmp_path):
        frames = self.make_segments(tmp_path)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(AudioVideo(frames, None, None))

        result.save(str(tmp_path), "final")

        output = tmp_path / "final-0.0.mp4"
        assert output.exists()
        assert self.decode_frame_count(output) == 7

    def test_the_segment_files_are_removed_after_a_successful_save(self, tmp_path):
        frames = self.make_segments(tmp_path)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(AudioVideo(frames, None, None))

        result.save(str(tmp_path), "final")

        assert list(tmp_path.glob("segment-*.mp4")) == []

    def test_the_saved_artifact_is_the_frames_not_the_deleted_segments(self, tmp_path):
        frames = self.make_segments(tmp_path)
        artifact = AudioVideo(frames, None, None)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(artifact)

        result.save(str(tmp_path), "final")

        downstream = result.get_artifacts()[0].frames
        assert len(downstream) == 7
        assert len(list(downstream)) == 7
        assert downstream[0].size == (16, 16)

    def test_the_saved_artifact_can_be_encoded_again_downstream(self, tmp_path):
        import av

        frames = self.make_segments(tmp_path)
        first = Result({"content_type": "video/mp4", "fps": 4})
        first.add_result(AudioVideo(frames, None, None))
        first.save(str(tmp_path), "final")

        audio = numpy.zeros((2, int(7 / 4 * 8000)), dtype=numpy.float32)
        again = Result({"content_type": "video/mp4", "fps": 4})
        again.add_result(AudioVideo(first.get_artifacts()[0].frames, audio, 8000))
        again.save(str(tmp_path), "second")

        with av.open(str(tmp_path / "second-0.0.mp4")) as container:
            assert container.streams.video[0].frames == 7

    def test_the_video_tasks_read_a_saved_chain_named_downstream(self, tmp_path):
        # #667: a step naming the chain (previous_result:) is handed its
        # frames as a list - get_last_frame on a SavedFrames raised TypeError
        from dw.previous_results import get_iterations
        from dw.tasks import video_utils

        chain = Result({"content_type": "video/mp4", "fps": 4})
        chain.add_result(AudioVideo(self.make_segments(tmp_path), None, None))
        chain.save(str(tmp_path), "final")
        previous = {"chain": chain}

        (arguments,) = get_iterations({"video": "previous_result:chain"}, previous)
        video = arguments["video"]

        last = video_utils.process_video(video, "get_last_frame", None, {})
        first = video_utils.process_video(video, "get_first_frame", None, {})
        assert last.getpixel((8, 8))[0] > 40  # the second segment's red
        assert first.getpixel((8, 8))[0] < 40  # the first segment's black
        assert video_utils.get_frame(video, 6).size == (16, 16)
        assert video_utils.frame_count(video) == 7
        assert len(video_utils.frames_as_pil_list(video)) == 7
        assert video_utils.frames_as_array(video).shape[:3] == (7, 16, 16)
        assert video_utils.frame_count(video_utils.loop_frames(video, 10)) == 10
        assert video_utils.frame_grid(video, count=4) is not None
        assert video_utils.is_video(video)

        (by_property,) = get_iterations(
            {"video": "previous_result:chain.frames"}, previous
        )
        assert video_utils.frame_count(by_property["video"]) == 7

        # The stored result keeps its lazy, file-backed frames
        from dw.pipeline_processors.chain import SavedFrames

        assert isinstance(chain.get_artifacts()[0].frames, SavedFrames)
        assert chain.retainable is False

    def test_audio_is_muxed_into_the_streamed_video(self, tmp_path):
        import av

        frames = self.make_segments(tmp_path)
        audio = numpy.zeros((2, int(7 / 4 * 8000)), dtype=numpy.float32)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(AudioVideo(frames, audio, 8000))

        result.save(str(tmp_path), "final")

        with av.open(str(tmp_path / "final-0.0.mp4")) as container:
            assert len(container.streams.audio) == 1

    def test_retainable_before_save_and_not_after(self, tmp_path):
        frames = self.make_segments(tmp_path)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(AudioVideo(frames, None, None))

        assert result.retainable is True

        result.save(str(tmp_path), "final")

        assert result.retainable is False

    def test_retainable_stays_true_when_segment_files_are_kept(self, tmp_path):
        from dw.pipeline_processors.chain import SegmentedFrames

        frames = self.make_segments(tmp_path)
        kept = SegmentedFrames(frames.paths, keep_files=True)
        result = Result({"content_type": "video/mp4", "fps": 4})
        result.add_result(AudioVideo(kept, None, None))

        result.save(str(tmp_path), "final")

        assert result.retainable is True

    def test_a_non_mp4_content_type_raises(self, tmp_path):
        frames = self.make_segments(tmp_path)
        result = Result({"content_type": "video/gif", "fps": 4})
        result.add_result(AudioVideo(frames, None, None))

        with pytest.raises(ValueError, match="video/mp4"):
            result.save(str(tmp_path), "final")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestVideoFrameRate:
    """`result.fps` and a task's own `fps` are separate knobs, and the one an
    author sets is the task's - so the rate the frames carry decides when the
    result declares none. See issue #84."""

    def save(self, result_definition, artifact):
        result = Result(result_definition)
        result.add_result(artifact)
        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.export_to_video") as export,
            patch("dw.result.is_av_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")
        return encode, export

    def test_the_carried_rate_is_used_when_the_result_declares_none(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24)

        encode, _ = self.save({"content_type": "video/mp4"}, artifact)

        assert encode.call_args.kwargs["fps"] == 24

    def test_a_declared_rate_still_wins(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24)

        encode, _ = self.save({"content_type": "video/mp4", "fps": 12}, artifact)

        assert encode.call_args.kwargs["fps"] == 12

    def test_a_declared_rate_is_handed_on_to_a_later_step(self):
        # A previous_result: consumer reads this same instance - a 24 fps
        # shot written at 12 must read as 12 there, as its file does (#513)
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24)

        self.save({"content_type": "video/mp4", "fps": 12}, artifact)

        assert artifact.fps == 12

    def test_an_undeclared_rate_is_not_written_back(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        self.save({"content_type": "video/mp4"}, artifact)

        assert artifact.fps is None

    def test_the_old_default_holds_when_nothing_knows_the_rate(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        encode, _ = self.save({"content_type": "video/mp4"}, artifact)

        assert encode.call_args.kwargs["fps"] == 8

    def test_a_plain_frame_list_still_defaults_to_eight(self):
        result = Result({"content_type": "video/mp4"})
        result.add_result([Image.new("RGB", (8, 8))])
        with (
            patch("dw.result.export_to_video") as export,
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            result.save(temp_dir, "test")

        assert export.call_args.kwargs["fps"] == 8

    def test_declaring_a_rate_the_frames_contradict_warns(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            self.save(
                {"content_type": "video/mp4", "fps": 8},
                AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24),
            )
        finally:
            deactivate_context(token)

        warning = next(e for e in events if e["event"] == "warning")
        assert warning["kind"] == "fps_mismatch"
        assert warning["declared_fps"] == 8
        assert warning["source_fps"] == 24
        # 24 fps frames written at 8 play in slow motion, not fast - the
        # factor is declared/source, and it pointed the other way (#88)
        assert "0.33x speed" in warning["message"]
        assert "3 times as long" in warning["message"]

    def test_declaring_the_rate_the_frames_carry_warns_about_nothing(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            self.save(
                {"content_type": "video/mp4", "fps": 24},
                AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24),
            )
        finally:
            deactivate_context(token)

        assert [e for e in events if e["event"] == "warning"] == []

    # --- the 8 fps fallback is a warning, not a silent choice (#1727) ---

    def fps_warnings(self, action):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            action()
        finally:
            deactivate_context(token)
        return [
            e
            for e in events
            if e["event"] == "warning" and e.get("kind") == "video_fps_defaulted"
        ]

    def test_the_fallback_rate_warns_for_an_audio_video(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        (warning,) = self.fps_warnings(
            lambda: self.save({"content_type": "video/mp4"}, artifact)
        )

        assert warning["fps"] == 8
        # the rule pair_audio's warning follows: the rate, what it does to
        # a 24 fps source, and the knob that fixes it
        assert "8 fps" in warning["message"]
        assert "three times slow" in warning["message"]
        assert "'fps'" in warning["message"] and "result" in warning["message"]

    def test_the_fallback_rate_warns_for_a_frame_list(self):
        result = Result({"content_type": "video/mp4"})
        result.add_result([Image.new("RGB", (8, 8))])

        def save():
            with (
                patch.object(result_module, "export_to_video") as export,
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                result.save(temp_dir, "test")
            assert export.call_args.kwargs["fps"] == 8

        assert len(self.fps_warnings(save)) == 1

    def test_the_fallback_rate_warns_for_a_gif(self):
        result = Result({"content_type": "image/gif"})
        result.add_result([Image.new("RGB", (8, 8))])

        def save():
            with (
                patch.object(result_module, "export_to_gif") as export,
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                result.save(temp_dir, "test")
            assert export.call_args.kwargs["fps"] == 8

        assert len(self.fps_warnings(save)) == 1

    def test_a_declared_rate_does_not_warn_about_the_fallback(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000)

        assert (
            self.fps_warnings(
                lambda: self.save({"content_type": "video/mp4", "fps": 24}, artifact)
            )
            == []
        )

    def test_a_carried_rate_does_not_warn_about_the_fallback(self):
        artifact = AudioVideo("frames", torch.zeros((2, 100)), 48000, fps=24)

        assert (
            self.fps_warnings(
                lambda: self.save({"content_type": "video/mp4"}, artifact)
            )
            == []
        )

    def test_conforming_an_unsaved_child_does_not_warn(self):
        # A composed child's artifact may still get its rate from the
        # parent that writes it, so only a write warns
        result = Result({"content_type": "video/mp4"})
        result.add_result(AudioVideo("frames", torch.zeros((2, 100)), 48000))

        assert self.fps_warnings(result.conform_artifacts) == []


class TestFramesForEncoding:
    """What `encode_video` is handed, and why it is not the float array the
    pipeline returned (#97)."""

    def test_float_frames_in_zero_to_one_become_a_uint8_tensor(self):
        from dw.writers import frames_for_encoding

        frames = numpy.zeros((2, 4, 4, 3), dtype=numpy.float32)
        frames[1] = 1.0
        frames[0, 0, 0] = 0.5

        converted = frames_for_encoding(frames)

        assert isinstance(converted, torch.Tensor)
        assert converted.dtype == torch.uint8
        assert converted[1].max().item() == 255
        assert converted[0, 0, 0].tolist() == [128, 128, 128]

    def test_the_source_array_is_left_alone(self):
        """A later step can still read this result through a
        'previous_result:' reference, and the step cache retains it."""
        from dw.writers import frames_for_encoding

        frames = numpy.full((2, 2, 2, 3), 0.5, dtype=numpy.float32)
        frames_for_encoding(frames)

        assert frames.max() == 0.5 and frames.dtype == numpy.float32

    def test_frames_outside_the_range_are_handed_over_untouched(self):
        """That is diffusers' own 'assume they are pixel values' branch -
        left to it rather than reproduced here."""
        from dw.writers import frames_for_encoding

        frames = numpy.full((1, 2, 2, 3), 255.0, dtype=numpy.float32)

        assert frames_for_encoding(frames) is frames

    def test_anything_that_is_not_a_float_array_is_passed_through(self):
        from dw.writers import frames_for_encoding

        assert frames_for_encoding("frames") == "frames"
        tensor = torch.zeros((1, 2, 2, 3))
        assert frames_for_encoding(tensor) is tensor

    def test_a_uint8_array_is_handed_over_as_pixel_values(self):
        """join_windows' uint8 output (#695): as an array, encode_video would
        read a near-black clip - every value 0 or 1 - as floats in [0, 1]
        and scale it by 255, so it goes over as a tensor, unscaled."""
        from dw.writers import frames_for_encoding

        near_black = numpy.ones((1, 2, 2, 3), dtype=numpy.uint8)
        encoded = frames_for_encoding(near_black)

        assert isinstance(encoded, torch.Tensor)
        assert encoded.dtype == torch.uint8
        assert numpy.array_equal(encoded.numpy(), near_black)

    def test_a_muxed_save_converts_before_it_encodes(self):
        result = Result({"content_type": "video/mp4", "fps": 24})
        frames = numpy.ones((1, 2, 2, 3), dtype=numpy.float32)
        result.add_result(AudioVideo(frames, torch.zeros((2, 100)), 48000))

        with (
            patch("dw.result.encode_video") as encode,
            patch("dw.result.is_av_available", return_value=True),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            result.save(temp_dir, "test")

        handed = encode.call_args.args[0]
        assert isinstance(handed, torch.Tensor) and handed.dtype == torch.uint8


class TestSavingIsNarrated:
    """The 'saving' phase used to emit nothing at all - on a video template
    that is minutes with the denoise counter frozen at its last step, which
    is indistinguishable from a hang (#97)."""

    def events_of_a_save(self):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            result = Result({"content_type": "text/plain"})
            result.add_result("some text")
            with tempfile.TemporaryDirectory() as temp_dir:
                result.save(temp_dir, "test")
        finally:
            deactivate_context(token)
        return [e for e in events if e["event"] == "log"]

    def test_the_file_is_named_as_it_starts_and_costed_as_it_finishes(self):
        logs = self.events_of_a_save()

        assert len(logs) == 2
        assert logs[0]["message"].startswith("writing test-0.0.txt")
        assert logs[1]["message"].startswith("wrote test-0.0.txt in ")
        assert logs[0]["file"] == logs[1]["file"] == "test-0.0.txt"
        assert isinstance(logs[1]["seconds"], float)


class TestMonoAudioForMuxing:
    """A mono soundtrack upmixed to stereo at the encode (#106).

    diffusers' _write_audio refuses anything but 2 channels, so a mono voice
    track - the ordinary case for dialogue - died at the encode with a raw
    tensor-shape ValueError after the run had already paid for itself.
    """

    def test_channels_first_mono_is_duplicated(self):
        track = as_audio_track(torch.arange(100, dtype=torch.float32)[None, :])
        assert track.shape == (2, 100)
        assert torch.equal(track[0], track[1])

    def test_flat_mono_is_duplicated(self):
        track = as_audio_track(numpy.zeros(100, dtype=numpy.float32))
        assert track.shape == (2, 100)

    def test_samples_first_mono_is_duplicated(self):
        track = as_audio_track(numpy.zeros((100, 1), dtype=numpy.float32))
        assert track.shape == (2, 100)

    def test_stereo_is_left_alone(self):
        track = as_audio_track(torch.zeros((2, 100)))
        assert track.shape == (2, 100)

    def test_samples_first_stereo_is_left_alone(self):
        # encode_video transposes this shape itself - upmixing must not
        # mistake 2 channels laid out samples-first for 100-channel audio
        track = as_audio_track(torch.zeros((100, 2)))
        assert track.shape == (100, 2)

    def test_upmix_warns(self, monkeypatch):
        import dw.writers as result_module

        warnings = []
        monkeypatch.setattr(
            result_module,
            "emit_warning",
            lambda message, **data: warnings.append(message),
        )
        as_audio_track(torch.zeros((1, 100)))
        assert warnings and "mono" in warnings[0].lower()


class TestAlphaIntoJpeg:
    """An RGBA image handed to a JPEG (or WebP-with-metadata) result used to
    fail the save with Pillow's 'cannot write mode RGBA as JPEG' - after a
    full generation, on every card, for any pipeline that decodes an alpha
    channel (Qwen-Image-2.1 does natively). The file is written flattened
    over white instead, and the flattening is said out loud, since the
    workflow asked for a format that cannot carry what the pipeline made."""

    def _save(self, monkeypatch, temp_dir, result_def):
        import dw.writers as result_module

        warnings = []
        monkeypatch.setattr(
            result_module,
            "emit_warning",
            lambda message, **data: warnings.append((message, data)),
        )
        result = Result(result_def)
        result.add_result(Image.new("RGBA", (4, 4), (255, 0, 0, 0)))
        result.save(temp_dir, "wf-step.0")
        return warnings

    def test_an_rgba_image_is_flattened_into_the_jpeg(self, monkeypatch):
        with tempfile.TemporaryDirectory() as temp_dir:
            warnings = self._save(
                monkeypatch, temp_dir, {"content_type": "image/jpeg", "save": True}
            )
            (name,) = os.listdir(temp_dir)
            with Image.open(os.path.join(temp_dir, name)) as written:
                assert written.mode == "RGB"
                # transparent red over white is white
                assert written.getpixel((0, 0)) == (255, 255, 255)
            assert len(warnings) == 1
            assert warnings[0][1]["kind"] == "alpha_discarded"
            assert "image/png" in warnings[0][0]

    def test_the_flattening_also_happens_on_the_metadata_path(self, monkeypatch):
        with tempfile.TemporaryDirectory() as temp_dir:
            warnings = self._save(
                monkeypatch,
                temp_dir,
                {"content_type": "image/jpeg", "save": True, "embed_metadata": True},
            )
            (name,) = os.listdir(temp_dir)
            with Image.open(os.path.join(temp_dir, name)) as written:
                assert written.mode == "RGB"
            assert [data["kind"] for _, data in warnings] == ["alpha_discarded"]

    def test_a_png_keeps_its_alpha_and_says_nothing(self, monkeypatch):
        with tempfile.TemporaryDirectory() as temp_dir:
            warnings = self._save(
                monkeypatch, temp_dir, {"content_type": "image/png", "save": True}
            )
            (name,) = os.listdir(temp_dir)
            with Image.open(os.path.join(temp_dir, name)) as written:
                assert written.mode == "RGBA"
            assert warnings == []


class TestNoHeadroom:
    """#158: `music-video`'s deliverable came back at +3.26 dBFS and the job
    warned about a 6.4 dB level jump between shots, which is the lesser
    problem. A clipped file is invisible to a consumer that cannot listen -
    it succeeds, and the documented metadata check only covers the quiet end
    of the range."""

    def events_from(self, save):
        from dw.events import RunContext, activate_context, deactivate_context

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            save()
        finally:
            deactivate_context(token)
        return [e for e in events if e["event"] == "warning"]

    def track(self, peak):
        waveform = numpy.zeros((2, 100), dtype=numpy.float32)
        waveform[0][0] = peak
        return waveform

    def save_audio(self, waveform):
        from dw.result import Result

        result = Result({"content_type": "audio/wav", "sample_rate": 44100})
        result.add_result(waveform)
        with tempfile.TemporaryDirectory() as temp_dir:
            result.save(temp_dir, "song")

    def save_muxed(self, waveform):
        from dw.media_types import AudioVideo
        from dw.result import Result

        # A declared rate, so the 8 fps fallback warning (#1727) stays out
        # of the headroom assertions
        result = Result({"content_type": "video/mp4", "fps": 24})
        result.add_result(AudioVideo("frames", waveform, 48000))
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.is_av_available", return_value=True),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            result.save(temp_dir, "cut")

    def test_a_track_at_full_scale_warns_with_its_figure(self):
        """A wav's write is the clip (#295): the pre-write prediction and the
        post-write ground truth are two different facts about this file, not
        a duplicate of one, so a full-scale wav gets both."""
        warnings = self.events_from(lambda: self.save_audio(self.track(1.0)))

        assert [w["kind"] for w in warnings] == ["audio_no_headroom", "audio_clipped"]
        assert warnings[0]["peak_dbfs"] == 0.0
        # the post-write warning names the fix for a file already written (#794)
        assert "relevel-clip" in warnings[1]["message"]
        assert "normalize_audio" in warnings[0]["message"]

    def test_a_track_over_full_scale_warns(self):
        warnings = self.events_from(lambda: self.save_audio(self.track(1.2)))

        assert [w["kind"] for w in warnings] == ["audio_no_headroom", "audio_clipped"]
        assert warnings[0]["peak_dbfs"] == pytest.approx(1.58, abs=0.01)

    @pytest.mark.parametrize("subtype", ["FLOAT", "double"])
    def test_a_float_wav_over_full_scale_is_not_called_clipped(self, subtype):
        """#2301: a float wav holds its overs. Real write, real probe."""
        from dw.media import probe_media
        from dw.result import Result

        peaks = []

        def save():
            result = Result({"content_type": "audio/wav", "subtype": subtype})
            result.add_result(self.track(1.5))
            with tempfile.TemporaryDirectory() as temp_dir:
                [path] = result.save(temp_dir, "mix")
                peaks.append(probe_media(path)["peak_dbfs"])

        warnings = self.events_from(save)

        assert peaks[0] == pytest.approx(3.52, abs=0.01)
        assert [w["kind"] for w in warnings] == ["audio_no_headroom"]
        assert "already clipped" not in warnings[0]["message"]
        assert "writing it clipped nothing" in warnings[0]["message"]

    def test_a_mix_with_headroom_is_quiet(self):
        """-1 dBFS is what `normalize_audio` leaves; nothing to say."""
        assert self.events_from(lambda: self.save_audio(self.track(0.89))) == []

    def test_silence_is_not_a_peak(self):
        """Silence is not a clipping/headroom problem - it is now its own
        warning (audio_near_silent, #261), which this test is not about."""
        warnings = self.events_from(
            lambda: self.save_audio(numpy.zeros((2, 100), dtype=numpy.float32))
        )
        assert [w["kind"] for w in warnings] == ["audio_near_silent"]

    def test_the_muxed_deliverable_is_measured_too(self):
        """The file the caller actually reads: the soundtrack of the cut."""
        warnings = self.events_from(lambda: self.save_muxed(torch.ones((2, 100))))

        assert len(warnings) == 1
        assert warnings[0]["kind"] == "audio_no_headroom"
        assert warnings[0]["file"].endswith(".mp4")

    def test_a_video_with_a_quiet_track_is_not_warned_about(self):
        assert self.events_from(lambda: self.save_muxed(torch.zeros((2, 100)))) == []

    def test_a_clean_video_mux_drops_the_stale_prediction(self):
        """#174 amendment: the pre-encode prediction fires on H3's own
        soundtrack every run, and the post-encode probe already proved the
        written file is fine - the caller should see nothing, not a stale
        warning about a file that turned out clean."""
        with patch(
            "dw.media.probe_media",
            return_value={"peak_dbfs": -1.12, "kind": "video"},
        ):
            warnings = self.events_from(lambda: self.save_muxed(torch.ones((2, 100))))

        assert warnings == []

    def test_a_video_mux_is_decoded_only_once_for_both_level_checks(self):
        """#262: `warn_if_written_above_full_scale` and
        `warn_if_written_near_silent` used to each probe the file
        independently - two full audio+video decodes of the same file for
        one save, which is what made the 'saving' phase ~5x slower once
        #261 added the second check. They now share one decode."""
        with patch(
            "dw.media.probe_media",
            return_value={"peak_dbfs": -1.12, "mean_dbfs": -20.0, "kind": "video"},
        ) as probe:
            self.save_muxed(torch.ones((2, 100)))

        assert probe.call_count == 1

    def test_a_dirty_video_mux_reports_only_the_measured_clip(self):
        """The post-encode probe found a real clip - report that, not the
        pre-encode guess, so the caller gets one answer with a real number.

        #174: suppressing the post-encode probe whenever the pre-encode check
        already fired assumed the encoder only ever adds overshoot - true for
        the mp3s #159/#161 measured, backwards for an H3 video mux, whose AAC
        mux can land under full scale after starting over it. A video always
        gets the ground-truth post-encode read."""
        with patch(
            "dw.media.probe_media",
            return_value={"peak_dbfs": 0.94, "kind": "video"},
        ):
            warnings = self.events_from(lambda: self.save_muxed(torch.ones((2, 100))))

        assert [w["kind"] for w in warnings] == ["audio_clipped"]
        assert warnings[0]["peak_dbfs"] == pytest.approx(0.94, abs=0.01)

    def test_an_unprobeable_video_mux_falls_back_to_the_prediction(self):
        """No ground truth available (a broken/short file) - the pre-encode
        guess is the only signal there is, so it still reaches the caller."""
        with patch("dw.media.probe_media", side_effect=OSError("truncated")):
            warnings = self.events_from(lambda: self.save_muxed(torch.ones((2, 100))))

        assert [w["kind"] for w in warnings] == ["audio_no_headroom"]

    @pytest.mark.parametrize(
        "probe",
        [
            {"return_value": {"peak_dbfs": 1.02, "kind": "video"}},
            {"return_value": {"peak_dbfs": -1.12, "kind": "video"}},
            {"side_effect": OSError("truncated")},
        ],
        ids=["measured-hot", "measured-clean", "unprobeable"],
    )
    def test_a_video_a_join_level_matches_draws_no_headroom_warning(self, probe):
        """#671: dialogue-short's shot, consumed by a `match_levels` join,
        with a hot predicted peak. The join resets the level it ships at, so
        neither the measured clip nor the held prediction (which claimed the
        measured file "could not be re-measured") may reach the caller."""
        from dw.media_types import AudioVideo
        from dw.result import Result

        def save():
            result = Result({"content_type": "video/mp4"}, consumed_by_normalizer=True)
            result.add_result(AudioVideo("frames", torch.ones((2, 100)), 48000))
            with (
                patch("dw.result.encode_video"),
                patch("dw.result.is_av_available", return_value=True),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                result.save(temp_dir, "shot")

        with patch("dw.media.probe_media", **probe):
            warnings = self.events_from(save)

        kinds = [w["kind"] for w in warnings]
        assert "audio_clipped" not in kinds
        assert "audio_no_headroom" not in kinds


class TestTheWrittenLevel:
    """#161. `warn_without_headroom` measures the waveform handed to the
    writer; the encoder is downstream of it. A song normalized to exactly
    -1.0 dBFS came back out of `music-video`'s AAC mux at +0.94, so a clean
    default run shipped a clipped deliverable and nothing warned - the
    number the check read was -1.0. Reading the file back is the only
    measurement that is the consumer's own."""

    def warnings_from(self, action):
        from dw.events import RunContext, activate_context, deactivate_context

        captured = []
        token = activate_context(RunContext(on_event=captured.append))
        try:
            action()
        finally:
            deactivate_context(token)
        return [e for e in captured if e["event"] == "warning"]

    def events_from(self, action):
        return [e for e in self.warnings_from(action) if e["kind"] == "audio_clipped"]

    def save_wav(self, peak, temp_dir):
        from dw.result import Result

        waveform = numpy.zeros((2, 4410), dtype=numpy.float32)
        waveform[0][0] = peak
        result = Result({"content_type": "audio/wav", "sample_rate": 44100})
        result.add_result(waveform)
        result.save(temp_dir, "song")

    def measured_at(self, peak_dbfs, **kwargs):
        """The new check over a file whose decoded peak is `peak_dbfs`.

        Patched rather than encoded: the case is a *lossy* encode pushing a
        waveform that had headroom over the line, and there is no lossless
        way to write a file whose decoded level differs from its samples -
        a wav hot enough to decode over would have drawn the waveform
        warning first, which is the branch the next test covers.
        """
        from dw.audio_qc import warn_if_written_above_full_scale

        with patch("dw.media.probe_media", return_value={"peak_dbfs": peak_dbfs}):
            return self.warnings_from(
                lambda: warn_if_written_above_full_scale(
                    "/runs/final/music_video.mp4", **kwargs
                )
            )

    def test_a_file_that_decodes_above_full_scale_warns(self):
        """+0.943 dBFS is what `music-video`'s deliverable measured after a
        -1.0 dBFS normalize (#161)."""
        (warning,) = self.measured_at(0.9433)

        assert warning["kind"] == "audio_clipped"
        assert warning["peak_dbfs"] == pytest.approx(0.94, abs=0.01)
        assert warning["file"] == "music_video.mp4"
        assert "normalize_audio" in warning["message"]

    def test_a_file_with_headroom_is_quiet(self):
        assert self.measured_at(-2.48) == []

    def test_a_muxed_input_that_had_headroom_names_the_encode_overshoot(self):
        """#1367: input at -3.0 (normalize_audio already there) decoded at
        +0.29: the warning names the +3.3 dB the encode added and a
        ceiling that clears it, not 'add a normalize at -3'."""
        (warning,) = self.measured_at(0.29, input_peak_dbfs=-3.0)

        assert warning["kind"] == "audio_clipped"
        assert warning["encode_added_db"] == pytest.approx(3.29, abs=0.01)
        assert warning["suggested_peak_dbfs"] == -4.0
        assert "+3.3 dB" in warning["message"]
        assert "'peak_dbfs' to -4" in warning["message"]

    def test_an_input_without_headroom_keeps_the_generic_advice(self):
        (warning,) = self.measured_at(0.9, input_peak_dbfs=-0.2)

        assert "suggested_peak_dbfs" not in warning

    def test_a_file_with_no_soundtrack_is_quiet(self):
        from dw.audio_qc import warn_if_written_above_full_scale

        with patch("dw.media.probe_media", return_value={"kind": "video"}):
            assert (
                self.warnings_from(
                    lambda: warn_if_written_above_full_scale("/runs/final/silent.mp4")
                )
                == []
            )

    def test_a_file_that_will_not_probe_does_not_fail_the_run(self):
        from dw.audio_qc import warn_if_written_above_full_scale

        with patch("dw.media.probe_media", side_effect=OSError("truncated")):
            assert (
                self.warnings_from(
                    lambda: warn_if_written_above_full_scale("/runs/final/broken.mp4")
                )
                == []
            )

    def test_the_audio_and_video_writes_measure_what_they_wrote(self, tmp_path):
        from dw.result import Result

        result = Result({"content_type": "audio/wav", "sample_rate": 44100})
        result.add_result(numpy.zeros((2, 4410), dtype=numpy.float32))
        with patch("dw.audio_qc.warn_if_written_above_full_scale") as measured:
            result.save(str(tmp_path), "song")

        measured.assert_called_once()
        assert measured.call_args.args[0].endswith(".wav")

    def test_an_image_is_never_probed(self, tmp_path):
        """Only a file that can carry a soundtrack pays for the read-back."""
        from dw.result import Result

        image = Image.new("RGB", (4, 4))
        result = Result({"content_type": "image/png"})
        result.add_result(image)
        with patch("dw.audio_qc.warn_if_written_above_full_scale") as measured:
            result.save(str(tmp_path), "frame")

        measured.assert_not_called()


class TestConsumedByNormalizer:
    """#286: write_song's raw Music 3 mp3 always lands at/over full scale by
    design and is always normalized (peak_dbfs -3.0) before the only
    deliverable mux - a headroom warning on that intermediate save was
    firing every run of `music-video` regardless. `consumed_by_normalizer`
    is Workflow.run's answer to "does a later normalize_audio/match_levels
    step read this result", threaded into Result so both the pre-write and
    post-write headroom checks stay quiet for that save specifically."""

    def warnings_from(self, action):
        from dw.events import RunContext, activate_context, deactivate_context

        captured = []
        token = activate_context(RunContext(on_event=captured.append))
        try:
            action()
        finally:
            deactivate_context(token)
        return [e for e in captured if e["event"] == "warning"]

    def save_audio(self, waveform, consumed_by_normalizer, temp_dir):
        from dw.result import Result

        result = Result(
            {"content_type": "audio/wav", "sample_rate": 44100},
            consumed_by_normalizer=consumed_by_normalizer,
        )
        result.add_result(waveform)
        result.save(temp_dir, "song")

    def test_a_full_scale_track_is_quiet_when_a_normalizer_consumes_it(self, tmp_path):
        waveform = numpy.zeros((2, 100), dtype=numpy.float32)
        waveform[0][0] = 1.0

        warnings = self.warnings_from(
            lambda: self.save_audio(waveform, True, str(tmp_path))
        )

        assert [w["kind"] for w in warnings] == []

    def test_a_full_scale_track_still_warns_when_nothing_normalizes_it(self, tmp_path):
        waveform = numpy.zeros((2, 100), dtype=numpy.float32)
        waveform[0][0] = 1.0

        warnings = self.warnings_from(
            lambda: self.save_audio(waveform, False, str(tmp_path))
        )

        assert [w["kind"] for w in warnings] == ["audio_no_headroom", "audio_clipped"]

    def test_the_post_write_probe_is_also_quiet_when_normalized_downstream(
        self, tmp_path
    ):
        """The written-level check (#161) is a second, independent path to
        the same warning kind - a clean fix has to silence both."""
        waveform = numpy.zeros((2, 100), dtype=numpy.float32)
        waveform[0][0] = 1.0

        with patch("dw.media.probe_media", return_value={"peak_dbfs": 0.5}):
            warnings = self.warnings_from(
                lambda: self.save_audio(waveform, True, str(tmp_path))
            )

        assert [w["kind"] for w in warnings] == []


class TestNearSilentWrite:
    """A succeeded job could hand back a deliverable so quiet nothing could
    hear it, with `warnings: []` - `get_gallery_metadata`'s hint text already
    taught mean_dbfs below -40 on a track that should be full as near-silent
    (#158), but nothing emitted the warning at save time (#261). Mirrors
    TestFullScaleWrite above."""

    def warnings_from(self, action):
        from dw.events import RunContext, activate_context, deactivate_context

        captured = []
        token = activate_context(RunContext(on_event=captured.append))
        try:
            action()
        finally:
            deactivate_context(token)
        return [e for e in captured if e["event"] == "warning"]

    def measured_at(self, mean_dbfs, **kwargs):
        from dw.audio_qc import warn_if_written_near_silent

        with patch("dw.media.probe_media", return_value={"mean_dbfs": mean_dbfs}):
            return self.warnings_from(
                lambda: warn_if_written_near_silent("/runs/final/line.wav", **kwargs)
            )

    def test_a_file_that_decodes_near_silent_warns(self):
        """-74.8 dBFS is what the reported Bark run measured (#261)."""
        (warning,) = self.measured_at(-74.8)

        assert warning["kind"] == "audio_near_silent"
        assert warning["mean_dbfs"] == pytest.approx(-74.8, abs=0.01)
        assert warning["file"] == "line.wav"

    def test_a_quiet_shot_with_real_peaks_says_quiet_not_empty(self):
        """#358: an ambience-only shot (paws, husks scraping, water) reads a
        low mean with real peaks - s02's own -54.46 dBFS mean, -18.5 dBFS
        peak - and the old wording ("check the step that generated it...")
        sent every one of those to an investigation. The trigger is
        unchanged (mean still below -40); only the message and the added
        peak_dbfs field distinguish it from a genuinely empty render."""
        from dw.audio_qc import warn_if_written_near_silent

        with patch(
            "dw.media.probe_media",
            return_value={"mean_dbfs": -54.46, "peak_dbfs": -18.5},
        ):
            (warning,) = self.warnings_from(
                lambda: warn_if_written_near_silent("/runs/final/shot.wav")
            )

        assert warning["kind"] == "audio_near_silent"
        assert warning["mean_dbfs"] == pytest.approx(-54.46, abs=0.01)
        assert warning["peak_dbfs"] == pytest.approx(-18.5, abs=0.01)
        assert "quiet overall, not empty" in warning["message"]
        assert "check the step that generated it" not in warning["message"].lower()

    def test_a_genuinely_empty_render_keeps_the_old_wording(self):
        """#261's -68.7 dBFS Bark clip and S-F077's -60 dBFS normalize both
        have low peaks too - those still get the "check the step" message,
        not the ambience one."""
        from dw.audio_qc import warn_if_written_near_silent

        with patch(
            "dw.media.probe_media",
            return_value={"mean_dbfs": -68.7, "peak_dbfs": -55.0},
        ):
            (warning,) = self.warnings_from(
                lambda: warn_if_written_near_silent("/runs/final/empty.wav")
            )

        assert "check the step that generated it" in warning["message"].lower()
        assert "quiet overall, not empty" not in warning["message"]
        assert warning["peak_dbfs"] == pytest.approx(-55.0, abs=0.01)

    def test_no_peak_available_keeps_the_old_wording(self):
        """A probe that reports only mean_dbfs (no peak) can't distinguish
        the two cases, so it falls back to the original message and carries
        no peak_dbfs field."""
        (warning,) = self.measured_at(-74.8)

        assert "check the step that generated it" in warning["message"].lower()
        assert "peak_dbfs" not in warning

    def test_a_file_at_the_threshold_is_quiet(self):
        assert self.measured_at(-40.0) == []

    def test_a_full_track_is_quiet(self):
        assert self.measured_at(-2.48) == []

    def test_a_source_that_arrived_near_silent_does_not_warn(self):
        # #309: a slice of already-quiet source material (room tone) is not
        # a defect the slice introduced
        assert self.measured_at(-74.8, source_already_quiet=True) == []

    def test_a_file_that_will_not_probe_does_not_fail_the_run(self):
        from dw.audio_qc import warn_if_written_near_silent

        with patch("dw.media.probe_media", side_effect=OSError("truncated")):
            assert (
                self.warnings_from(
                    lambda: warn_if_written_near_silent("/runs/final/broken.wav")
                )
                == []
            )

    def test_already_warned_suppresses_the_check(self):
        assert self.measured_at(-74.8, already_warned=True) == []


class TestTheMusicTemplatesLeaveHeadroom:
    """#159: the warning #158 added fired on the default path of the two
    Music 3 templates, every run - a caller who did nothing wrong got a
    clipped deliverable and a note telling them to add a step. The templates
    carry the step now.

    #161: -1 dBFS was enough for an mp3 (measured at -0.07 and -0.41) and
    not for the mux - the AAC encode overshoots by around 1.9 dB on this
    material, so `music-video`'s finished mp4 still decoded at +0.94 dBFS.
    A deliverable that ends in a video mux normalizes to -3.

    #362: -1 dBFS was not reliably enough for the mp3 either - a run
    measured +0.56 dBFS after the encode, so `music.json`'s own deliverable
    takes -3 too."""

    def steps_of(self, path):
        with open(path) as definition_file:
            definition = json.load(definition_file)
        return {step["name"]: step for step in definition["steps"]}

    @pytest.mark.parametrize(
        "path,source,target",
        [
            (
                "workflows/templates/minimax/music.json",
                "previous_result:generate_music",
                -3.0,
            ),
            # music-video reads the song pieces under its cuts (#788)
            (
                "workflows/templates/minimax/music-video.json",
                "previous_result:song_cuts",
                -3.0,
            ),
        ],
    )
    def test_the_song_is_normalized_before_it_is_delivered(self, path, source, target):
        steps = self.steps_of(path)
        balanced = steps["balanced"]["task"]
        assert balanced["command"] == "normalize_audio"
        assert balanced["arguments"]["audio"] == source
        assert balanced["arguments"]["peak_dbfs"] == target

    @pytest.mark.parametrize(
        "path",
        [
            "workflows/templates/assemble-and-score.json",
            "workflows/templates/dissolve-between-shots.json",
            "workflows/templates/minimax/music-video.json",
        ],
    )
    def test_every_template_whose_deliverable_is_muxed_takes_the_deeper_target(
        self, path
    ):
        """The exposure is the mux, not the template: whatever normalizes a
        track that a `pair_audio` step then writes into an mp4 needs the
        headroom the AAC encode takes (#161)."""
        steps = self.steps_of(path)
        assert steps["balanced"]["task"]["arguments"]["peak_dbfs"] == -3.0

    def test_the_music_videos_conditioning_slices_are_the_untouched_song(self):
        """Only the mux is normalized. The slices condition the shots, so a
        gain change there would change the picture rather than its level."""
        steps = self.steps_of("workflows/templates/minimax/music-video.json")
        assert steps["slice"]["task"]["arguments"]["audio"] == "variable:song"
        assert steps["music_video"]["task"]["arguments"]["audio"] == (
            "previous_result:balanced"
        )


class TestStillsAndArraysAtTheWriters:
    """#1751: the real writers, no patched exporter."""

    @staticmethod
    def save(content_type, outputs, directory):
        result = Result({"content_type": content_type})
        result.add_result(outputs)
        warnings = []
        with patch.object(
            result_module,
            "emit_warning",
            lambda message, **fields: warnings.append(fields.get("kind")),
        ):
            return result.save(directory, "test"), warnings

    def test_a_gathered_list_saved_as_mp4_writes_a_one_frame_video_each(self, tmp_path):
        stills = [Image.new("RGB", (32, 24), color) for color in ("red", "blue")]

        paths, warnings = self.save("video/mp4", stills, str(tmp_path))

        assert len(paths) == 2
        for path in paths:
            with av.open(path) as container:
                frames = list(container.decode(video=0))
            assert [(f.width, f.height) for f in frames] == [(32, 24)]
        assert warnings.count("still_written_as_video") == 2

    def test_loop_frames_output_saves_as_a_gif(self, tmp_path):
        ramp = [Image.new("RGB", (32, 24), (v, 0, 0)) for v in (0, 120, 250)]

        paths, warnings = self.save("image/gif", loop_frames(ramp, 6), str(tmp_path))

        assert len(paths) == 1
        with Image.open(paths[0]) as gif:
            assert gif.n_frames == 6
            gif.seek(2)
            assert gif.convert("RGB").getpixel((0, 0))[0] > 200
        assert "still_written_as_video" not in warnings

    @pytest.mark.parametrize(
        "frames",
        [
            numpy.full((2, 24, 32, 3), 200, dtype=numpy.uint8),
            torch.full((2, 3, 24, 32), 0.8),
            Image.new("RGB", (32, 24), (200, 200, 200)),
        ],
        ids=["uint8-array", "tensor", "still"],
    )
    def test_other_frame_forms_save_as_a_gif(self, tmp_path, frames):
        paths, _ = self.save("image/gif", frames, str(tmp_path))

        with Image.open(paths[0]) as gif:
            assert gif.size == (32, 24)
            assert gif.convert("RGB").getpixel((0, 0))[0] > 190
