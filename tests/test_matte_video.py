"""matte_video (#2052): BEN3's grey matte of a clip a frame at a time, with
a faked onnxruntime session, and the validate refusals that send a video to
matte_video and a still to remove_background."""

import inspect

import numpy as np
import pytest
from PIL import Image

from dw.arguments import _LAZY_FRAME_COMMANDS
from dw import media_alternatives, video_extensions
from dw.introspection import describe_task
from dw.locations import TASK_MEDIA_ALTERNATIVES
from dw.media_types import AudioVideo
from dw.tasks import background_remover
from dw.tasks.background_remover import BEN3_FILE, BEN3_REPO
from dw.tasks.matte_video import matte_video
from dw.tasks import matte_video as matte_module
from dw.tasks.registry import _COMMAND_INFO, _COMMAND_REGISTRY, required_weights_hook
from dw.tasks.video_utils import VideoFileReference
from dw.validation import workflow_errors
from dw.workflow import Workflow


class FakeSession:
    """A BEN3 session stand-in: answers every frame with a matte whose left
    half is the subject, and counts the frames it was given."""

    def __init__(self):
        self.calls = 0

    def run(self, outputs, feeds):
        self.calls += 1
        masks = np.zeros((1, 1, 16, 16), np.float32)
        masks[0, 0, :, :8] = 1.0
        return [masks, np.array([[0.9]], np.float32)]

    def get_providers(self):
        return ["CPUExecutionProvider"]


@pytest.fixture
def session(monkeypatch):
    fake = FakeSession()
    seen = {}

    def ben3_session(device, command=None):
        seen["command"] = command
        return fake

    monkeypatch.setattr(background_remover, "ben3_session", ben3_session)
    fake.seen = seen
    return fake


def _clip(frames=5, size=(40, 30), fps=24):
    return AudioVideo(
        [Image.new("RGB", size, (i * 10, 0, 0)) for i in range(frames)],
        None,
        None,
        fps=fps,
    )


def _write_mp4(path, frames=6, fps=12, width=48, height=32):
    import av

    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    for i in range(frames):
        arr = np.full((height, width, 3), i * 20, np.uint8)
        for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


class TestTheMatte:
    def test_frames_size_and_fps_are_kept_and_the_matte_is_grey(self, session):
        out = matte_video(_clip(frames=5, size=(40, 30), fps=24), device="cpu")
        assert isinstance(out, AudioVideo)
        assert len(out.frames) == 5
        assert out.fps == 24
        assert all(frame.size == (40, 30) for frame in out.frames)
        assert all(frame.mode == "L" for frame in out.frames)
        assert out.audio is None
        assert session.calls == 5
        assert session.seen["command"] == "matte_video"

    def test_white_subject_black_background(self, session):
        (frame,) = matte_video(_clip(frames=1, size=(32, 32)), device="cpu").frames
        pixels = np.asarray(frame)
        assert pixels[:, :12].min() == 255
        assert pixels[:, -12:].max() == 0

    def test_a_file_is_streamed_from_disk(self, session, tmp_path):
        path = tmp_path / "clip.mp4"
        _write_mp4(path, frames=6, fps=12, width=48, height=32)
        out = matte_video(VideoFileReference(str(path)), device="cpu")
        assert len(out.frames) == 6
        assert out.fps == 12
        assert all(f.size == (48, 32) and f.mode == "L" for f in out.frames)

    def test_a_still_is_refused_naming_remove_background(self, session):
        with pytest.raises(ValueError, match="remove_background"):
            matte_video(Image.new("RGB", (8, 8)), device="cpu")

    def test_a_file_source_arrives_as_a_file_reference(self):
        assert "matte_video" in _LAZY_FRAME_COMMANDS


class TestTheRegistration:
    def test_it_is_a_device_task_returning_a_video(self):
        # consumes_device: the handler is registered as written, not wrapped
        # to drop the device
        assert _COMMAND_REGISTRY["matte_video"] is matte_module._handle_matte_video
        assert _COMMAND_INFO["matte_video"]["result_content_type"] == "video/mp4"

    def test_it_plans_ben3s_one_file(self):
        hook = required_weights_hook("matte_video")
        entries = hook({"video": "asset:clip.mp4"})
        assert [(e["repo"], e["filename"]) for e in entries] == [(BEN3_REPO, BEN3_FILE)]

    def test_it_takes_no_model_name(self):
        described = describe_task("matte_video")
        names = {p["name"] for p in described["parameters"]}
        assert "video" in names
        assert "model_name" not in names

    def test_each_side_names_the_other(self):
        assert TASK_MEDIA_ALTERNATIVES["remove_background"]["image"] == {
            "video": "matte_video"
        }
        assert TASK_MEDIA_ALTERNATIVES["matte_video"]["video"] == {
            "image": "remove_background"
        }


def _errors(steps, variables=None):
    definition = {"id": "m", "steps": steps}
    if variables:
        definition["variables"] = variables
    return workflow_errors(Workflow(definition, "outputs", None))


def _step(name, command, arguments, content_type):
    return {
        "name": name,
        "task": {"command": command, "arguments": arguments},
        "result": {"content_type": content_type},
    }


def _at(errors, path):
    return [e for e in errors if e["path"] == path]


ARG = "steps[0].task.arguments"


class TestTheRefusals:
    def test_remove_background_given_a_video_file_names_matte_video(self):
        errors = _errors(
            [
                _step(
                    "cut", "remove_background", {"image": "asset:clip.mp4"}, "image/png"
                )
            ]
        )
        (error,) = _at(errors, f"{ARG}.image")
        assert "matte_video" in error["message"]

    def test_remove_background_fed_a_video_step_names_matte_video(self):
        errors = _errors(
            [
                _step("clip", "gather_videos", {"urls": ["asset:a.mp4"]}, "video/mp4"),
                _step(
                    "cut",
                    "remove_background",
                    {"image": "previous_result:clip"},
                    "image/png",
                ),
            ]
        )
        (error,) = _at(errors, "steps[1].task.arguments.image")
        assert "matte_video" in error["message"]

    def test_a_variable_that_fed_the_video_is_named(self):
        errors = _errors(
            [_step("cut", "remove_background", {"image": "variable:src"}, "image/png")],
            variables={"src": "asset:clip.mp4"},
        )
        (error,) = _at(errors, f"{ARG}.image")
        assert error["variable"] == "src"
        assert "matte_video" in error["message"]

    def test_matte_video_given_a_still_names_remove_background(self):
        errors = _errors(
            [_step("m", "matte_video", {"video": "asset:subject.png"}, "video/mp4")]
        )
        (error,) = _at(errors, f"{ARG}.video")
        assert "remove_background" in error["message"]

    def test_matte_video_given_an_image_reference_is_refused(self):
        errors = _errors(
            [
                _step(
                    "m",
                    "matte_video",
                    {"video": {"media_type": "image", "location": "a.png"}},
                    "video/mp4",
                )
            ]
        )
        assert any(
            "remove_background" in e["message"] for e in _at(errors, f"{ARG}.video")
        )

    def test_matte_video_fed_an_image_step_names_remove_background(self):
        errors = _errors(
            [
                _step("still", "gather_images", {"urls": ["asset:a.png"]}, "image/png"),
                _step(
                    "m", "matte_video", {"video": "previous_result:still"}, "video/mp4"
                ),
            ]
        )
        (error,) = _at(errors, "steps[1].task.arguments.video")
        assert "remove_background" in error["message"]

    def test_the_right_kinds_are_not_refused(self):
        errors = _errors(
            [
                _step(
                    "cut", "remove_background", {"image": "asset:a.png"}, "image/png"
                ),
                _step("m", "matte_video", {"video": "asset:clip.mp4"}, "video/mp4"),
            ]
        )
        assert not [
            e
            for e in errors
            if "matte_video" in e["message"] or "remove_background" in e["message"]
        ]


def test_the_run_refuses_a_clip_given_to_remove_background():
    from dw.tasks.task import _handle_image_processing

    class FakeTask:
        command = "remove_background"

        def device_for(self, arguments):
            return "cpu"

    with pytest.raises(ValueError, match="matte_video"):
        _handle_image_processing(FakeTask(), {"image": _clip(frames=2)}, {})


class TestOneMediaKindOwner:
    """`dw/media_alternatives.py` owns "the media kind a string's extension
    tells us before the run" (`knowable_extension`, `extension_kind`) and "the
    media kind an earlier step's result declares" (`result_kind`);
    `dw/video_extensions.py` asks it rather than keeping its own copy, so the
    named refusal and the generic one it replaces read the same gate."""

    def test_video_extensions_keeps_no_copy_of_either_rule(self):
        source = inspect.getsource(video_extensions)
        assert ".rsplit(" not in source
        assert "ALLOWED_VIDEO_EXTENSIONS," not in source
        assert '.get("content_type")' not in source

    @pytest.mark.parametrize(
        "value",
        [
            "asset:clip.mp4",
            "asset:still.PNG",
            "clip.txt",
            "https://example.com/a.mp4",
            "previous_result:a",
            "noextension",
            "dir.d/file",
        ],
    )
    def test_both_checks_agree_with_the_one_gate(self, value):
        kind = media_alternatives.extension_kind(value)
        still_in_video = video_extensions._extension_problem(value)
        video_in_image = video_extensions._video_in_image_problem(value)
        assert (video_in_image is not None) == (kind == "video")
        if media_alternatives.knowable_extension(value) is None:
            assert still_in_video is None
        else:
            assert (still_in_video is None) == (kind == "video")

    def test_a_steps_declared_kind_has_one_reader(self):
        assert (
            media_alternatives.result_kind({"result": {"content_type": "video/mp4"}})
            == "video"
        )
        assert (
            media_alternatives.result_kind({"result": {"content_type": "image/png"}})
            == "image"
        )
        assert media_alternatives.result_kind({"result": {}}) is None
