"""Unit tests for fit_to_model / restore_to_source (dw/tasks/fit.py, #602) and
the fit rules in dw/task_domains.py. Frames are synthetic and smooth, so a
resize and its inverse stay close to the source."""

import json
import os

import numpy
import pytest
from diffusers.utils import export_to_video
from PIL import Image

from dw.media_types import AudioVideo, FittedVideo, JsonRecord
from dw.result import Result
from dw.runs import MANIFEST_FILE_NAME
from dw.security import SecurityError
from dw.shots import shot_record
from dw.task_domains import task_argument_errors
from dw.tasks.fit import fit_to_model, restore_to_source
from dw.tasks.pair_audio import pair_audio
from dw.tasks.video_utils import FrameList

SRC_W, SRC_H, SRC_FRAMES = 640, 480, 50
MODEL = dict(width=512, height=288, num_frames=57)


def smooth_frames(count=SRC_FRAMES, width=SRC_W, height=SRC_H):
    """A low-frequency float32 (count, h, w, 3) video in [0.1, 0.9]."""
    ys, xs = numpy.mgrid[0:height, 0:width].astype(numpy.float32)
    ys, xs = ys / height, xs / width
    frames = []
    for index in range(count):
        t = index / max(1, count - 1)
        frames.append(
            numpy.stack(
                [
                    0.5 + 0.4 * numpy.sin(2 * xs + t),
                    0.5 + 0.4 * numpy.cos(2 * ys - t),
                    0.5 + 0.4 * numpy.sin(xs + ys + 2 * t),
                ],
                axis=-1,
            )
        )
    return numpy.stack(frames).astype(numpy.float32)


def clip(count=SRC_FRAMES, width=SRC_W, height=SRC_H, fps=24):
    return AudioVideo(smooth_frames(count, width, height), None, None, fps=fps)


def fit(video=None, **overrides):
    arguments = dict(MODEL, mode="letterbox")
    arguments.update(overrides)
    return fit_to_model(clip() if video is None else video, **arguments)


def frames_of(video):
    return numpy.asarray(getattr(video, "frames", video))


def upscaled(frames, factor):
    return numpy.repeat(numpy.repeat(frames, factor, axis=1), factor, axis=2)


def mean_error(a, b):
    return float(numpy.abs(a - b).mean())


@pytest.mark.parametrize("mode", ["letterbox", "stretch", "crop"])
class TestFitShape:
    def test_fitted_video_has_the_model_shape_and_fps(self, mode):
        result = fit(mode=mode)
        assert frames_of(result["video"]).shape == (57, 288, 512, 3)
        assert frames_of(result["video"]).dtype == numpy.float32
        assert result["video"].fps == 24
        # An array a pipeline's video takes as it is, with no soundtrack
        assert isinstance(result["video"], FittedVideo)
        assert not hasattr(result["video"], "audio")

    def test_record_fields(self, mode):
        record = fit(mode=mode)["fit"]
        assert isinstance(record, JsonRecord)
        assert record["mode"] == mode
        assert (record["source_width"], record["source_height"]) == (640, 480)
        assert record["source_frames"] == 50
        assert (record["model_width"], record["model_height"]) == (512, 288)
        assert record["model_frames"] == 57
        assert set(record) >= {"content_box", "source_box"}


class TestBoxes:
    def test_letterbox_centres_the_content_on_black_bars(self):
        result = fit(mode="letterbox")
        assert result["fit"]["content_box"] == {"x": 64, "y": 0, "w": 384, "h": 288}
        assert result["fit"]["source_box"] == {"x": 0, "y": 0, "w": 640, "h": 480}
        frames = frames_of(result["video"])
        assert (frames[:, :, :64] == 0).all()
        assert (frames[:, :, 448:] == 0).all()
        assert frames[:, :, 64:448].mean() > 0.2

    def test_stretch_fills_the_frame(self):
        record = fit(mode="stretch")["fit"]
        assert record["content_box"] == {"x": 0, "y": 0, "w": 512, "h": 288}
        assert record["source_box"] == {"x": 0, "y": 0, "w": 640, "h": 480}

    def test_crop_keeps_the_centre_of_the_source(self):
        record = fit(mode="crop")["fit"]
        assert record["source_box"] == {"x": 0, "y": 60, "w": 640, "h": 360}
        assert record["content_box"] == {"x": 0, "y": 0, "w": 512, "h": 288}


class TestRestore:
    def test_fit_path_with_traversal_is_refused(self):
        result = fit()
        with pytest.raises(SecurityError):
            restore_to_source(result["video"], "../fit.json")

    @pytest.mark.parametrize("mode", ["letterbox", "stretch"])
    def test_one_x_comes_back_at_the_source_size(self, mode):
        result = fit(mode=mode)
        restored = restore_to_source(result["video"], result["fit"])
        frames = frames_of(restored)
        assert frames.shape == (50, 480, 640, 3)
        assert restored.fps == 24
        assert restored.audio is None
        assert mean_error(frames, smooth_frames()) < 0.02

    @pytest.mark.parametrize("mode", ["letterbox", "stretch"])
    def test_two_x_restores_to_twice_the_source(self, mode):
        result = fit(mode=mode)
        big = AudioVideo(upscaled(frames_of(result["video"]), 2), None, None, fps=24)
        restored = restore_to_source(big, result["fit"])
        frames = frames_of(restored)
        assert frames.shape == (50, 960, 1280, 3)
        assert restored.fps == 24
        assert mean_error(frames[:, ::2, ::2], smooth_frames()) < 0.03

    def test_crop_restores_the_kept_part_at_one_x(self):
        result = fit(mode="crop")
        restored = restore_to_source(result["video"], result["fit"])
        frames = frames_of(restored)
        assert frames.shape == (50, 360, 640, 3)
        assert mean_error(frames, smooth_frames()[:, 60:420]) < 0.02

    def test_crop_restores_to_twice_the_kept_part_at_two_x(self):
        result = fit(mode="crop")
        big = AudioVideo(upscaled(frames_of(result["video"]), 2), None, None, fps=24)
        frames = frames_of(restore_to_source(big, result["fit"]))
        assert frames.shape == (50, 720, 1280, 3)
        assert mean_error(frames[:, ::2, ::2], smooth_frames()[:, 60:420]) < 0.03


class TestFrameHandling:
    def test_a_short_source_holds_its_last_frame_and_restores_short(self):
        result = fit(clip(10), num_frames=17)
        frames = frames_of(result["video"])
        assert frames.shape[0] == 17
        for index in range(10, 17):
            assert numpy.array_equal(frames[index], frames[9])
        assert not numpy.array_equal(frames[8], frames[9])
        assert result["fit"]["source_frames"] == 10
        restored = restore_to_source(result["video"], result["fit"])
        assert frames_of(restored).shape[0] == 10

    def test_a_long_source_is_cut_to_its_first_frames(self):
        result = fit(clip(50), num_frames=17, mode="stretch")
        assert frames_of(result["video"]).shape[0] == 17
        restored = restore_to_source(result["video"], result["fit"])
        # Only 17 frames came back from the model, so 17 come out
        assert frames_of(restored).shape[0] == 17

    def test_an_output_shorter_than_the_source_restores_to_its_own_length(self):
        result = fit(mode="stretch")
        short = AudioVideo(frames_of(result["video"])[:20], None, None, fps=24)
        restored = restore_to_source(short, result["fit"])
        assert frames_of(restored).shape == (20, 480, 640, 3)


class TestInputs:
    def test_a_list_of_pil_images(self):
        images = [
            Image.fromarray((f * 255).astype(numpy.uint8)) for f in smooth_frames(5)
        ]
        result = fit(images, num_frames=9)
        assert frames_of(result["video"]).shape == (9, 288, 512, 3)
        assert result["fit"]["source_frames"] == 5

    def test_a_uint8_array(self):
        array = (smooth_frames(5) * 255).astype(numpy.uint8)
        result = fit(array, num_frames=9)
        out = frames_of(result["video"])
        assert out.shape == (9, 288, 512, 3)
        assert 0.0 <= out.min() and out.max() <= 1.0
        assert out[:, :, 64:448].mean() > 0.2

    def test_a_frame_list_keeps_its_fps(self):
        frames = FrameList(
            Image.fromarray((f * 255).astype(numpy.uint8)) for f in smooth_frames(5)
        )
        frames.fps = 30
        assert fit(frames, num_frames=9)["video"].fps == 30

    def test_string_numbers_are_coerced(self):
        result = fit_to_model(clip(5), width="512", height="288", num_frames="9")
        assert frames_of(result["video"]).shape == (9, 288, 512, 3)


class TestRefusals:
    @pytest.mark.parametrize("name", ["width", "height", "num_frames"])
    @pytest.mark.parametrize("bad", [0, -8, 2.5, True, "abc"])
    def test_a_bad_size_names_the_argument(self, name, bad):
        with pytest.raises(ValueError, match=name):
            fit(**{name: bad})

    @pytest.mark.parametrize("mode", ["fill", "", None, 3])
    def test_an_unknown_mode(self, mode):
        with pytest.raises(ValueError, match="mode"):
            fit(mode=mode)

    def test_an_empty_video(self):
        with pytest.raises(ValueError, match="video"):
            fit(AudioVideo([], None, None, fps=24))

    def good_record(self):
        return dict(fit(mode="letterbox")["fit"])

    def restore(self, record, video=None):
        if video is None:
            video = AudioVideo(
                numpy.zeros((3, 288, 512, 3), numpy.float32), None, None, fps=24
            )
        return restore_to_source(video, record)

    def test_the_good_record_restores(self):
        assert frames_of(self.restore(self.good_record())).shape[0] == 3

    @pytest.mark.parametrize("record", [None, [1, 2], 5])
    def test_a_record_that_is_not_a_dict(self, record):
        with pytest.raises(ValueError, match="fit"):
            self.restore(record)

    def test_a_missing_field(self):
        record = self.good_record()
        del record["source_width"]
        with pytest.raises(ValueError, match="source_width"):
            self.restore(record)

    @pytest.mark.parametrize("value", ["640", 6.4, True, 0, -1, None])
    def test_a_field_of_the_wrong_type(self, value):
        record = self.good_record()
        record["model_frames"] = value
        with pytest.raises(ValueError, match="model_frames"):
            self.restore(record)

    def test_a_bad_mode(self):
        record = self.good_record()
        record["mode"] = "fill"
        with pytest.raises(ValueError, match="mode"):
            self.restore(record)

    @pytest.mark.parametrize(
        "box",
        [
            {"x": 400, "y": 0, "w": 384, "h": 288},
            {"x": 0, "y": 10, "w": 384, "h": 288},
            {"x": -1, "y": 0, "w": 384, "h": 288},
            {"x": 0, "y": 0, "w": 0, "h": 288},
            {"x": 0, "y": 0, "w": 384},
        ],
    )
    def test_a_box_outside_the_frame(self, box):
        record = self.good_record()
        record["content_box"] = box
        with pytest.raises(ValueError, match="content_box"):
            self.restore(record)

    def test_a_crop_box_outside_the_source(self):
        record = dict(fit(mode="crop")["fit"])
        record["source_box"] = {"x": 0, "y": 200, "w": 640, "h": 360}
        with pytest.raises(ValueError, match="source_box"):
            self.restore(record)

    def test_a_non_uniform_scale_names_both_sizes(self):
        video = AudioVideo(
            numpy.zeros((3, 300, 512, 3), numpy.float32), None, None, fps=24
        )
        with pytest.raises(ValueError, match=r"512x300.*512x288"):
            self.restore(self.good_record(), video)


class TestSavedRecord:
    def test_a_saved_json_path_restores(self, tmp_path, monkeypatch):
        import dw.locations as locations

        result = fit(mode="stretch")
        path = tmp_path / "fit.json"
        path.write_text(json.dumps(result["fit"]))
        # A tmp path is outside the media roots unless workflows are trusted
        monkeypatch.setattr(locations, "workflows_are_trusted", lambda: True)
        restored = restore_to_source(result["video"], str(path))
        assert frames_of(restored).shape == (50, 480, 640, 3)

    def test_an_untrusted_path_outside_the_roots_is_refused(
        self, tmp_path, monkeypatch
    ):
        import dw.locations as locations

        result = fit(mode="stretch")
        path = tmp_path / "fit.json"
        path.write_text(json.dumps(result["fit"]))
        monkeypatch.setattr(locations, "workflows_are_trusted", lambda: False)
        with pytest.raises(Exception, match="Refusing"):
            restore_to_source(result["video"], str(path))


class TestDownscale:
    """#602: `downscale` divides the model size, so a 2x upscaler's reference
    is fitted to half the output it is asked for."""

    def test_the_model_size_is_divided(self):
        result = fit(width=512, height=288, downscale=2)

        assert frames_of(result["video"]).shape[1:3] == (144, 256)
        record = result["fit"]
        assert (record["model_width"], record["model_height"]) == (256, 144)

    def test_restore_returns_the_source_size(self):
        result = fit(width=512, height=288, downscale=2)
        restored = restore_to_source(result["video"], result["fit"])

        assert frames_of(restored).shape[1:3] == (SRC_H, SRC_W)

    def test_the_default_is_no_downscale(self):
        record = fit(width=512, height=288)["fit"]
        assert (record["model_width"], record["model_height"]) == (512, 288)

    def test_a_width_not_divisible_names_width_only(self):
        with pytest.raises(ValueError) as raised:
            fit(width=512, height=288, downscale=3)
        message = str(raised.value)
        assert "'width' 512" in message and "'downscale' 3" in message
        assert "height" not in message and "288" not in message

    def test_a_height_not_divisible_names_height_only(self):
        with pytest.raises(ValueError) as raised:
            fit(width=515, height=288, downscale=5)
        message = str(raised.value)
        assert "'height' 288" in message and "'downscale' 5" in message
        assert "width" not in message and "515" not in message

    def test_both_sides_not_divisible_names_both(self):
        with pytest.raises(ValueError) as raised:
            fit(width=512, height=290, downscale=3)
        message = str(raised.value)
        assert "'width' 512" in message and "'height' 290" in message

    @pytest.mark.parametrize("bad", [0, -2, 1.5, True, "abc"])
    def test_a_bad_downscale_is_refused(self, bad):
        with pytest.raises(ValueError, match="downscale"):
            fit(downscale=bad)


class TestFittedVideo:
    def test_it_is_a_float32_array_with_its_rate(self):
        video = fit(clip(fps=30))["video"]

        assert isinstance(video, numpy.ndarray)
        assert video.dtype == numpy.float32
        assert video.fps == 30

    def test_a_slice_keeps_the_rate(self):
        video = fit(clip(fps=30))["video"]
        assert video[:4].fps == 30

    def test_pickling_keeps_the_rate(self):
        # The worker pickles a step's results across its queue
        import pickle

        video = fit(clip(fps=30))["video"]
        copy = pickle.loads(pickle.dumps(video))

        assert isinstance(copy, FittedVideo)
        assert copy.fps == 30
        assert numpy.array_equal(copy, video)


def _validate(arguments):
    workflow = {
        "steps": [
            {
                "name": "f",
                "task": {"command": "fit_to_model", "arguments": arguments},
            }
        ]
    }
    errors = task_argument_errors(workflow)
    return [(error["path"].rsplit(".", 1)[-1], error["message"]) for error in errors]


GOOD = {"video": "variable:v", "width": 512, "height": 288, "num_frames": 57}


class TestStaticValidation:
    def names(self, errors):
        return [name for name, _ in errors]

    def test_an_unknown_literal_mode(self):
        errors = _validate(dict(GOOD, mode="fill"))
        assert "mode" in self.names(errors), errors

    def test_width_zero(self):
        assert "width" in self.names(_validate(dict(GOOD, width=0)))

    def test_a_fractional_width(self):
        assert "width" in self.names(_validate(dict(GOOD, width=512.5)))

    @pytest.mark.parametrize("mode", ["variable:m", "previous_result:s.mode"])
    def test_a_reference_mode_is_silent(self, mode):
        assert not _validate(dict(GOOD, mode=mode))

    @pytest.mark.parametrize("mode", ["letterbox", "stretch", "crop"])
    def test_valid_literals_are_silent(self, mode):
        assert not _validate(dict(GOOD, mode=mode))

    def test_no_mode_is_silent(self):
        assert not _validate(GOOD)

    def test_a_size_downscale_does_not_divide(self):
        errors = _validate(dict(GOOD, downscale=3))
        assert self.names(errors) == ["downscale"], errors
        assert "'width' 512" in errors[0][1]
        assert "height" not in errors[0][1]

    def test_a_height_downscale_does_not_divide_names_height_only(self):
        errors = _validate(dict(GOOD, width=515, downscale=5))
        assert self.names(errors) == ["downscale"], errors
        assert "'height' 288" in errors[0][1]
        assert "width" not in errors[0][1] and "515" not in errors[0][1]

    @pytest.mark.parametrize("bad", [0, 1.5])
    def test_a_bad_literal_downscale(self, bad):
        assert "downscale" in self.names(_validate(dict(GOOD, downscale=bad)))

    @pytest.mark.parametrize("downscale", [2, "variable:d"])
    def test_a_dividing_or_reference_downscale_is_silent(self, downscale):
        assert not _validate(dict(GOOD, downscale=downscale))


class TestRealPath:
    def test_both_commands_through_the_task_dispatch_and_result_save(self, tmp_path):
        from dw.tasks.task import Task

        source = clip(12)
        fitted = Task({"command": "fit_to_model", "arguments": {}}, "cpu").run(
            dict(video=source, width=512, height=288, num_frames=17, mode="crop")
        )
        assert set(fitted) == {"video", "fit"}
        assert frames_of(fitted["video"]).shape == (17, 288, 512, 3)

        restored = Task({"command": "restore_to_source", "arguments": {}}, "cpu").run(
            dict(video=fitted["video"], fit=fitted["fit"])
        )
        assert frames_of(restored).shape == (12, 360, 640, 3)

        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(fitted)
        result.save(str(tmp_path), "wf-step.0")
        names = sorted(os.listdir(tmp_path), key=lambda n: n.endswith(".json"))
        assert [os.path.splitext(n)[1] for n in names] == [".mp4", ".json"]
        with open(tmp_path / names[1]) as handle:
            assert json.load(handle) == fitted["fit"]

    def test_a_crop_restore_is_saved_at_its_own_size(self, tmp_path):
        """640x360 is not a multiple of 16 high; the written file keeps it
        rather than growing to 640x368 (#631's bounce)."""
        from dw.media import video_shape

        fitted = fit(clip(12), num_frames=17, mode="crop")
        restored = restore_to_source(fitted["video"], fitted["fit"])
        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(restored)
        result.save(str(tmp_path), "wf-restore.0")
        (name,) = os.listdir(tmp_path)
        shape = video_shape(str(tmp_path / name))
        assert (shape["width"], shape["height"], shape["frame_count"]) == (
            640,
            360,
            12,
        )


def _validate_restore(arguments):
    workflow = {
        "steps": [
            {
                "name": "r",
                "task": {
                    "command": "restore_to_source",
                    "arguments": dict(
                        {"video": "variable:v", "fit": "variable:f"}, **arguments
                    ),
                },
            }
        ]
    }
    errors = task_argument_errors(workflow)
    return [(error["path"].rsplit(".", 1)[-1], error["message"]) for error in errors]


def model_output(fps=24, count=57):
    """What a model hands back: the fitted size, at the model's own rate."""
    return AudioVideo(
        numpy.zeros((count, 288, 512, 3), numpy.float32), None, None, fps=fps
    )


class TestRestoreFrameRate:
    """#1079: the record carries the source's rate, and `fps` chooses the
    restored clip's rate - omitted, the input's; "source", the record's; a
    number, that one. Frames are never added or dropped."""

    def test_the_record_carries_the_source_rate(self):
        assert fit(clip(fps=8))["fit"]["source_fps"] == 8.0

    def test_a_source_without_a_rate_records_none(self):
        images = [Image.new("RGB", (SRC_W, SRC_H)) for _ in range(5)]
        record = fit(images, num_frames=9)["fit"]
        assert "source_fps" in record and record["source_fps"] is None
        json.dumps(record)

    def test_source_carries_the_recorded_rate(self):
        record = fit(clip(fps=8))["fit"]
        restored = restore_to_source(model_output(24), record, fps="source")
        assert restored.fps == 8.0
        assert frames_of(restored).shape == (50, 480, 640, 3)

    def test_omitted_carries_the_inputs_rate(self):
        record = fit(clip(fps=8))["fit"]
        assert restore_to_source(model_output(24), record).fps == 24

    @pytest.mark.parametrize("fps", [12, 12.0, "12"])
    def test_a_number_carries_that_rate(self, fps):
        record = fit(clip(fps=8))["fit"]
        restored = restore_to_source(model_output(24), record, fps=fps)
        assert restored.fps == 12.0
        assert frames_of(restored).shape[0] == 50

    def test_an_old_record_without_the_field_restores(self):
        record = dict(fit(clip(fps=8))["fit"])
        del record["source_fps"]
        assert restore_to_source(model_output(24), record).fps == 24
        # "source" with nothing recorded falls back to the input's rate
        assert restore_to_source(model_output(24), record, fps="source").fps == 24

    def test_a_record_with_no_rate_falls_back_to_the_input(self):
        record = dict(fit(clip(fps=8))["fit"], source_fps=None)
        assert restore_to_source(model_output(24), record, fps="source").fps == 24

    @pytest.mark.parametrize("bad", [0, -1, "sorce", "inf", "nan", True])
    def test_a_bad_fps_is_refused_at_run_time(self, bad):
        record = fit(clip(fps=8))["fit"]
        with pytest.raises(ValueError, match="fps"):
            restore_to_source(model_output(24), record, fps=bad)

    @pytest.mark.parametrize("bad", ["8", 0, -8, True])
    def test_a_bad_recorded_rate_is_refused(self, bad):
        record = dict(fit(clip(fps=8))["fit"], source_fps=bad)
        with pytest.raises(ValueError, match="source_fps"):
            restore_to_source(model_output(24), record, fps="source")

    @pytest.mark.parametrize("bad", [0, -1, "sorce", "inf"])
    def test_a_bad_fps_is_refused_statically(self, bad):
        errors = _validate_restore({"fps": bad})
        assert [name for name, _ in errors] == ["fps"], errors

    @pytest.mark.parametrize(
        "fps", ["source", 12, 23.976, "variable:frame_rate", "previous_result:s.fps"]
    )
    def test_a_good_or_deferred_fps_is_silent(self, fps):
        assert not _validate_restore({"fps": fps})

    def test_no_fps_is_silent(self):
        assert not _validate_restore({})

    def test_an_eight_fps_source_is_saved_at_eight(self, tmp_path):
        """The real path: both commands through the task dispatch, the
        model's 24 fps output restored under "source", written and probed."""
        from dw.media import video_shape
        from dw.tasks.task import Task

        fitted = Task({"command": "fit_to_model", "arguments": {}}, "cpu").run(
            dict(video=clip(12, fps=8), width=512, height=288, num_frames=17)
        )
        restored = Task({"command": "restore_to_source", "arguments": {}}, "cpu").run(
            dict(video=model_output(24, 17), fit=fitted["fit"], fps="source")
        )
        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(restored)
        result.save(str(tmp_path), "wf-restore.0")
        (name,) = os.listdir(tmp_path)
        shape = video_shape(str(tmp_path / name))
        assert shape["fps"] == pytest.approx(8.0)
        assert (shape["width"], shape["height"], shape["frame_count"]) == (
            640,
            480,
            12,
        )


class TestShotsSurviveTheRoundTrip:
    """A joined cut put through a model keeps its cuts: the output is one
    frame per source frame, whatever the model rendered between (#2212)."""

    SHOTS = [
        shot_record("shot@dodge", 0, 29, 0, 58000, segment_file="seg1.mp4"),
        shot_record("shot@pounce", 29, 21, 58000, 42000, hard_cut=True),
    ]

    def _cut_on_disk(self, tmp_path):
        """A real video file with the run manifest that records its shots."""
        path = tmp_path / "cut.mp4"
        export_to_video(list(smooth_frames(width=64, height=48)), str(path), fps=24)
        manifest = {
            "steps": [{"name": "cut", "files": ["cut.mp4"], "shots": self.SHOTS}]
        }
        (tmp_path / MANIFEST_FILE_NAME).write_text(json.dumps(manifest))
        return str(path)

    def test_a_cut_files_shots_reach_the_paired_output(self, tmp_path):
        fitted = fit_to_model(
            self._cut_on_disk(tmp_path),
            width=128,
            height=96,
            num_frames=57,
            downscale=2,
        )
        # The record goes to disk and back as JSON
        record = json.loads(json.dumps(fitted["fit"]))
        model_out = AudioVideo(
            numpy.zeros((57, 96, 128, 3), numpy.float32), None, None, fps=24
        )

        restored = restore_to_source(model_out, record)
        paired = pair_audio(
            restored, numpy.zeros((2, 100000), numpy.float32), 48000, fit="video"
        )

        assert [
            (s["name"], s["start_frame"], s["num_frames"]) for s in paired.shots
        ] == [
            ("shot@dodge", 0, 29),
            ("shot@pounce", 29, 21),
        ]
        assert paired.shots[1]["hard_cut"] is True
        assert paired.shots[1]["start_sample"] == 58000
        assert "segment_file" not in paired.shots[0]

    def test_a_source_cut_short_clips_its_shots(self):
        video = clip()
        video.shots = self.SHOTS
        record = fit(video, num_frames=33)["fit"]
        restored = restore_to_source(model_output(count=33), record)
        assert [(s["start_frame"], s["num_frames"]) for s in restored.shots] == [
            (0, 29),
            (29, 4),
        ]

    def test_a_source_without_shots_stays_without(self):
        record = fit()["fit"]
        assert "source_shots" not in record
        assert restore_to_source(model_output(57), record).shots is None

    def test_a_bad_shot_list_in_a_record_is_refused(self):
        record = dict(fit()["fit"], source_shots=[{"name": "a"}])
        with pytest.raises(ValueError, match="source_shots"):
            restore_to_source(model_output(57), record)
