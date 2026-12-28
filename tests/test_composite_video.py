"""composite_video: a matted clip over a new background (#2268). No GPU, no
model; the file tests encode and decode real clips."""

import json
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import dw.plan_downloads
from dw.media import decode_soundtrack, probe_metadata
from dw.media_types import AudioVideo
from dw.plan import build_plan
from dw.server.catalog_shape import input_kinds
from dw.tasks import background_remover
from dw.tasks import composite_video as module
from dw.tasks.composite_video import composite_video, refine_matte
from dw.tasks.task import Task
from dw.tasks.video_utils import frames_as_array, get_frame
from dw.validation import workflow_errors
from dw.workflow import Workflow
from dw.tasks.video_utils import VideoFileReference

SIZE = (48, 32)
RED, BLUE = (200, 30, 10), (10, 40, 220)


def picture(colour, size=SIZE):
    return Image.new("RGB", size, colour)


def clip(colours, fps=12, size=SIZE, audio=None, shots=None):
    rate = 8000 if audio is not None else None
    frames = [picture(colour, size) for colour in colours]
    return AudioVideo(frames, audio, rate, fps=fps, shots=shots)


def mattes(level, count, size=SIZE):
    return AudioVideo([Image.new("L", size, level)] * count, None, None, fps=12)


def half_matte(count, size=SIZE):
    """White on the left half, black on the right."""
    frame = np.zeros((size[1], size[0]), np.uint8)
    frame[:, : size[0] // 2] = 255
    return AudioVideo([Image.fromarray(frame)] * count, None, None, fps=12)


def pixels(result, index=0):
    return np.asarray(result.frames[index]).astype(int)


def write_mp4(path, colours, fps=12, size=SIZE, sound=False):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps, options={"crf": "1"})
        stream.codec_context.width, stream.codec_context.height = size
        stream.codec_context.pix_fmt = "yuv444p"
        track = container.add_stream("aac", rate=48000) if sound else None
        for colour in colours:
            frame = np.full((size[1], size[0], 3), colour, np.uint8)
            container.mux(
                stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24"))
            )
        container.mux(stream.encode())
        if track is not None:
            total = int(48000 * len(colours) / fps)
            wave = np.sin(np.arange(total) * 0.05).astype(np.float32)[None] * 0.5
            frame = av.AudioFrame.from_ndarray(wave, format="fltp", layout="mono")
            frame.sample_rate = 48000
            container.mux(track.encode(frame))
            container.mux(track.encode())
    return str(path)


@pytest.fixture
def warnings(monkeypatch):
    seen = []
    monkeypatch.setattr(module, "emit_warning", lambda message: seen.append(message))
    return seen


class TestThePixels:
    @pytest.mark.parametrize("level", [0, 255, 100])
    def test_the_matte_weighs_the_two_pixels(self, level):
        out = composite_video(clip([RED]), mattes(level, 1), background=picture(BLUE))
        weight = level / 255
        expected = [round(b + (f - b) * weight) for f, b in zip(RED, BLUE)]
        assert (pixels(out) == expected).all()

    def test_a_still_is_held_and_every_frame_keeps_its_own_actor(self):
        colours = [(i * 5, 0, 0) for i in range(40)]
        out = composite_video(
            clip(colours), half_matte(40), background=picture(BLUE), shrink=0, feather=0
        )
        assert len(out.frames) == 40
        for index in range(40):
            assert (pixels(out, index)[:, :24] == colours[index]).all()
            assert (pixels(out, index)[:, 24:] == BLUE).all()

    def test_a_background_clip_moves_and_a_longer_one_starts_at_its_start(self):
        under = [(0, i * 5, 0) for i in range(30)]
        out = composite_video(
            clip([RED] * 20), mattes(0, 20), background_clip=clip(under)
        )
        assert len(out.frames) == 20
        assert [tuple(pixels(out, i)[0, 0]) for i in range(20)] == under[:20]

    @pytest.mark.parametrize("as_clip", [False, True])
    def test_another_size_fills_and_is_cropped_about_the_centre(self, as_clip):
        # Twice as wide as needed: the green outer quarters are cut away
        wide = np.full((64, 192, 3), BLUE, np.uint8)
        wide[:, :44] = wide[:, -44:] = (0, 255, 0)
        image = Image.fromarray(wide)
        given = (
            {"background_clip": AudioVideo([image], None, None, fps=12)}
            if as_clip
            else {"background": image}
        )
        out = composite_video(clip([RED]), mattes(0, 1), **given)
        assert out.frames[0].size == SIZE
        assert np.abs(pixels(out) - BLUE).max() <= 1

    def test_shrink_and_feather_change_the_edge_and_zero_leaves_the_matte(self):
        matte = np.asarray(half_matte(1).frames[0])
        assert (refine_matte(matte, 0, 0) == matte).all()
        cut = refine_matte(matte, 3, 0)
        assert (cut[:, :21] == 255).all() and (cut[:, 21:] == 0).all()
        assert len(np.unique(refine_matte(matte, 0, 1.5))) > 2

    def test_a_large_shrink_is_the_one_minimum_it_stands_for(self):
        from PIL import ImageFilter

        noise = np.random.default_rng(0).integers(0, 256, (40, 50), np.uint8)
        whole = Image.fromarray(noise).filter(ImageFilter.MinFilter(11))
        assert (refine_matte(noise, 5, 0) == np.asarray(whole)).all()


class TestWhatIsCarried:
    def test_sound_shots_and_fps_come_from_the_foreground(self):
        audio = np.zeros((1, 2000), np.float32)
        shots = [{"name": "a", "start_frame": 0, "frame_count": 3}]
        source = clip([RED] * 3, fps=23.976, audio=audio, shots=shots)
        out = composite_video(source, mattes(255, 3), background=picture(BLUE))
        assert out.fps == 23.976
        assert out.audio is audio and out.sample_rate == 8000
        assert out.shots == shots

    def test_a_background_clips_sound_is_not_used(self):
        under = clip([BLUE] * 3, audio=np.zeros((1, 2000), np.float32))
        out = composite_video(clip([RED] * 3), mattes(255, 3), background_clip=under)
        assert out.audio is None and out.sample_rate is None

    def test_an_all_black_matte_gives_the_background_and_warns(self, warnings):
        out = composite_video(clip([RED]), mattes(0, 1), background=picture(BLUE))
        assert (pixels(out) == BLUE).all()
        assert len(warnings) == 1 and "background alone" in warnings[0]

    def test_a_seen_actor_does_not_warn(self, warnings):
        composite_video(clip([RED]), half_matte(1), background=picture(BLUE))
        assert warnings == []


class TestFiles:
    @pytest.mark.parametrize("sound", [True, False])
    def test_files_composite_with_the_foregrounds_sound(self, tmp_path, sound):
        source = write_mp4(tmp_path / "f.mp4", [RED] * 20, sound=sound)
        matte = write_mp4(tmp_path / "m.mp4", [(255,) * 3] * 10 + [(0,) * 3] * 10)
        still = tmp_path / "b.png"
        picture(BLUE).save(still)
        out = Task({"command": "composite_video"}, "cpu").run(
            {"foreground": source, "matte": matte, "background": str(still)}
        )
        assert len(out.frames) == 20 and out.fps == 12
        assert np.abs(pixels(out, 0) - RED).max() <= 6
        assert np.abs(pixels(out, 19) - BLUE).max() <= 6
        if sound:
            assert out.audio.shape[1] / out.sample_rate == pytest.approx(20 / 12)
        else:
            assert out.audio is None

    def test_a_files_recorded_shots_are_carried(self, tmp_path, monkeypatch):
        shots = [{"name": "a", "start_frame": 0, "frame_count": 3}]
        monkeypatch.setattr("dw.runs.shots_beside", lambda path: shots)
        source = write_mp4(tmp_path / "f.mp4", [RED] * 3)
        out = composite_video(source, mattes(255, 3), background=picture(BLUE))
        assert out.shots == shots

    def test_a_truncated_matte_is_refused_with_both_counts(self, tmp_path, monkeypatch):
        """A header that promises more frames than the file decodes to."""
        matte = write_mp4(tmp_path / "m.mp4", [(255,) * 3] * 18)
        whole = module._Clip.__init__

        def promising(self, value, name):
            whole(self, value, name)
            self.count = 20

        monkeypatch.setattr(module._Clip, "__init__", promising)
        with pytest.raises(ValueError, match="has 18 frames and 'foreground' has 20"):
            composite_video(clip([RED] * 20), matte, background=picture(BLUE))

    def test_a_background_clip_file(self, tmp_path):
        under = write_mp4(tmp_path / "b.mp4", [BLUE] * 25, size=(96, 64))
        out = composite_video(clip([RED] * 20), mattes(0, 20), background_clip=under)
        assert len(out.frames) == 20
        assert np.abs(pixels(out, 19) - BLUE).max() <= 6


GOOD = {"foreground": clip([RED] * 3), "matte": mattes(255, 3)}


class TestTheRunRefuses:
    @pytest.mark.parametrize(
        "change, named",
        [
            ({"matte": mattes(255, 5)}, ["'matte' has 5 frames", "has 3"]),
            ({"matte": mattes(255, 3, (40, 30))}, ["40x30", "48x32"]),
            ({"background": None}, ["'background'", "'background_clip'"]),
            ({"background_clip": clip([BLUE] * 3)}, ["both"]),
            ({"background": clip([BLUE] * 3)}, ["pass it as 'background_clip'"]),
            ({"background": "b.mp4"}, ["pass it as 'background_clip'"]),
            (
                {"background": None, "background_clip": picture(BLUE)},
                ["pass it as 'background' "],
            ),
            (
                {"background": None, "background_clip": "b.png"},
                ["pass it as 'background' "],
            ),
            ({"foreground": [picture(RED)] * 3}, ["no frame rate"]),
            ({"shrink": -1}, ["shrink"]),
            ({"shrink": 1.5}, ["shrink"]),
            ({"feather": -0.5}, ["feather"]),
            (
                {"background": None, "background_clip": clip([BLUE] * 3, fps=24)},
                ["24 fps", "12 fps"],
            ),
            (
                {"background": None, "background_clip": clip([BLUE] * 2)},
                ["has 2 frames", "has 3"],
            ),
        ],
    )
    def test_before_compositing(self, monkeypatch, change, named):
        monkeypatch.setattr(module, "_composited", lambda *a: pytest.fail("composited"))
        with pytest.raises(ValueError) as refused:
            composite_video(**{**GOOD, "background": picture(BLUE), **change})
        for words in named:
            assert words in str(refused.value)

    def test_a_steps_several_results_name_the_clip_to_pass(self):
        with pytest.raises(ValueError, match=r"not dict.*previous_result:<step>.video"):
            composite_video(
                clip([RED]), {"video": mattes(255, 1), "x": 1}, background=picture(BLUE)
            )


@pytest.fixture
def files(tmp_path, monkeypatch):
    """An asset folder of clips that fit each other and clips that do not."""
    folder = tmp_path / "assets"
    folder.mkdir()
    monkeypatch.setenv("DW_ASSET_DIR", str(folder))
    write_mp4(folder / "actor.mp4", [RED] * 6)
    write_mp4(folder / "matte.mp4", [(255,) * 3] * 6)
    write_mp4(folder / "short.mp4", [(255,) * 3] * 4)
    write_mp4(folder / "small.mp4", [(255,) * 3] * 6, size=(32, 32))
    write_mp4(folder / "fast.mp4", [BLUE] * 9, fps=24)
    write_mp4(folder / "long.mp4", [BLUE] * 9)
    picture(BLUE).save(folder / "still.png")
    return folder


def workflow(variables=None, **arguments):
    given = {
        "foreground": "asset:actor.mp4",
        "matte": "asset:matte.mp4",
        "background": "asset:still.png",
        **arguments,
    }
    given = {name: value for name, value in given.items() if value != "absent"}
    definition = {
        "id": "composite",
        "steps": [
            {
                "name": "composite",
                "task": {"command": "composite_video", "arguments": given},
                "result": {"content_type": "video/mp4"},
            }
        ],
    }
    if variables:
        definition["variables"] = variables
    return definition


def refusals(definition):
    return workflow_errors(Workflow(definition, "outputs", None))


class TestFramesWithoutTheirSound:
    """video_frames hands on a clip's picture and rate but not its sound."""

    SOUND = np.zeros((1, 2000), np.float32)

    @pytest.mark.parametrize("as_array", [True, False])
    def test_they_are_refused_before_compositing(self, monkeypatch, as_array):
        monkeypatch.setattr(module, "_composited", lambda *a: pytest.fail("composited"))
        source = clip([RED] * 3, audio=self.SOUND)
        if as_array:
            source.frames = np.stack([np.asarray(frame) for frame in source.frames])
        # The worker pickles a step's results across its queue
        frames = pickle.loads(pickle.dumps(frames_as_array(source)))
        with pytest.raises(ValueError, match="video_frames.*pass the clip itself"):
            composite_video(frames, mattes(255, 3), background=picture(BLUE))

    def test_a_silent_clips_frames_lost_nothing(self):
        frames = frames_as_array(clip([RED] * 3))
        out = composite_video(frames, mattes(255, 3), background=picture(BLUE))
        assert out.fps == 12 and out.audio is None

    def test_pair_audio_puts_the_sound_back(self):
        frames = frames_as_array(clip([RED] * 3, audio=self.SOUND))
        paired = Task({"command": "pair_audio"}, "cpu").run(
            {"video": frames, "audio": self.SOUND, "sample_rate": 8000}
        )
        out = composite_video(paired, mattes(255, 3), background=picture(BLUE))
        assert out.audio is not None

    def test_a_workflow_from_a_file_is_refused(self, files, tmp_path):
        write_mp4(files / "talking.mp4", [RED] * 6, sound=True)
        definition = workflow(foreground="previous_result:frames")
        definition["steps"].insert(
            0,
            {
                "name": "frames",
                "task": {
                    "command": "video_frames",
                    "arguments": {"video": "asset:talking.mp4"},
                },
                "result": {"content_type": "video/mp4", "save": False},
            },
        )
        with pytest.raises(Exception, match="left their clip's sound behind"):
            Workflow(definition, str(tmp_path / "out"), "").run({})


class TestTheSavedFile:
    def test_its_sound_matches_the_foregrounds(self, files, tmp_path):
        source = write_mp4(files / "talking.mp4", [RED] * 24, sound=True)
        write_mp4(files / "matte24.mp4", [(255,) * 3] * 24)
        out = tmp_path / "out"
        Workflow(
            workflow(foreground="asset:talking.mp4", matte="asset:matte24.mp4"),
            str(out),
            "",
        ).run({})
        (saved,) = out.rglob("*.mp4")
        assert probe_metadata(str(saved))["frame_count"] == 24
        sound, rate = decode_soundtrack(str(saved))
        original, original_rate = decode_soundtrack(source)
        assert rate == original_rate
        # Re-encoded, so near and in step rather than identical. The coder
        # pads its last block, so the ends are left out
        inner = slice(4096, 2 * rate - 4096)
        gap = sound[0, inner] - original[0, inner]
        assert np.abs(gap).max() < 0.02 < np.abs(original[0, inner]).max()


class TestValidate:
    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"background": None, "background_clip": "asset:long.mp4"},
            {"background": "absent", "background_clip": "asset:long.mp4"},
            {"shrink": 0, "feather": 0.5},
        ],
    )
    def test_clips_that_fit_pass(self, files, arguments):
        assert refusals(workflow(**arguments)) == []

    @pytest.mark.parametrize(
        "arguments, argument, named",
        [
            ({"matte": "asset:short.mp4"}, "matte", ["4 frames", "has 6"]),
            ({"matte": "asset:small.mp4"}, "matte", ["32x32", "48x32"]),
            ({"background": None}, "background", ["needs a background"]),
            ({"background": "absent"}, "background", ["needs a background"]),
            ({"background_clip": "asset:long.mp4"}, "background_clip", ["both"]),
            (
                {"background": "asset:long.mp4"},
                "background",
                ["pass it as 'background_clip' instead"],
            ),
            (
                {"background": "absent", "background_clip": "asset:still.png"},
                "background_clip",
                ["pass it as 'background' instead"],
            ),
            (
                {"background": "absent", "background_clip": "asset:fast.mp4"},
                "background_clip",
                ["24 fps", "12 fps"],
            ),
            (
                {"background": "absent", "background_clip": "asset:short.mp4"},
                "background_clip",
                ["4 frames", "has 6"],
            ),
            ({"foreground": "asset:still.png"}, "foreground", ["not a still"]),
            ({"matte": "asset:still.png"}, "matte", ["not a still"]),
            ({"shrink": -1}, "shrink", ["-1"]),
            ({"shrink": 1.5}, "shrink", ["1.5"]),
            ({"feather": -1}, "feather", ["-1"]),
        ],
    )
    def test_a_refusal_names_its_argument(self, files, arguments, argument, named):
        errors = refusals(workflow(**arguments))
        assert len(errors) == 1, errors
        assert errors[0]["path"].endswith(argument)
        for words in named:
            assert words in errors[0]["message"]

    def test_a_clip_fed_by_a_variable_names_it(self, files):
        errors = refusals(workflow({"mask": "asset:short.mp4"}, matte="variable:mask"))
        assert [error.get("variable") for error in errors] == ["mask"]

    def test_the_run_says_the_same_sentence(self, files):
        (error,) = refusals(workflow(matte="asset:short.mp4"))
        with pytest.raises(ValueError) as refused:
            composite_video(
                str(files / "actor.mp4"),
                str(files / "short.mp4"),
                background=picture(BLUE),
            )
        assert str(refused.value) in error["message"]

    def test_the_run_refuses_a_still_file_as_the_matte(self, files):
        still = str(files / "still.png")
        with pytest.raises(ValueError, match="'matte' as a video, not a still"):
            composite_video(clip([RED]), still, background=picture(BLUE))

    def test_an_earlier_steps_clip_waits_for_the_run(self, files):
        definition = workflow(matte="previous_result:matte")
        definition["steps"].insert(
            0,
            {
                "name": "matte",
                "task": {
                    "command": "matte_video",
                    "arguments": {"video": "asset:actor.mp4"},
                },
                "result": {"content_type": "video/mp4"},
            },
        )
        assert refusals(definition) == []


def test_the_catalog_reads_this_commands_media_and_not_a_colour():
    variables = {name: None for name in ("f", "m", "b", "c")}
    arguments = {
        "foreground": "variable:f",
        "matte": "variable:m",
        "background": "variable:b",
        "background_clip": "variable:c",
    }
    step = {"task": {"command": "composite_video", "arguments": arguments}}
    assert input_kinds([step], variables) == {
        "f": "video", "m": "video", "b": "image", "c": "video",
    }  # fmt: skip
    card = {"task": {"command": "text_card", "arguments": {"background": "variable:b"}}}
    assert "b" not in input_kinds([card], variables)


class TestTheTemplate:
    """templates/composite-video (#2269): matte, then composite, in one run."""

    TEMPLATE = (
        Path(__file__).resolve().parent.parent
        / "workflows"
        / "templates"
        / "composite-video.json"
    )
    BACKGROUNDS = [
        {"background": "asset:still.png"},
        {"background": None, "background_clip": "asset:long.mp4"},
    ]

    @pytest.fixture
    def ben3(self, monkeypatch):
        """BEN3's session, answering that the left half is the subject."""

        class LeftHalf:
            def run(self, outputs, feeds):
                mask = np.zeros((1, 1, 16, 16), np.float32)
                mask[..., :8] = 1.0
                return [mask, np.array([[0.9]], np.float32)]

            def get_providers(self):
                return ["CPUExecutionProvider"]

        monkeypatch.setattr(
            background_remover, "ben3_session", lambda *_, **__: LeftHalf()
        )

    def template(self, output):
        return Workflow(json.loads(self.TEMPLATE.read_text()), str(output), "")

    @pytest.mark.parametrize("background", BACKGROUNDS)
    def test_it_validates_with_either_background(self, files, tmp_path, background):
        given = {"video": "asset:actor.mp4", **background}
        assert not workflow_errors(self.template(tmp_path), given)

    @pytest.mark.parametrize("background", BACKGROUNDS)
    def test_a_run_saves_the_matte_and_the_composite_with_sound(
        self, files, tmp_path, ben3, background
    ):
        write_mp4(files / "talking.mp4", [RED] * 6, sound=True)
        out = tmp_path / "out"
        self.template(out).run({"video": "asset:talking.mp4", **background})
        (matte,) = out.rglob("intermediate/*.mp4")
        (composite,) = out.rglob("final/*.mp4")
        assert probe_metadata(str(matte))["frame_count"] == 6
        assert decode_soundtrack(str(composite)) is not None
        shown = np.asarray(get_frame(VideoFileReference(str(composite)), 3)).astype(int)
        # The actor on the left, the new background on the right
        assert np.abs(shown[16, 6] - RED).max() < 40
        assert np.abs(shown[16, 42] - BLUE).max() < 40


@pytest.mark.parametrize("name, clip", [("composite-video", 0.5), ("matte-video", 0.4)])
def test_the_matting_templates_are_priced(files, tmp_path, name, clip):
    """matte_video runs a model, so it declares no rate and the template does."""
    path = TestTheTemplate.TEMPLATE.with_name(f"{name}.json")
    candidate = Workflow(json.loads(path.read_text()), str(tmp_path), "")
    given = {"video": "asset:actor.mp4"}
    if name == "composite-video":
        given["background"] = "asset:still.png"
    with patch.object(dw.plan_downloads, "scan_models", return_value={"repos": []}):
        plan = build_plan(candidate, given, device="cuda", lookup_sizes=False)
    assert plan["estimate"]["minutes"] == clip
    assert "unpriced_reason" not in plan["estimate"]
