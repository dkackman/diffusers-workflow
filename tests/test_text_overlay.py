"""Tests for the text_overlay task: text over a still or a whole clip (#2189)."""

import os
import shutil
from fractions import Fraction
from unittest.mock import patch

import av
import matplotlib
import numpy
import pytest
import torch
from PIL import Image

from dw.events import RunContext
from dw.media_types import AudioVideo
from dw.introspection import describe_task
from dw.location_checks import location_errors
from dw.locations import TASK_MEDIA_ARGUMENTS
from dw.runs import activate_output_root, deactivate_output_root
from dw.security import InvalidInputError
from dw.step_cache import step_cache
from dw.task_domains import task_argument_errors
from dw.tasks import text_overlay as text_overlay_module
from dw.tasks.task import Task
from dw.tasks.text_overlay import text_overlay
from dw.trust import TRUST_WORKFLOWS_ENV_VAR
from dw.workflow import Workflow

DEJAVU = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
WIDTH, HEIGHT = 640, 360
GREY = (90, 90, 90)
TITLE = "The Long Way Home\nChapter One"


def _still(size=(WIDTH, HEIGHT), color=GREY):
    return Image.new("RGB", size, color)


def _clip(count=4, **kwargs):
    audio = numpy.full((2, 400), 0.25, dtype=numpy.float32)
    frames = [_still(color=(40 * index, 90, 90)) for index in range(count)]
    return AudioVideo(frames, audio, 100, fps=12, **kwargs)


def _run(media, **arguments):
    task = Task({"command": "text_overlay", "arguments": {}}, "cpu")
    return task.run({"media": media, "text": TITLE, **arguments})


def _changed(before, after):
    """The box of every pixel that differs: (left, top, right, bottom)."""
    before = numpy.asarray(before.convert("RGB")).astype(int)
    after = numpy.asarray(after.convert("RGB")).astype(int)
    ys, xs = numpy.nonzero(numpy.any(before != after, axis=2))
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _errors(**arguments):
    step = {
        "name": "title",
        "task": {
            "command": "text_overlay",
            "arguments": {"media": "asset:a.png", "text": TITLE, **arguments},
        },
    }
    return task_argument_errors({"id": "overlay", "steps": [step]})


class TestPlacement:
    @pytest.mark.parametrize(
        "position, third",
        [("top", 0), ("center", 1), ("bottom", 2), ("lower_third", 2)],
    )
    @pytest.mark.parametrize("font_size", [None, 20])
    def test_each_position_keeps_the_text_in_its_third(
        self, position, third, font_size
    ):
        still = _still()
        _, top, _, bottom = _changed(
            still, _run(still, position=position, font_size=font_size)
        )
        assert top >= third * HEIGHT / 3 - 1
        assert bottom <= (third + 1) * HEIGHT / 3 + 1

    def test_top_and_bottom_sit_on_the_margin(self):
        still = _still()
        top = _changed(still, _run(still, position="top", font_size=20))[1]
        bottom = _changed(still, _run(still, position="bottom", font_size=20))[3]
        assert abs(top - 0.05 * HEIGHT) <= 1
        assert abs(bottom - 0.95 * HEIGHT) <= 1

    @pytest.mark.parametrize(
        "position, middle", [("center", 0.5), ("lower_third", (2 / 3 + 0.95) / 2)]
    )
    def test_center_and_lower_third_sit_in_the_middle_of_their_region(
        self, position, middle
    ):
        still = _still()
        _, top, _, bottom = _changed(
            still, _run(still, position=position, font_size=20)
        )
        assert abs((top + bottom) / 2 - middle * HEIGHT) <= 1.5

    def test_align_puts_the_block_on_its_side(self):
        still = _still()
        boxes = {
            align: _changed(still, _run(still, align=align, font_size=20))
            for align in ("left", "center", "right")
        }
        assert abs(boxes["left"][0] - 0.05 * WIDTH) <= 1
        assert abs(boxes["right"][2] - 0.95 * WIDTH) <= 1
        assert abs((boxes["center"][0] + boxes["center"][2]) / 2 - WIDTH / 2) <= 1.5

    def test_a_box_holds_the_text_and_ignores_the_margin(self):
        still = _still()
        box = {"x": 0, "y": 0.1, "w": 0.4, "h": 0.3}
        left, top, right, bottom = _changed(
            still, _run(still, position=box, align="left", margin=0.3)
        )
        assert left <= 1 and right <= 0.4 * WIDTH + 1
        assert top >= 0.1 * HEIGHT - 1 and bottom <= 0.4 * HEIGHT + 1
        assert abs((top + bottom) / 2 - 0.25 * HEIGHT) <= 1.5


class TestBand:
    def test_a_frame_band_runs_edge_to_edge_and_the_rest_is_unchanged(self):
        still = _still()
        result = _run(still, band={"width": "frame"})
        assert result.size == still.size
        left, top, right, bottom = _changed(still, result)
        assert (left, right) == (0, WIDTH)
        assert top >= 2 * HEIGHT / 3 - 1 and bottom <= 0.95 * HEIGHT + 1
        # Black at the default 0.6 leaves 0.4 of the grey
        assert result.getpixel((0, (top + bottom) // 2)) == (36, 36, 36)
        ink = numpy.asarray(result)[top:bottom].max()
        assert ink > 250

    def test_a_text_band_hugs_the_text_by_its_padding(self):
        still = _still()
        arguments = {"font_size": 20, "position": "center"}
        text = _changed(still, _run(still, **arguments))
        band = _changed(still, _run(still, band={"padding": 0.05}, **arguments))
        for side in range(4):
            assert abs(abs(band[side] - text[side]) - 0.05 * HEIGHT) <= 1.5

    def test_the_padding_counts_towards_the_fit(self):
        still = _still()
        _, top, _, bottom = _changed(still, _run(still, band={"padding": 0.08}))
        assert bottom - top <= (0.95 - 2 / 3) * HEIGHT + 1

    def test_colour_and_opacity(self):
        result = _run(
            _still(), band={"color": "#ff0000", "opacity": 1, "width": "frame"}
        )
        assert result.getpixel((0, 290)) == (255, 0, 0)

    def test_an_opacity_of_zero_draws_only_the_text(self):
        still = _still()
        left = _changed(still, _run(still, band={"opacity": 0, "width": "frame"}))[0]
        assert left > 0


class TestTheText:
    def test_omitted_font_size_fits_a_long_line(self):
        still = _still()
        left, _, right, _ = _changed(still, _run(still, text="A long title " * 12))
        assert left >= 0.05 * WIDTH - 1 and right <= 0.95 * WIDTH + 1

    def test_overflow_names_the_text_and_its_room(self):
        with pytest.raises(ValueError, match=r"block is \d+x\d+ px.*room for 576x102"):
            _run(_still(), font_size=200)

    def test_no_room_even_at_size_one(self):
        with pytest.raises(ValueError, match="even at size 1"):
            _run(_still(), band={"padding": 0.5})

    def test_alpha_in_the_colour_is_honoured(self):
        still = _still(color=(0, 0, 0))
        full = numpy.asarray(_run(still, color="#ffffff")).max()
        half = numpy.asarray(_run(still, color="#ffffff80")).max()
        assert full == 255 and 126 <= half <= 130

    def test_edges_never_go_darker_than_both_colours(self):
        """An antialiased edge is a mix of the ink and the picture, with none
        of the transparent layer's black in it."""
        assert numpy.asarray(_run(_still())).min() >= 90

    @pytest.mark.parametrize("text", ["", "  \n ", None, 2049])
    def test_empty_text_is_refused(self, text):
        with pytest.raises(ValueError, match="needs 'text'"):
            _run(_still(), text=text)
        assert "needs 'text'" in _errors(text=text)[0]["message"]


class TestPictures:
    def test_the_source_is_not_modified(self):
        still = _still()
        _run(still, band={})
        assert still.tobytes() == _still().tobytes()

    def test_transparency_is_kept_outside_the_text(self):
        still = Image.new("RGBA", (WIDTH, HEIGHT), (10, 20, 30, 0))
        still.paste((200, 100, 50, 128), (0, 0, WIDTH, 100))
        result = _run(still, band={"width": "frame"})
        assert result.mode == "RGBA"
        before, after = numpy.asarray(still), numpy.asarray(result)
        assert numpy.array_equal(before[:230], after[:230])
        # The text shows where the picture itself was see-through
        assert after[240:342, :, 3].max() == 255

    @pytest.mark.parametrize("mode", ["L", "P", "CMYK"])
    def test_another_mode_comes_back_rgb(self, mode):
        result = _run(_still().convert(mode))
        assert result.mode == "RGB" and result.size == (WIDTH, HEIGHT)

    def test_a_file_is_read(self, tmp_path):
        path = tmp_path / "still.png"
        _still().save(path)
        assert _run(str(path)).size == (WIDTH, HEIGHT)


class TestClips:
    def test_every_frame_carries_the_text_and_the_clip_is_kept(self):
        clip = _clip(shots=[(0, 2), (2, 2)])
        before = [frame.tobytes() for frame in clip.frames]
        result = _run(clip, band={"width": "frame"})
        assert isinstance(result, AudioVideo)
        assert len(result.frames) == 4
        boxes = {
            _changed(old, new)
            for old, new in zip(clip.frames, result.frames, strict=True)
        }
        assert len(boxes) == 1
        assert (result.fps, result.sample_rate) == (12, 100)
        assert numpy.array_equal(result.audio, clip.audio)
        assert result.shots == clip.shots
        assert not getattr(result, "silent_by_design", False)
        assert [frame.tobytes() for frame in clip.frames] == before

    def test_a_clip_silent_by_design_stays_marked(self):
        clip = _clip()
        clip.silent_by_design = True
        assert _run(clip).silent_by_design is True

    def test_the_layer_is_drawn_once(self):
        from PIL import ImageDraw

        real = ImageDraw.ImageDraw.multiline_text
        with patch.object(
            ImageDraw.ImageDraw, "multiline_text", autospec=True, side_effect=real
        ) as draw:
            _run(_clip())
        assert draw.call_count == 1


class TestFont:
    @pytest.fixture
    def roots(self, tmp_path, monkeypatch):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")
        shutil.copy(DEJAVU, tmp_path / "title.ttf")
        token = activate_output_root(str(tmp_path))
        yield tmp_path
        deactivate_output_root(token)

    def test_a_font_file_is_used(self, roots):
        font = str(roots / "title.ttf")
        still = _still()
        drawn = _run(still, font=font, font_size=20)
        assert drawn.tobytes() != _run(still, font_size=20).tobytes()

    @pytest.mark.parametrize("font", ["Arial", "https://example.com/a.ttf"])
    def test_a_name_or_url_is_refused_at_both(self, roots, font):
        with pytest.raises((ValueError, InvalidInputError)):
            _run(_still(), font=font)
        step = {"task": {"command": "text_overlay", "arguments": {"font": font}}}
        located = location_errors(
            {"steps": [{"name": "t", **step}]}, base_dir=str(roots)
        )
        assert located or _errors(font=font)

    def test_font_is_a_media_argument(self):
        assert set(TASK_MEDIA_ARGUMENTS["text_overlay"]) == {"media", "font"}


BAD = [
    ("position", "middle", "top"),
    ("position", None, "top"),
    ("position", {"x": 10, "y": 20, "w": 300, "h": 90}, "not in pixels"),
    ("position", {"x": 0.6, "y": 0, "w": 0.5, "h": 0.5}, "runs off the frame"),
    ("position", {"x": 0, "y": 0, "w": 0, "h": 0.5}, "above 0"),
    ("position", {"x": 0, "y": 0, "w": 1}, "exactly the keys"),
    ("position", {"x": None, "y": 0, "w": 1, "h": 1}, "position.x"),
    ("position", {"x": "left", "y": 0, "w": 1, "h": 1}, "position.x"),
    ("band", {"colour": "red"}, "'colour'"),
    ("band", {"color": "blurple"}, "band.color"),
    ("band", {"opacity": 1.5}, "band.opacity"),
    ("band", {"padding": "wide"}, "band.padding"),
    ("band", {"width": "full"}, "band.width"),
    ("band", True, "'band'"),
    ("color", "blurple", "'color'"),
    ("align", "middle", "'align'"),
    ("margin", 0.4, "'margin'"),
    ("margin", 2, "'margin'"),
    ("font_size", 0, "'font_size'"),
    ("line_spacing", 0, "'line_spacing'"),
    ("margin", -0.1, "'margin'"),
    ("start_seconds", -1, "'start_seconds'"),
    ("end_seconds", -1, "'end_seconds'"),
    ("end_seconds", 0, "'end_seconds'"),
    ("fade_seconds", -0.5, "'fade_seconds'"),
]


class TestRefusals:
    @pytest.mark.parametrize("argument, value, words", BAD)
    def test_validate_and_the_run_say_the_same(self, argument, value, words):
        errors = _errors(**{argument: value})
        assert [e["path"].rsplit(".", 1)[-1] for e in errors] == [argument]
        assert words in errors[0]["message"]
        with pytest.raises(ValueError) as raised:
            _run(_still(), **{argument: value})
        assert str(raised.value) in errors[0]["message"]

    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"band": {}},
            {"band": None, "font_size": 24, "margin": 0.3},
            {"position": "center", "margin": 0.4},
            {"position": {"x": 0.7, "y": 0.1, "w": 0.3, "h": 0.9}},
            {"position": "variable:where", "band": "variable:band"},
            {"position": {"x": "variable:x", "y": 0, "w": 0.5, "h": 0.5}},
            {"band": {"color": "variable:ink", "opacity": "variable:o"}},
            {"text": "variable:title", "color": "variable:ink"},
            {"start_seconds": 1, "end_seconds": 3, "fade_seconds": 1},
            {"start_seconds": 9, "fade_seconds": 60},
            {"start_seconds": "variable:from", "end_seconds": 1},
            {"start_seconds": None, "end_seconds": None},
        ],
    )
    def test_what_the_run_takes_or_decides_validates(self, arguments):
        assert _errors(**arguments) == []

    def test_a_direct_call_checks_too(self):
        with pytest.raises(ValueError, match="'position'"):
            text_overlay(_still(), TITLE, position="middle")


class TestTiming:
    """`_clip(24)` at 12 fps is 2 s long; frame n is on screen from n / 12."""

    BAND = {"color": "white", "opacity": 1, "width": "frame"}

    @staticmethod
    def _inked(clip, result):
        return [
            index
            for index, (before, after) in enumerate(zip(clip.frames, result.frames))
            if before.tobytes() != after.tobytes()
        ]

    @staticmethod
    def _dark(count=24, **kwargs):
        frames = [_still(color=(0, 0, 0)) for _ in range(count)]
        audio = numpy.full((2, 400), 0.25, dtype=numpy.float32)
        return AudioVideo(frames, audio, 100, **{"fps": 12, **kwargs})

    @pytest.mark.parametrize(
        "timing, first, stop",
        [
            ({"start_seconds": 0.5, "end_seconds": 1.5}, 6, 18),
            ({"start_seconds": 1}, 12, 24),
            ({"end_seconds": 1}, 0, 12),
            ({"start_seconds": 1, "end_seconds": 60}, 12, 24),
            # Between frames: the next frame is the first at or after the time
            ({"start_seconds": 0.51, "end_seconds": 1.49}, 7, 18),
            ({"start_seconds": 0.1, "end_seconds": 0.3, "fade_seconds": 0.1}, 2, 4),
            ({"fade_seconds": 1}, 0, 24),
            ({"start_seconds": "0.5", "end_seconds": "1.5"}, 6, 18),
        ],
    )
    def test_only_the_window_carries_the_text(self, timing, first, stop):
        clip = self._dark()
        result = _run(clip, **timing)
        assert self._inked(clip, result) == list(range(first, stop))
        for index, (before, after) in enumerate(zip(clip.frames, result.frames)):
            assert (after is before) == (not first <= index < stop)
        assert result.fps == 12
        assert numpy.array_equal(result.audio, clip.audio)

    def test_an_ntsc_rate_keeps_its_frames(self):
        clip = self._dark(60, fps=Fraction(30000, 1001))
        result = _run(clip, start_seconds=1, end_seconds=1.5)
        assert self._inked(clip, result) == list(range(30, 45))

    def test_the_fade_ramps_the_text_and_band_and_mirrors(self):
        """A white band on black reads the strength of each frame directly."""
        timing = {"start_seconds": 0.5, "end_seconds": 1.5, "fade_seconds": 1 / 3}
        result = _run(self._dark(), band=self.BAND, font_size=20, **timing)
        row = round((2 / 3 + 0.95) / 2 * HEIGHT)
        levels = [frame.getpixel((0, row))[0] / 255 for frame in result.frames[6:18]]
        ramp = [0.125, 0.375, 0.625, 0.875]
        expected = ramp + [1, 1, 1, 1] + ramp[::-1]
        assert levels == pytest.approx(expected, abs=0.005)

        text = _run(self._dark(), font_size=20, **timing)
        peaks = [numpy.asarray(frame).max() / 255 for frame in text.frames[6:18]]
        assert peaks == pytest.approx(expected, abs=0.005)

    def test_the_layer_is_still_drawn_once(self):
        with patch(
            "dw.tasks.text_overlay._draw_layer",
            side_effect=text_overlay_module._draw_layer,
        ) as draw:
            _run(self._dark(), fade_seconds=0.5)
        assert draw.call_count == 1

    def test_frames_of_another_mode_all_come_back_in_one(self):
        frames = [Image.new("L", (WIDTH, HEIGHT), 0) for _ in range(4)]
        result = _run(AudioVideo(frames, None, None, fps=4), start_seconds=0.5)
        assert {frame.mode for frame in result.frames} == {"RGB"}

    def test_two_overlays_give_two_texts(self):
        clip = self._dark()
        first = _run(clip, position="top", end_seconds=0.5)
        both = _run(first, position="bottom", start_seconds=1)
        assert self._inked(clip, both) == list(range(0, 6)) + list(range(12, 24))
        assert _changed(clip.frames[0], both.frames[0])[3] <= HEIGHT / 3 + 1
        assert _changed(clip.frames[12], both.frames[12])[1] >= 2 * HEIGHT / 3 - 1

    @pytest.mark.parametrize(
        "timing, argument, words",
        [
            ({"start_seconds": 1, "end_seconds": 1}, "end_seconds", "after"),
            ({"start_seconds": 1.5, "end_seconds": 1}, "end_seconds", "after"),
            (
                {"start_seconds": 0.5, "end_seconds": 1.5, "fade_seconds": 0.6},
                "fade_seconds",
                "at most 0.5",
            ),
            ({"end_seconds": 1, "fade_seconds": 0.6}, "fade_seconds", "at most 0.5"),
        ],
    )
    def test_a_bad_window_is_refused_at_both(self, timing, argument, words):
        (error,) = _errors(**timing)
        assert error["path"].rsplit(".", 1)[-1] == argument
        assert words in error["message"]
        with pytest.raises(ValueError) as raised:
            _run(self._dark(), **timing)
        assert str(raised.value) in error["message"]

    @pytest.mark.parametrize(
        "timing, words",
        [
            ({"start_seconds": 2}, "the clip is 2 s long"),
            ({"start_seconds": 5, "end_seconds": 6}, "the clip is 2 s long"),
            # The clip's end, not the one asked for, bounds the fades
            (
                {"start_seconds": 1, "end_seconds": 9, "fade_seconds": 1},
                "at most 0.5",
            ),
            ({"fade_seconds": 1.1}, "at most 1 "),
            ({"start_seconds": 0.51, "end_seconds": 0.52}, "no frame"),
            ({"start_seconds": 1.99}, "no frame"),
        ],
    )
    def test_what_only_the_clip_can_refuse(self, timing, words):
        with pytest.raises(ValueError, match=words):
            _run(self._dark(), **timing)

    @pytest.mark.parametrize(
        "timing", [{"start_seconds": 0}, {"end_seconds": 1}, {"fade_seconds": 0.5}]
    )
    def test_timing_needs_a_clip_with_a_rate(self, timing):
        with pytest.raises(ValueError, match="'media' is a still"):
            _run(_still(), **timing)
        with pytest.raises(ValueError, match="no frame rate"):
            _run(self._dark(fps=None), **timing)

    def test_get_task_states_the_margins_real_limits(self):
        parameters = {p["name"]: p for p in describe_task("text_overlay")["parameters"]}
        margin = parameters["margin"]
        assert "below 1/3" in margin["description"]
        assert "below 0.5 with position center" in margin["description"]
        assert "1.0" not in margin["range"]


def _write_clip(path):
    from diffusers.utils.export_utils import encode_video

    encode_video(
        [_still((320, 240)) for _ in range(12)],
        fps=8,
        output_path=str(path),
        audio=torch.full((2, 12000), 0.25),
        audio_sample_rate=8000,
    )


def _file_facts(path):
    """Frame count, rate, whether every frame is inked, and the sound's length."""
    with av.open(str(path)) as container:
        rate = float(container.streams.video[0].average_rate)
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    with av.open(str(path)) as container:
        sound = [f for f in container.decode(audio=0)]
    inked = all(int(frame.max()) > 200 for frame in frames)
    seconds = sum(f.samples / f.sample_rate for f in sound)
    return len(frames), rate, inked, seconds


class TestThroughAWorkflow:
    """The real path: validate, run and read back what was saved."""

    @pytest.fixture(autouse=True)
    def beside_the_media(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

    def _run_steps(self, tmp_path, steps):
        definition = {"id": "titles", "steps": steps}
        out = tmp_path / "out"
        workflow = Workflow(definition, str(out), str(tmp_path / "titles.json"))
        assert workflow.validation_errors({}) == []
        events = []
        step_cache.clear()
        try:
            workflow.run({}, context=RunContext(on_event=events.append))
        finally:
            files = sorted(p for p in out.rglob("*") if p.suffix in (".png", ".mp4"))
            self.saved = files
        return [e for e in events if e.get("event") == "warning"]

    @staticmethod
    def _overlay(media, content_type, **arguments):
        return {
            "name": "titled",
            "task": {
                "command": "text_overlay",
                "arguments": {
                    "media": media,
                    "text": "Way\nHome",
                    "band": {"width": "frame"},
                    **arguments,
                },
            },
            "result": {"content_type": content_type},
        }

    def test_a_still_is_saved_with_its_title(self, tmp_path):
        _still().save(tmp_path / "still.png")
        self._run_steps(tmp_path, [self._overlay("still.png", "image/png")])
        (path,) = self.saved
        with Image.open(path) as image:
            assert image.size == (WIDTH, HEIGHT)
            left, _, right, _ = _changed(_still(), image)
        assert (left, right) == (0, WIDTH)

    def test_a_clip_keeps_its_length_rate_and_sound(self, tmp_path):
        _write_clip(tmp_path / "clip.mp4")
        before = _file_facts(tmp_path / "clip.mp4")
        assert not before[2]
        self._run_steps(tmp_path, [self._overlay("clip.mp4", "video/mp4")])
        after = _file_facts(self.saved[0])
        assert after[:3] == (12, 8.0, True)
        assert after[3] == pytest.approx(before[3], abs=0.2)

    def test_a_timed_title_over_a_file_shows_only_in_its_window(self, tmp_path):
        """12 frames at 8 fps, titled from 0.5 s to 1 s: frames 4 to 7."""
        _write_clip(tmp_path / "clip.mp4")
        timing = {"start_seconds": 0.5, "end_seconds": 1}
        self._run_steps(tmp_path, [self._overlay("clip.mp4", "video/mp4", **timing)])
        with av.open(str(self.saved[0])) as container:
            peaks = [
                int(f.to_ndarray(format="rgb24").max())
                for f in container.decode(video=0)
            ]
        assert [n for n, peak in enumerate(peaks) if peak > 200] == [4, 5, 6, 7]
        before = _file_facts(tmp_path / "clip.mp4")
        after = _file_facts(self.saved[0])
        assert after[:2] == before[:2]
        assert after[3] == pytest.approx(before[3], abs=0.2)

    def test_a_clip_silent_on_purpose_saves_without_a_warning(self, tmp_path):
        _still((320, 240)).save(tmp_path / "still.png")
        held = {
            "name": "held",
            "task": {
                "command": "stills_to_video",
                "arguments": {"images": ["still.png"], "durations": 1, "fps": 8},
            },
        }
        overlay = self._overlay("previous_result:held", "video/mp4")
        warnings = self._run_steps(tmp_path, [held, overlay])
        assert _file_facts(self.saved[0])[:3] == (8, 8.0, True)
        assert warnings == []

    def test_text_too_big_names_both_sizes_and_saves_nothing(self, tmp_path):
        _still().save(tmp_path / "still.png")
        step = self._overlay("still.png", "image/png", font_size=300)
        with pytest.raises(Exception, match=r"300.*\d+"):
            self._run_steps(tmp_path, [step])
        assert self.saved == []
