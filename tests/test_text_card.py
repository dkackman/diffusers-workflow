"""Tests for the text_card task: a title or chapter card as an image (#2054)."""

import os
import shutil
from unittest.mock import patch

import matplotlib
import numpy
import pytest
from PIL import Image

from dw.location_checks import location_errors
from dw.locations import (
    LOCAL_ONLY_TASK_ARGUMENTS,
    TASK_MEDIA_ARGUMENTS,
    TASK_RESULT_KINDS,
)
from dw.security import (
    ALLOWED_FONT_EXTENSIONS,
    FONT_RULE,
    InvalidInputError,
    PathTraversalError,
)
from dw.task_domains import task_argument_errors
from dw.tasks.task import Task
from dw.tasks.text_card import load_font_path, text_card
from dw.trust import TRUST_WORKFLOWS_ENV_VAR

# Pillow ships its default face as embedded bytes, not a file, so the
# "a font renders differently" case uses a .ttf from a declared dependency
DEJAVU = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")


def _run(arguments):
    return Task({"command": "text_card", "arguments": {}}, "cpu").run(arguments)


def _ink(image, background=(0, 0, 0)):
    """The bounding box of every pixel that isn't the background."""
    array = numpy.asarray(image).astype(int)
    mask = numpy.any(numpy.abs(array - numpy.array(background)) > 0, axis=2)
    ys, xs = numpy.nonzero(mask)
    if not len(xs):
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _row_left_edges(image, rows):
    """The leftmost ink column in each horizontal band (top, bottom)."""
    array = numpy.asarray(image).astype(int)
    edges = []
    for top, bottom in rows:
        band = numpy.any(array[top:bottom] > 0, axis=2)
        xs = numpy.nonzero(numpy.any(band, axis=0))[0]
        edges.append(int(xs.min()))
    return edges


def _errors(arguments):
    definition = {
        "id": "text-card-domains",
        "steps": [
            {
                "name": "card",
                "task": {"command": "text_card", "arguments": arguments},
                "result": {"content_type": "image/png"},
            }
        ],
    }
    return task_argument_errors(definition)


def _paths(errors):
    return sorted(e["path"].rsplit(".", 1)[-1] for e in errors)


class TestRegistration:
    def test_text_card_is_registered_as_an_image_task(self):
        assert TASK_RESULT_KINDS["text_card"] == "image"
        assert "font" in TASK_MEDIA_ARGUMENTS["text_card"]

    def test_font_is_a_local_only_argument(self):
        assert LOCAL_ONLY_TASK_ARGUMENTS["text_card"] == ("font",)

    def test_the_font_extensions(self):
        assert ALLOWED_FONT_EXTENSIONS == {".ttf", ".otf"}


class TestTheFrame:
    @pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (333, 101)])
    def test_exact_size_and_rgb(self, size):
        image = text_card("Chapter One", width=size[0], height=size[1])
        assert image.size == size
        assert image.mode == "RGB"

    def test_through_the_task_too(self):
        result = _run({"text": "Title", "width": 320, "height": 180})
        image = result[0] if isinstance(result, list) else result
        assert isinstance(image, Image.Image)
        assert image.size == (320, 180)

    @pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
    def test_empty_text_is_a_plain_background_frame(self, text):
        image = text_card(text, width=200, height=100, background="#203040")
        assert image.size == (200, 100)
        assert image.getcolors() == [(200 * 100, (0x20, 0x30, 0x40))]

    def test_colours_are_used(self):
        image = text_card(
            "X", width=200, height=100, color="#ff0000", background="#0000ff"
        )
        colours = {c for _, c in image.getcolors(maxcolors=100000)}
        assert (0, 0, 255) in colours
        assert (255, 0, 0) in colours


class TestFit:
    def test_fit_mode_is_bigger_than_a_small_fixed_size(self):
        fitted = _ink(text_card("Hello", width=640, height=360))
        small = _ink(text_card("Hello", width=640, height=360, font_size=12))
        assert fitted[2] - fitted[0] > 3 * (small[2] - small[0])

    @pytest.mark.parametrize("margin", [0.1, 0.25])
    def test_fit_mode_stays_inside_the_margins(self, margin):
        width, height = 640, 360
        text = "A long chapter title\nwith a second line"
        left, top, right, bottom = _ink(
            text_card(text, width=width, height=height, margin=margin)
        )
        assert left >= round(width * margin) - 1
        assert top >= round(height * margin) - 1
        assert right <= width - round(width * margin) + 1
        assert bottom <= height - round(height * margin) + 1

    def test_a_fixed_size_that_overflows_names_both_sizes(self):
        with pytest.raises(ValueError) as refusal:
            text_card("a very long line of text", width=200, height=100, font_size=80)
        message = str(refusal.value)
        assert "font_size 80" in message
        assert "200x100" in message
        assert "160x80" in message  # the room inside 10% margins


class TestLinesAndAlign:
    TEXT = "a much longer first line\nshort"

    def _edges(self, align):
        image = text_card(self.TEXT, width=640, height=360, font_size=24, align=align)
        _, top, _, bottom = _ink(image)
        middle = (top + bottom) // 2
        return _row_left_edges(image, [(top, middle), (middle, bottom)])

    def test_a_newline_makes_two_lines(self):
        one = _ink(text_card("one two", width=640, height=360, font_size=24))
        two = _ink(text_card("one\ntwo", width=640, height=360, font_size=24))
        assert (two[3] - two[1]) > 1.5 * (one[3] - one[1])

    def test_left_aligns_the_left_edges(self):
        first, second = self._edges("left")
        assert abs(first - second) <= 2

    def test_center_and_right_move_the_short_line(self):
        _, left = self._edges("left")
        _, center = self._edges("center")
        _, right = self._edges("right")
        assert left < center < right


class TestValidateRefusals:
    def test_a_clean_card_refuses_nothing(self):
        assert not _errors({"text": "Hi", "width": 1280, "height": 720})

    def test_a_bad_colour_refuses(self):
        assert _paths(_errors({"text": "Hi", "color": "nope"})) == ["color"]
        assert _paths(_errors({"text": "Hi", "background": "#12"})) == ["background"]

    def test_an_unknown_align_refuses(self):
        assert _paths(_errors({"text": "Hi", "align": "middle"})) == ["align"]

    @pytest.mark.parametrize("name", ["width", "height", "font_size"])
    @pytest.mark.parametrize("value", [0, -5])
    def test_a_non_positive_size_refuses(self, name, value):
        assert name in _paths(_errors({"text": "Hi", name: value}))

    @pytest.mark.parametrize("name", ["width", "height", "font_size"])
    def test_a_fractional_size_refuses(self, name):
        assert name in _paths(_errors({"text": "Hi", name: 12.5}))

    def test_a_bare_font_name_refuses(self):
        errors = _errors({"text": "Hi", "font": "Arial"})
        assert _paths(errors) == ["font"]
        assert "asset:" in errors[0]["message"]

    @pytest.mark.parametrize("font", ["fonts/title.woff", "asset:fonts/title.png"])
    def test_a_wrong_font_extension_refuses(self, font):
        assert _paths(_errors({"text": "Hi", "font": font})) == ["font"]

    def test_a_font_asset_refuses_nothing(self):
        assert not _errors({"text": "Hi", "font": "asset:fonts/title.ttf"})

    def test_a_font_url_refuses(self):
        definition = {
            "id": "text-card-url",
            "steps": [
                {
                    "name": "card",
                    "task": {
                        "command": "text_card",
                        "arguments": {"font": "https://example.com/title.ttf"},
                    },
                }
            ],
        }
        errors = location_errors(definition)
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.font"]

    def test_a_font_from_a_variable_is_left_to_the_run(self):
        assert not _errors({"text": "Hi", "font": "variable:font"})

    def test_a_run_time_value_is_checked_too(self):
        with pytest.raises(ValueError, match="align"):
            _run({"text": "Hi", "width": 64, "height": 64, "align": "middle"})


class TestFontRefusalsSayWhatAFontIs:
    """SE-F091 (#2305): every validate refusal of a font names asset:."""

    @pytest.mark.parametrize(
        "font",
        ["arial.ttf", "DejaVuSans.ttf", "Arial", "/etc/passwd", "../../etc/passwd"],
    )
    def test_the_refusals_say_what_a_font_is(self, font, tmp_path):
        arguments = {"text": "x", "font": font}
        definition = {
            "steps": [
                {
                    "name": "card",
                    "task": {"command": "text_card", "arguments": arguments},
                }
            ]
        }
        errors = location_errors(definition, base_dir=str(tmp_path))
        messages = [e["message"] for e in errors + _errors(arguments)]
        assert messages
        # one statement of the rule, said once by each refusal
        assert all(m.count(FONT_RULE) == 1 for m in messages)

    def test_a_path_is_not_called_a_bare_name(self):
        errors = _errors({"text": "x", "font": "/etc/passwd"})
        assert not any("bare name" in e["message"] for e in errors)


class TestFont:
    @pytest.fixture
    def roots(self, tmp_path, monkeypatch):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")
        allowed = tmp_path / "assets"
        allowed.mkdir()
        with patch("dw.locations.media_roots", return_value=[str(allowed)]):
            yield allowed

    def _copy(self, directory, name="title.ttf"):
        path = os.path.join(directory, name)
        shutil.copyfile(DEJAVU, path)
        return path

    def test_a_font_renders_differently(self, roots):
        path = self._copy(roots)
        default = text_card("Hello", width=320, height=180, font_size=40)
        chosen = text_card("Hello", width=320, height=180, font_size=40, font=path)
        assert chosen.size == default.size
        assert chosen.tobytes() != default.tobytes()

    def test_a_font_fits_too(self, roots):
        path = self._copy(roots)
        image = text_card("Hello", width=320, height=180, font=path)
        left, top, right, bottom = _ink(image)
        assert right - left > 100
        assert left >= 31 and right <= 289

    def test_a_bare_name_refuses_at_run_time(self, roots):
        with pytest.raises((InvalidInputError, PathTraversalError, ValueError)):
            text_card("Hi", width=64, height=64, font="Arial")

    def test_dot_dot_refuses(self, roots):
        with pytest.raises(PathTraversalError):
            load_font_path(str(roots) + "/../elsewhere/title.ttf")

    def test_a_path_outside_every_root_refuses(self, roots, tmp_path):
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        path = self._copy(outside)
        with pytest.raises(PathTraversalError, match="outside every directory"):
            text_card("Hi", width=64, height=64, font=path)

    def test_a_wrong_extension_refuses(self, roots):
        path = self._copy(roots, "title.png")
        with pytest.raises(InvalidInputError, match="font"):
            load_font_path(path)

    def test_a_url_refuses(self, roots):
        with pytest.raises(InvalidInputError, match="URL"):
            load_font_path("https://example.com/title.ttf")

    def test_a_file_that_is_not_a_font_names_it(self, roots):
        path = os.path.join(roots, "broken.ttf")
        with open(path, "wb") as handle:
            handle.write(b"not a font")
        with pytest.raises(ValueError, match="broken.ttf"):
            text_card("Hi", width=64, height=64, font=path)
