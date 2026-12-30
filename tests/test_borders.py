"""
Unit tests for outpainting border and mask generation.

add_border_and_mask produces the (image, mask) pair an inpainting pipeline
needs to extend an image outward: the original pasted onto a larger black
canvas, plus a mask that is white everywhere the model should paint.
"""

import numpy as np
import pytest
from PIL import Image

from dw.task_domains import task_argument_errors
from dw.tasks.borders import add_border_and_mask, add_border_and_mask_with_size
from dw.tasks.task import Task

BLACK = (0, 0, 0)
RED = (255, 0, 0)
PAINT = 255  # mask white - the model fills here
KEEP = 0  # mask black - the original pixels survive


@pytest.fixture
def image():
    return Image.new("RGB", (100, 100), RED)


class TestAddBorderAndMask:
    def test_returns_a_bordered_image_and_a_matching_mask(self, image):
        result = add_border_and_mask(image, zoom_left=0.5)

        assert set(result) == {"bordered_image", "mask"}
        assert result["bordered_image"].size == result["mask"].size
        assert result["bordered_image"].mode == "RGB"
        assert result["mask"].mode == "L"

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, (112, 112)),
            ({"zoom_left": 0.5}, (160, 112)),
            ({"zoom_right": 0.5}, (160, 112)),
            ({"zoom_up": 0.25, "zoom_down": 0.25}, (112, 160)),
            ({"zoom_all": 2.0}, (208, 208)),
        ],
    )
    def test_dimensions_round_up_to_a_multiple_of_16(self, image, kwargs, expected):
        assert add_border_and_mask(image, **kwargs)["bordered_image"].size == expected

    def test_the_original_is_pasted_past_the_left_padding(self, image):
        result = add_border_and_mask(image, zoom_left=0.5)
        bordered = result["bordered_image"]

        assert bordered.getpixel((10, 50)) == BLACK  # inside the new border
        assert bordered.getpixel((60, 50)) == RED  # original content

    def test_the_mask_marks_the_border_and_spares_the_original(self, image):
        mask = add_border_and_mask(image, zoom_left=0.5)["mask"]

        assert mask.getpixel((10, 50)) == PAINT
        assert mask.getpixel((100, 50)) == KEEP

    def test_overlap_pulls_the_mask_in_over_the_original(self, image):
        # Overlap lets the model repaint a seam of real pixels so the join
        # between original and generated content blends
        mask = add_border_and_mask(image, zoom_left=0.5, overlap=0.1)["mask"]

        # left_pad 50, overlap 10 -> the kept region starts at x=60, not x=50
        assert mask.getpixel((55, 50)) == PAINT
        assert mask.getpixel((60, 50)) == KEEP

    def test_without_overlap_the_mask_meets_the_original_exactly(self, image):
        mask = add_border_and_mask(image, zoom_left=0.5)["mask"]

        assert mask.getpixel((49, 50)) == PAINT
        assert mask.getpixel((50, 50)) == KEEP


def noise(width, height):
    pixels = np.random.default_rng(3).integers(1, 255, (height, width, 3), np.uint8)
    return Image.fromarray(pixels)


def assert_whole_picture_at(result, picture, x, y, colour):
    """Every source pixel is at (x, y) on, and the rest is `colour`, which the
    mask marks exactly."""
    canvas, mask = (np.asarray(result[k]) for k in ("bordered_image", "mask"))
    inside = np.zeros(mask.shape, bool)
    inside[y : y + picture.height, x : x + picture.width] = True
    assert inside.sum() == picture.width * picture.height
    kept = canvas[y : y + picture.height, x : x + picture.width]
    assert np.array_equal(kept, np.asarray(picture))
    assert (canvas[~inside] == colour).all()
    assert (mask[~inside] == PAINT).all() and (mask[inside] == KEEP).all()


class TestTheCanvas:
    """fill, aspect, and a canvas that never cuts into the picture (#2347)"""

    def test_one_side_loses_no_row(self):
        picture = noise(1000, 1000)
        result = add_border_and_mask(picture, zoom_right=0.5)
        assert result["bordered_image"].size == (1504, 1008)
        assert_whole_picture_at(result, picture, 0, 0, BLACK)

    def test_an_aspect_centres_the_whole_picture_on_grey(self):
        picture = noise(1000, 1000)
        result = add_border_and_mask(picture, aspect="16:9", fill="grey")
        assert result["bordered_image"].size == (1792, 1008)
        assert_whole_picture_at(result, picture, 396, 4, (128, 128, 128))

    def test_a_tall_aspect_grows_the_height(self):
        picture = noise(320, 320)
        result = add_border_and_mask(picture, aspect="9:16")
        assert result["bordered_image"].size == (320, 576)
        assert_whole_picture_at(result, picture, 0, 128, BLACK)

    def test_sides_are_added_before_the_aspect(self):
        picture = noise(320, 320)
        result = add_border_and_mask(picture, aspect="16:9", zoom_up=1.0)
        # 320x640 first, then 16:9 around that: 1137.8 -> 1152 wide
        assert result["bordered_image"].size == (1152, 640)
        assert_whole_picture_at(result, picture, 416, 320, BLACK)

    def test_sides_that_reach_the_aspect_are_enough(self):
        picture = noise(320, 320)
        result = add_border_and_mask(picture, aspect="2:1", zoom_right=1.0)
        assert result["bordered_image"].size == (640, 320)
        assert_whole_picture_at(result, picture, 0, 0, BLACK)

    def test_sides_extend_a_picture_already_that_shape(self):
        result = add_border_and_mask(noise(640, 360), aspect="16:9", zoom_all=1.5)
        assert result["bordered_image"].size == (960, 544)

    @pytest.mark.parametrize(
        "size, aspect",
        [((1920, 1080), "16:9"), ((1366, 768), "16:9"), ((99, 99), "1:1")],
    )
    def test_nothing_to_extend_is_an_error(self, size, aspect):
        with pytest.raises(ValueError, match="nothing to extend"):
            add_border_and_mask(Image.new("RGB", size), aspect=aspect)

    @pytest.mark.parametrize("aspect", ["", None])
    def test_an_empty_aspect_is_none(self, image, aspect):
        assert add_border_and_mask(image, aspect=aspect)["mask"].size == (112, 112)


BAD_ASPECTS = ["16x9", "0:9", "16:0", "16", "-16:9", "2.39:1", 1.78]


class TestRefusals:
    @pytest.mark.parametrize(
        "name, value", [("fill", "gray"), *(("aspect", bad) for bad in BAD_ASPECTS)]
    )
    def test_refused_at_validation_and_at_run_time(self, image, name, value):
        errors = task_argument_errors({"steps": [step({name: value})]})
        assert [e["path"] for e in errors] == [f"steps[0].task.arguments.{name}"]
        with pytest.raises(ValueError, match=f"needs '{name}'"):
            add_border_and_mask(image, **{name: value})

    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"fill": "grey", "aspect": "16:9"},
            {"aspect": ""},
            {"fill": "variable:fill", "aspect": "variable:aspect"},
        ],
    )
    def test_good_values_and_references_are_clean(self, arguments):
        assert task_argument_errors({"steps": [step(arguments)]}) == []


def step(arguments):
    return {
        "name": "pad",
        "task": {
            "command": "add_border_and_mask",
            "arguments": {"image": "previous_result:photo", **arguments},
        },
    }


class TestAddBorderAndMaskWithSize:
    def test_output_matches_the_requested_size(self):
        result = add_border_and_mask_with_size(
            Image.new("RGB", (200, 100), RED), 512, 512
        )

        assert result["bordered_image"].size == (512, 512)
        assert result["mask"].size == (512, 512)

    def test_requested_size_is_rounded_up_to_a_multiple_of_16(self):
        result = add_border_and_mask_with_size(
            Image.new("RGB", (100, 200), RED), 500, 513
        )

        assert result["bordered_image"].size == (512, 528)

    @pytest.mark.parametrize("source_size", [(200, 100), (100, 200), (100, 100)])
    def test_the_aspect_ratio_survives_the_fit(self, source_size):
        # The source is letterboxed, never stretched - so a row through the
        # middle of a wide source still shows original pixels edge to edge
        result = add_border_and_mask_with_size(
            Image.new("RGB", source_size, RED), 256, 256
        )
        bordered = result["bordered_image"]

        assert bordered.size == (256, 256)
        assert bordered.getpixel((128, 128)) == RED

    def test_a_wide_source_gets_top_and_bottom_bars(self):
        result = add_border_and_mask_with_size(
            Image.new("RGB", (400, 100), RED), 256, 256
        )

        assert result["bordered_image"].getpixel((128, 4)) == BLACK
        assert result["mask"].getpixel((128, 4)) == PAINT
        assert result["mask"].getpixel((128, 128)) == KEEP

    def test_a_tall_source_gets_left_and_right_bars(self):
        result = add_border_and_mask_with_size(
            Image.new("RGB", (100, 400), RED), 256, 256
        )

        assert result["bordered_image"].getpixel((4, 128)) == BLACK
        assert result["mask"].getpixel((4, 128)) == PAINT
        assert result["mask"].getpixel((128, 128)) == KEEP

    def test_a_matching_aspect_ratio_needs_no_bars(self):
        result = add_border_and_mask_with_size(
            Image.new("RGB", (100, 100), RED), 256, 256
        )

        assert result["bordered_image"].getpixel((4, 4)) == RED


class TestBorderDispatch:
    """Both functions are reachable as image processors from a workflow"""

    @pytest.mark.parametrize(
        "processor, kwargs",
        [
            ("add_border_and_mask", {"zoom_left": 0.5}),
            ("add_border_and_mask_with_size", {"width": 256, "height": 256}),
        ],
    )
    def test_dispatch_via_process_image(self, image, processor, kwargs):
        from dw.tasks.image_utils import process_image

        result = process_image(image, processor, "cpu", dict(kwargs))

        assert set(result) == {"bordered_image", "mask"}

    def test_the_task_runs_the_new_options(self):
        picture = noise(100, 100)
        task = Task({"command": "add_border_and_mask", "arguments": {}}, "cpu")
        result = task.run({"image": picture, "aspect": "2:1", "fill": "grey"})
        assert_whole_picture_at(result, picture, 54, 6, (128, 128, 128))

    def test_get_task_lists_the_new_options(self):
        from dw.introspection import describe_task

        described = describe_task("add_border_and_mask")
        params = {p["name"]: p for p in described["parameters"]}
        assert params["fill"]["default"] == "black"
        assert list(params["fill"]["choices"]) == ["black", "grey"]
        assert params["aspect"]["default"] == ""
        assert "16:9" in params["aspect"]["description"]
        assert "rounded up to a multiple of 16" in described["summary"]
