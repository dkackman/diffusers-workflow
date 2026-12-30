"""composite_masked: an inpainter's output put back into its source through
the mask, the outside the source's own bytes at the source's size (#1856)."""

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dw.task_domains import task_argument_errors
from dw.tasks.composite_masked import (
    EMPTY_MASK_WARNING,
    NO_TONE_WARNING,
    composite_masked,
    mask_weights,
)
from dw.tasks.remove_object import prepare_mask
from dw.tasks.task import Task
from dw.validation import workflow_errors
from dw.workflow import workflow_from_file

ROOT = Path(__file__).resolve().parent.parent
SOURCE_SIZE = (96, 64)
BOX = (40, 24, 55, 39)


def source(size=SOURCE_SIZE):
    """A noisy source, so a pixel from anywhere else would show."""
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels, "RGB")


def generated(size=SOURCE_SIZE, colour=(250, 10, 120)):
    return Image.new("RGB", size, colour)


def box_mask(size=SOURCE_SIZE, box=BOX):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    return mask


def distance_outside(box, size):
    """Chebyshev-free plain Euclidean distance of each pixel to the box."""
    ys, xs = np.mgrid[0 : size[1], 0 : size[0]]
    dx = np.maximum(np.maximum(box[0] - xs, xs - box[2]), 0)
    dy = np.maximum(np.maximum(box[1] - ys, ys - box[3]), 0)
    return np.hypot(dx, dy)


def run_task(arguments):
    return Task({"command": "composite_masked", "arguments": {}}, "cpu").run(
        dict(arguments)
    )


class TestTheComposite:
    @pytest.mark.parametrize("feather", [0, 3, 8])
    def test_outside_the_mask_and_feather_is_the_source_byte_for_byte(self, feather):
        src = source()
        out = np.asarray(
            composite_masked(src, generated(), box_mask(), feather=feather)
        )
        far = distance_outside(BOX, SOURCE_SIZE) > feather
        assert far.any()
        assert np.array_equal(out[far], np.asarray(src)[far])

    def test_inside_the_mask_is_the_resized_generated(self):
        src = source()
        gen = source((128, 128)).transpose(Image.FLIP_LEFT_RIGHT)
        out = np.asarray(composite_masked(src, gen, box_mask(), feather=4))
        resized = np.asarray(gen.resize(SOURCE_SIZE, Image.LANCZOS))
        inside = distance_outside(BOX, SOURCE_SIZE) == 0
        assert np.array_equal(out[inside], resized[inside])

    def test_the_output_is_the_sources_size_and_rgb(self):
        src = source().convert("RGBA")
        out = composite_masked(
            src, generated((1024, 1024)), box_mask((16, 16), (6, 6, 9, 9))
        )
        assert out.size == SOURCE_SIZE
        assert out.mode == "RGB"

    def test_generated_and_mask_at_other_sizes(self):
        src = source()
        # The mask at half the source's size, covering the same region
        small_mask = box_mask((48, 32), (20, 12, 27, 19))
        out = np.asarray(
            composite_masked(src, generated((1024, 1024)), small_mask, feather=2)
        )
        grown = np.asarray(prepare_mask(small_mask, SOURCE_SIZE, 0)) > 0
        assert out.shape == (SOURCE_SIZE[1], SOURCE_SIZE[0], 3)
        assert (out[grown] == (250, 10, 120)).all()
        from scipy.ndimage import distance_transform_edt

        far = distance_transform_edt(~grown) > 2
        assert np.array_equal(out[far], np.asarray(src)[far])

    def test_feather_zero_is_a_hard_edge(self):
        src = source()
        out = np.asarray(composite_masked(src, generated(), box_mask(), feather=0))
        inside = distance_outside(BOX, SOURCE_SIZE) == 0
        assert (out[inside] == (250, 10, 120)).all()
        assert np.array_equal(out[~inside], np.asarray(src)[~inside])

    def test_dilate_grows_the_kept_region(self):
        src = source()
        out = np.asarray(
            composite_masked(src, generated(), box_mask(), feather=0, dilate=3)
        )
        grown = distance_outside(BOX, SOURCE_SIZE)
        # MaxFilter grows a square neighbourhood: 3 px out along each axis
        assert (out[BOX[1] + 5, BOX[2] + 3] == (250, 10, 120)).all()
        assert np.array_equal(out[grown > 5], np.asarray(src)[grown > 5])


class TestTheWeight:
    def test_the_weight_falls_monotonically_across_the_feather(self):
        weights = mask_weights(box_mask(), 8)
        row = weights[(BOX[1] + BOX[3]) // 2, BOX[2] :]
        assert row[0] == 1.0
        assert all(a >= b for a, b in zip(row, row[1:]))
        assert row[9] == 0.0 and 0 < row[8] < row[1] < 1

    def test_feather_zero_weights_are_zero_or_one(self):
        weights = mask_weights(box_mask(), 0)
        assert set(np.unique(weights)) == {0.0, 1.0}


class TestEmptyMask:
    def test_an_all_black_mask_returns_the_source_with_a_warning(self):
        src = source()
        with mock.patch("dw.tasks.composite_masked.emit_warning") as warn:
            out = composite_masked(src, generated((10, 10)), Image.new("L", (8, 8)))
        warn.assert_called_once_with(EMPTY_MASK_WARNING)
        assert out.size == src.size
        assert out.tobytes() == src.tobytes()

    def test_a_mask_below_the_threshold_is_empty(self):
        src = source()
        faint = Image.new("L", SOURCE_SIZE, 127)
        with mock.patch("dw.tasks.composite_masked.emit_warning") as warn:
            out = composite_masked(src, generated(), faint)
        warn.assert_called_once()
        assert out.tobytes() == src.tobytes()


CANVAS = (320, 192)
PAD = (224, 0, 319, 191)


def picture():
    """A smooth-textured picture, away from black and white."""
    rng = np.random.default_rng(2347)
    small = Image.fromarray(rng.integers(90, 150, (16, 27, 3), dtype=np.uint8))
    return np.asarray(small.resize(CANVAS, Image.BICUBIC))


def shaded(pixels, offset):
    return Image.fromarray(np.rint(pixels + offset).clip(0, 255).astype(np.uint8))


class TestMatchTone:
    """An outpaint: the pad on the right is generated, the rest came back with
    its tone shifted."""

    # along the join: what lies past it takes the tone measured beside it
    RAMP = np.linspace(-4, 8, CANVAS[1])[:, None, None] * np.array([1.0, 0.5, -0.5])

    def composite(self, offset, **kwargs):
        whole = picture()
        gen = kwargs.pop("generated", None) or shaded(whole, offset)
        mask = box_mask(CANVAS, PAD)
        out = composite_masked(Image.fromarray(whole), gen, mask, **kwargs)
        return whole, np.asarray(gen), np.asarray(out)

    @pytest.mark.parametrize(
        "offset",
        [6.0, -9.0, -24.0, 5 + RAMP],
        ids=["up", "down", "far down", "ramp"],
    )
    def test_an_offset_and_a_gradient_are_removed(self, offset):
        pad = np.s_[:, PAD[0] :]
        whole, _, off = self.composite(offset)
        _, _, on = self.composite(offset, match_tone=True)
        assert np.abs(off[pad].astype(int) - whole[pad]).mean() > 3
        assert np.abs(on[pad].astype(int) - whole[pad]).mean() < 1.5
        # and at the join itself, where a band would show
        join = np.s_[:, PAD[0] : PAD[0] + 16]
        assert (
            np.abs((on[join].astype(int) - whole[join]).mean(axis=(0, 1))).max() < 0.5
        )

    def test_the_source_stays_exact_past_the_feather(self):
        whole, _, out = self.composite(6.0, match_tone=True)
        assert np.array_equal(out[:, : PAD[0] - 8], whole[:, : PAD[0] - 8])

    def test_moved_content_is_ignored(self):
        whole = picture()
        moved = np.array(shaded(whole, 6.0))
        moved[60:130, 130:215] = 255  # beside the join, not in the source
        _, _, out = self.composite(
            None, generated=Image.fromarray(moved), match_tone=True
        )
        pad = np.s_[:, PAD[0] :]
        assert np.abs(out[pad].astype(int) - whole[pad]).max() <= 1

    def test_what_is_painted_in_the_mask_is_not_measured(self):
        whole = picture()
        painted = np.array(shaded(whole, 6.0))
        painted[:, PAD[0] :] = 40
        _, _, out = self.composite(
            None, generated=Image.fromarray(painted), match_tone=True
        )
        assert np.abs(out[:, PAD[0] :].astype(int) - 34).max() <= 1

    def test_off_pastes_the_generated_as_it_came(self):
        _, gen, default = self.composite(6.0)
        _, _, off = self.composite(6.0, match_tone=False)
        assert np.array_equal(default, off)
        assert np.array_equal(default[:, PAD[0] :], gen[:, PAD[0] :])

    @pytest.mark.parametrize("why", ["unlike", "all white"])
    def test_nothing_matching_warns_and_pastes_uncorrected(self, why):
        src = Image.fromarray(picture())
        gen, mask = shaded(picture(), 6.0), Image.new("L", CANVAS, 255)
        if why == "unlike":
            # half the frame far brighter, half far darker: the median is neither
            half = np.where(np.arange(CANVAS[0])[None, :, None] % 2, 80, -80)
            gen, mask = shaded(picture(), half), box_mask(CANVAS, PAD)
        plain = composite_masked(src, gen, mask)
        with mock.patch("dw.tasks.composite_masked.emit_warning") as warn:
            out = composite_masked(src, gen, mask, match_tone=True)
        warn.assert_called_once_with(NO_TONE_WARNING)
        assert out.tobytes() == plain.tobytes()

    def test_the_task_runs_it(self):
        src, mask = Image.fromarray(picture()), box_mask(CANVAS, PAD)
        gen = shaded(picture(), 6.0)
        out = run_task(
            {"image": src, "generated": gen, "mask": mask, "match_tone": True}
        )
        direct = composite_masked(src, gen, mask, match_tone=True)
        assert out.tobytes() == direct.tobytes()

    @pytest.mark.parametrize("value", ["true", "false", 1, 0, 0.5])
    def test_a_non_boolean_is_refused(self, value):
        errors = task_argument_errors({"steps": [step({"match_tone": value})]})
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.match_tone"]
        with pytest.raises(ValueError, match="match_tone"):
            composite_masked(source(), generated(), box_mask(), match_tone=value)

    @pytest.mark.parametrize("value", [True, False, "variable:tone"])
    def test_a_boolean_or_a_reference_is_clean(self, value):
        assert task_argument_errors({"steps": [step({"match_tone": value})]}) == []


class TestTheCommand:
    def test_the_task_runs_and_drops_the_device(self):
        out = run_task(
            {
                "image": source(),
                "generated": generated(),
                "mask": box_mask(),
                "feather": "2",
            }
        )
        assert out.size == SOURCE_SIZE

    def test_a_path_generated_and_mask_are_loaded(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generated((200, 200)).save(tmp_path / "gen.png")
        box_mask().save(tmp_path / "mask.png")
        out = composite_masked(source(), "gen.png", "mask.png", feather=0)
        inside = distance_outside(BOX, SOURCE_SIZE) == 0
        assert (np.asarray(out)[inside] == (250, 10, 120)).all()

    @pytest.mark.parametrize("name", ["feather", "dilate"])
    @pytest.mark.parametrize("value", [-1, 2.5])
    def test_a_bad_value_is_refused_at_run_time(self, name, value):
        with pytest.raises(ValueError, match=name):
            composite_masked(source(), generated(), box_mask(), **{name: value})


def step(arguments):
    return {
        "name": "composite",
        "task": {
            "command": "composite_masked",
            "arguments": {
                "image": "previous_result:photo",
                "generated": "previous_result:fill",
                "mask": "previous_result:mask",
                **arguments,
            },
        },
    }


class TestAtValidation:
    def test_the_defaults_are_clean(self):
        assert task_argument_errors({"steps": [step({})]}) == []

    @pytest.mark.parametrize("name", ["feather", "dilate"])
    @pytest.mark.parametrize("value", [-1, 2.5])
    def test_a_bad_literal_is_refused_naming_the_argument(self, name, value):
        errors = task_argument_errors({"steps": [step({name: value})]})
        assert [e["path"] for e in errors] == [f"steps[0].task.arguments.{name}"]

    def test_a_traversing_generated_is_refused(self):
        from dw.location_checks import location_errors

        errors = location_errors({"steps": [step({"generated": "../../etc/x.png"})]})
        assert [e["path"] for e in errors] == ["steps[0].task.arguments.generated"]


class TestRegistration:
    def test_get_task_lists_the_arguments_and_defaults(self):
        from dw.introspection import describe_task

        params = {p["name"]: p for p in describe_task("composite_masked")["parameters"]}
        assert {"image", "generated", "mask", "feather", "dilate"} <= set(params)
        assert params["feather"]["default"] == 8
        assert params["dilate"]["default"] == 0
        assert params["match_tone"]["default"] is False

    def test_it_declares_a_cost_and_runs_no_model(self):
        from dw.tasks.registry import RegistryTable

        assert RegistryTable("cost")["composite_masked"] == {
            "fixed_seconds": 1.0,
            "per_input_second": 0.0,
        }


WIRED = {
    "workflows/templates/segment-and-inpaint.json": (
        "inpaint",
        "previous_result:load_image",
        "previous_result:segment",
    ),
    "workflows/templates/inpaint.json": (
        "fill",
        {"location": "variable:image"},
        {"media_type": "image", "location": "variable:mask_image"},
    ),
    "workflows/models/z-image-inpaint.json": (
        "inpaint",
        {"location": "variable:image"},
        {"media_type": "image", "location": "variable:mask_image"},
    ),
}


class TestTheTemplates:
    @pytest.mark.parametrize("path", sorted(WIRED))
    def test_the_composite_is_the_final_step(self, path):
        generator, image, mask = WIRED[path]
        definition = json.loads((ROOT / path).read_text())
        *earlier, last = definition["steps"]
        assert last["task"]["command"] == "composite_masked"
        assert last["task"]["arguments"] == {
            "image": image,
            "generated": f"previous_result:{generator}",
            "mask": mask,
        }
        assert last["result"]["subfolder"] == "final"
        model_step = next(s for s in earlier if s["name"] == generator)
        assert model_step["result"]["subfolder"] == "intermediate"

    @pytest.mark.parametrize("path", sorted(WIRED))
    def test_the_template_validates(self, path, tmp_path):
        workflow = workflow_from_file(str(ROOT / path), str(tmp_path))
        assert workflow_errors(workflow) == []
