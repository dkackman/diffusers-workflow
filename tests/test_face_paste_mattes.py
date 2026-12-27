"""paste_face_track's person mattes (#1320, #2287): the mask
(dw/tasks/person_mask.py), the paste through it, and the refusals
(dw/face_paste_rules.py, dw/face_paste_errors.py)."""

import json
import os

import numpy as np
import pytest
from PIL import Image

import dw.tasks.person_mask as person_mask
from dw.introspection import describe_task
from dw.media_types import AudioVideo
from dw.tasks.composite_video import refine_matte
from dw.tasks.face_track import feather_mask, paste_face_track
from dw.tasks.task import Task
from dw.validation import workflow_errors
from dw.workflow import Workflow

from tests.test_composite_video import write_mp4

CROP = 64
SQUARE = [20, 10, 32, 32]
SIZE = (80, 60)


def noise(count, width, height, seed):
    values = np.random.default_rng(seed).integers(0, 256, (count, height, width, 3))
    return AudioVideo(
        [Image.fromarray(v.astype(np.uint8)) for v in values], None, None, fps=24
    )


def matte(count, left=24, right=40, size=CROP):
    """White between the two columns, on the middle rows; black when equal."""
    frame = np.zeros((size, size), np.uint8)
    frame[size // 4 : 3 * size // 4, left:right] = 255
    return AudioVideo([Image.fromarray(frame)] * count, None, None, fps=24)


def joined(*clips):
    frames = [frame for clip in clips for frame in clip.frames]
    return AudioVideo(frames, None, None, fps=24)


def track_of(count, resets=(0,), pad=0, strength=1.0):
    return {
        "source": {"width": SIZE[0], "height": SIZE[1], "frames": count, "fps": 24},
        "frames": [{"crop": SQUARE, "strength": strength}] * count,
        "crop_size": CROP,
        "crop_frames": count + 2 * pad,
        "pad_before": pad,
        "pad_after": pad,
        "resets": [{"frame": f, "reason": "cut", "detail": None} for f in resets],
    }


def arrays(clip):
    return np.stack([np.asarray(frame) for frame in clip.frames]).astype(int)


def paste(count, original, redrawn, track=None, repaired=None, **arguments):
    """(the source, the paste) as arrays."""
    source = noise(count, *SIZE, seed=1)
    track = track or track_of(count)
    repaired = repaired or noise(track["crop_frames"], CROP, CROP, seed=2)
    out = paste_face_track(
        source,
        repaired,
        track,
        source_matte=original,
        repaired_matte=redrawn,
        **arguments,
    )
    return arrays(source), arrays(out)


@pytest.fixture
def warned(monkeypatch):
    seen = []
    monkeypatch.setattr(
        person_mask,
        "emit_warning",
        lambda message, **data: seen.append((message, data)),
    )
    return seen


class TestTheMask:
    WHITE = np.full((8, 8), 255, np.uint8)
    BLACK = np.zeros((8, 8), np.uint8)

    def test_three_frames_are_averaged(self):
        grey = np.full((8, 8), 150, np.uint8)
        out = person_mask.average_three([self.WHITE, grey, self.WHITE], {0})
        assert np.allclose(out[1], (255 + 150 + 255) / 3)
        assert np.allclose(out[0], (255 + 150) / 2)

    def test_averaging_stops_at_a_cut(self):
        left, right = self.BLACK.copy(), self.BLACK.copy()
        left[:, :4], right[:, 4:] = 255, 255
        out = person_mask.average_three([left, left, right, right], {0, 2})
        for index, expected in enumerate([left, left, right, right]):
            assert (out[index] == expected).all()

    def test_an_empty_neighbour_is_skipped_and_an_empty_frame_stays_empty(self):
        out = person_mask.average_three([self.WHITE, self.BLACK, self.WHITE], {0})
        assert (out[0] == 255).all() and (out[2] == 255).all()
        assert not out[1].any()

    def test_the_two_mattes_are_joined(self):
        left, right = self.BLACK.copy(), self.BLACK.copy()
        left[:, :4], right[:, 4:] = 255, 255
        (mask,) = person_mask.person_masks([left], [right], {0}, 0, 0)
        assert (mask == 255).all()

    @pytest.mark.parametrize("grow", [0, 1, 5, 8])
    def test_grow_widens_by_that_many_pixels(self, grow):
        frame = np.asarray(matte(1).frames[0])
        (mask,) = person_mask.person_masks([frame], [frame], {0}, grow, 0)
        columns = np.nonzero(mask[CROP // 2])[0]
        assert (columns.min(), columns.max()) == (24 - grow, 39 + grow)

    def test_soften_makes_the_edge_a_ramp_about_where_it_was(self):
        frame = np.asarray(matte(1, 0, 32).frames[0])
        (mask,) = person_mask.person_masks([frame], [frame], {0}, 0, 3)
        row = mask[CROP // 2].astype(int)
        assert (np.diff(row) <= 0).all()
        assert abs((row[31] + row[32]) / 2 - 127) <= 3
        assert 0 < row[34] < row[29] < 255

    def test_growing_is_the_composites_matte_growing(self):
        frame = np.asarray(matte(1).frames[0])
        # Shrinking a grown matte gives a plain box back
        assert (refine_matte(refine_matte(frame, -5, 0), 5, 0) == frame).all()


class TestThePaste:
    def test_only_the_person_changes(self):
        source, out = paste(3, matte(3), matte(3), grow=0, soften=0)
        changed = (out != source).any(axis=(0, 3))
        rows, columns = np.nonzero(changed)
        # Crop columns 24-40 are 12-20 of the square, 32-40 of the frame; a
        # pixel either side is the resize's own edge
        assert columns.min() >= 31 and columns.max() <= 40
        assert rows.min() >= 17 and rows.max() <= 34

    def test_the_person_comes_from_the_redraw(self):
        redraw = AudioVideo(
            [Image.new("RGB", (CROP, CROP), (200, 40, 90))] * 2, None, None, fps=24
        )
        _, out = paste(
            2, matte(2), matte(2), repaired=redraw, color_match=False, soften=0
        )
        assert (out[0][24:28, 34:38] == (200, 40, 90)).all()

    def test_without_mattes_the_paste_is_the_round_one(self):
        """The blend as it was written before the mattes, pixel for pixel."""
        source, out = paste(2, None, None)
        x, y, side, _ = SQUARE
        crops = noise(2, CROP, CROP, seed=2).frames
        mask = feather_mask(side, 0.3)[..., None]
        for index in range(2):
            region = source[index][y : y + side, x : x + side].astype(np.float32)
            patch = np.asarray(
                crops[index].resize((side, side), Image.LANCZOS), np.float32
            )
            patch = patch + ((region - patch) * mask).sum((0, 1)) / float(mask.sum())
            expected = source[index].copy()
            expected[y : y + side, x : x + side] = np.clip(
                np.rint(region * (1 - mask) + patch * mask), 0, 255
            )
            assert (out[index] == expected).all()

    def test_mattes_of_everyone_are_the_round_paste(self):
        white = AudioVideo([Image.new("L", (CROP, CROP), 255)] * 2, None, None, fps=24)
        assert (paste(2, white, white)[1] == paste(2, None, None)[1]).all()

    def test_the_defaults_are_8_and_6(self):
        given = paste(1, matte(1), matte(1), grow=8, soften=6)[1]
        assert (paste(1, matte(1), matte(1))[1] == given).all()
        nulls = paste(1, matte(1), matte(1), grow=None, soften=None)[1]
        assert (nulls == given).all()
        assert (paste(1, matte(1), matte(1), grow=0, soften=0)[1] != given).any()

    def test_black_mattes_return_the_source_and_warn(self, warned):
        black = matte(3, 0, 0)
        source, out = paste(3, black, black)
        assert (out == source).all()
        ((message, data),) = warned
        assert "3 of the 3 frames" in message and "source picture" in message
        assert data["frames"] == 3 and data["command"] == "paste_face_track"

    def test_one_empty_frame_keeps_its_source_and_is_counted(self, warned):
        mattes = joined(matte(1), matte(1, 0, 0), matte(1))
        source, out = paste(3, mattes, mattes)
        assert [bool((o != s).any()) for o, s in zip(out, source)] == [
            True,
            False,
            True,
        ]
        assert [data["frames"] for _, data in warned] == [1]

    def test_frames_not_pasted_are_not_counted(self, warned):
        black = matte(2, 0, 0)
        source, out = paste(2, black, black, track=track_of(2, strength=0.0))
        assert (out == source).all() and warned == []

    def test_no_outline_crosses_a_cut(self):
        """The shot before a cut leaves nothing in the shot after it."""
        mattes = joined(matte(2, 8, 20), matte(2, 44, 56))
        _, cut = paste(4, mattes, mattes, track=track_of(4, (0, 2)), grow=0, soften=0)
        _, run = paste(4, mattes, mattes, track=track_of(4), grow=0, soften=0)
        source = arrays(noise(4, *SIZE, seed=1))
        left = np.s_[18:34, 20:32]
        assert (cut[2][left] == source[2][left]).all()
        assert (run[2][left] != source[2][left]).any()

    def test_the_pad_frames_of_the_mattes_are_dropped(self):
        track = track_of(2, pad=2)
        padded = joined(matte(2, 0, 0), matte(2), matte(2, 0, 0))
        source, out = paste(2, padded, padded, track=track)
        assert (out != source).any(axis=(1, 2, 3)).all()

    def test_a_redraw_at_another_size_brings_its_matte_at_that_size(self):
        big = noise(1, 2 * CROP, 2 * CROP, seed=2)
        source, out = paste(
            1, matte(1), matte(1, 48, 80, 2 * CROP), repaired=big, grow=0, soften=0
        )
        columns = np.nonzero((out != source).any(axis=(0, 1, 3)))[0]
        assert columns.min() >= 30 and columns.max() <= 41


class TestTheRunRefuses:
    @pytest.mark.parametrize(
        "original, redrawn, named",
        [
            (matte(2), matte(3), ["'source_matte' has 2 frames", "has 3"]),
            (matte(3), matte(4), ["'repaired_matte' has 4 frames", "has 3"]),
            (matte(3, size=32), matte(3), ["'source_matte' is 32x32", "64x64"]),
            (matte(3), matte(3, size=32), ["'repaired_matte' is 32x32", "64x64"]),
        ],
    )
    def test_a_matte_that_does_not_fit(self, original, redrawn, named):
        with pytest.raises(ValueError) as refused:
            paste(3, original, redrawn)
        assert all(part in str(refused.value) for part in named)

    @pytest.mark.parametrize("name", ["source_matte", "repaired_matte"])
    def test_a_single_matte(self, name):
        with pytest.raises(ValueError, match=f"'{name}' without"):
            run_task(**{name: matte(1)})

    @pytest.mark.parametrize("name", ["grow", "soften"])
    def test_a_mask_size_without_mattes(self, name):
        with pytest.raises(ValueError, match=f"'{name}' without mattes"):
            run_task(**{name: 4})

    @pytest.mark.parametrize("given", [{"grow": -1}, {"soften": -1}, {"grow": 1.5}])
    def test_a_bad_number(self, given):
        with pytest.raises(ValueError, match=next(iter(given))):
            paste(1, matte(1), matte(1), **given)


def run_task(**arguments):
    """The registered command, as a step runs it."""
    given = {
        "clip": noise(1, *SIZE, seed=1),
        "repaired": noise(1, CROP, CROP, seed=2),
        "track": track_of(1),
        **arguments,
    }
    definition = {"command": "paste_face_track", "arguments": given}
    return Task(definition, "cpu").run(given)


def test_the_command_pastes_through_the_mattes():
    out = run_task(source_matte=matte(1), repaired_matte=matte(1), grow="4")
    assert (arrays(out) != arrays(noise(1, *SIZE, seed=1))).any()


def test_get_task_shows_the_four_arguments():
    found = {p["name"]: p for p in describe_task("paste_face_track")["parameters"]}
    assert (found["grow"]["default"], found["soften"]["default"]) == (8, 6)
    for name in ("source_matte", "repaired_matte"):
        assert found[name]["default"] is None and not found[name]["required"]
    for name in ("grow", "soften"):
        assert "measured on the crop" in found[name]["description"]
        assert "ixels" in found[name]["description"]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """The step's files, named by the workflow's assets."""
    folder = tmp_path / "assets"
    folder.mkdir()
    crop, white = (CROP, CROP), (255, 255, 255)
    write_mp4(folder / "take.mp4", [(90, 90, 90)] * 6, size=SIZE)
    write_mp4(folder / "crops.mp4", [(200, 30, 10)] * 6, size=crop)
    write_mp4(folder / "matte.mp4", [white] * 6, size=crop)
    write_mp4(folder / "short.mp4", [white] * 4, size=crop)
    write_mp4(folder / "small.mp4", [white] * 6, size=(32, 32))
    Image.new("L", crop, 255).save(folder / "still.png")
    (folder / "track.json").write_text(json.dumps(track_of(6)))
    monkeypatch.setenv("DW_ASSET_DIR", str(folder))
    return folder


def workflow(**arguments):
    given = {
        "clip": "asset:take.mp4",
        "repaired": "asset:crops.mp4",
        "track": "asset:track.json",
        **arguments,
    }
    return {
        "id": "paste",
        "steps": [
            {
                "name": "paste",
                "task": {"command": "paste_face_track", "arguments": given},
                "result": {"content_type": "video/mp4"},
            }
        ],
    }


BOTH = {"source_matte": "asset:matte.mp4", "repaired_matte": "asset:matte.mp4"}


def refusals(definition):
    return workflow_errors(Workflow(definition, "outputs", None))


class TestValidate:
    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"source_matte": None, "repaired_matte": None, "grow": None},
            BOTH,
            {**BOTH, "grow": 0, "soften": 0.5},
        ],
    )
    def test_arguments_that_fit_pass(self, files, arguments):
        assert refusals(workflow(**arguments)) == []

    @pytest.mark.parametrize(
        "arguments, argument, named",
        [
            ({"source_matte": "asset:matte.mp4"}, "source_matte", ["repaired_matte"]),
            ({"repaired_matte": "asset:matte.mp4"}, "repaired_matte", ["source_matte"]),
            ({"grow": 8}, "grow", ["without mattes"]),
            ({"soften": 6}, "soften", ["without mattes"]),
            ({**BOTH, "grow": -1}, "grow", ["-1"]),
            ({**BOTH, "grow": 1.5}, "grow", ["1.5"]),
            ({**BOTH, "soften": -0.5}, "soften", ["-0.5"]),
            (
                {**BOTH, "source_matte": "asset:short.mp4"},
                "source_matte",
                ["4 frames", "has 6"],
            ),
            (
                {**BOTH, "repaired_matte": "asset:short.mp4"},
                "repaired_matte",
                ["4 frames", "has 6"],
            ),
            (
                {**BOTH, "source_matte": "asset:small.mp4"},
                "source_matte",
                ["32x32", "64x64"],
            ),
            (
                {**BOTH, "repaired_matte": "asset:small.mp4"},
                "repaired_matte",
                ["32x32", "64x64"],
            ),
            (
                {**BOTH, "source_matte": "asset:still.png"},
                "source_matte",
                ["not a still"],
            ),
        ],
    )
    def test_a_refusal_names_its_argument(self, files, arguments, argument, named):
        (error,) = refusals(workflow(**arguments))
        assert error["path"] == f"steps[0].task.arguments.{argument}"
        assert all(part in error["message"] for part in named)

    def test_the_run_says_the_same_sentence(self, files):
        (error,) = refusals(workflow(**{**BOTH, "source_matte": "asset:short.mp4"}))
        with pytest.raises(ValueError) as refused:
            paste_face_track(
                *(str(files / n) for n in ("take.mp4", "crops.mp4", "track.json")),
                source_matte=str(files / "short.mp4"),
                repaired_matte=str(files / "matte.mp4"),
            )
        assert str(refused.value) in error["message"]

    def test_mattes_an_earlier_step_makes_wait_for_the_run(self, files):
        definition = workflow(
            source_matte="previous_result:matte", repaired_matte="asset:matte.mp4"
        )
        make = {"video": "asset:crops.mp4"}
        definition["steps"].insert(
            0,
            {
                "name": "matte",
                "task": {"command": "matte_video", "arguments": make},
                "result": {"content_type": "video/mp4"},
            },
        )
        assert refusals(definition) == []


def test_a_workflow_of_files_runs(files, tmp_path):
    """The whole path: a job whose step reads the take, crops and mattes."""
    out = tmp_path / "out"
    out.mkdir()
    results = Workflow(workflow(**BOTH), str(out), None).run({})
    assert list(out.rglob("*.mp4")), results


def test_the_h3_template_pastes_the_person_from_both_sets_of_crops():
    """minimax/face-repair-ref (#2288): each matte is of its own crops, both
    reach the paste, and the redraw is given the cast picture."""
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "workflows/templates/minimax/face-repair-ref.json",
    )
    with open(path, encoding="utf-8") as f:
        steps = {step["name"]: step for step in json.load(f)["steps"]}
    mattes = {
        name: step["task"]["arguments"]["video"]
        for name, step in steps.items()
        if step.get("task", {}).get("command") == "matte_video"
    }
    paste = steps["pasted"]["task"]["arguments"]
    refine = steps["refine"]["pipeline"]["arguments"]

    def matted(argument):
        return mattes[paste[argument].removeprefix("previous_result:")]

    assert matted("source_matte") == refine["source_video"]
    assert matted("repaired_matte") == paste["repaired"] == "previous_result:refine"
    assert (paste["grow"], paste["soften"]) == ("variable:grow", "variable:soften")
    assert [r["from_file"] for r in refine["references"]] == ["variable:cast_picture"]
