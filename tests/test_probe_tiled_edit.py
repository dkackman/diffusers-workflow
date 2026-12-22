"""#2029 (stage P of #2013): the tiled-edit probe's plan and join round-trip.

`plan` then `join` over an unedited image's own tiles, cut by the real
`recenter_crop` task, must give the image back (max abs diff <= 1): that
catches an offset or a feather-weight bug before any GPU time is spent.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dw.tasks.image_utils import recenter_crop

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "probes"
    / "tiled_edit"
    / "tiled_edit.py"
)


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("tiled_edit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def textured(width, height, seed=2013):
    """A picture with structure at every scale, so a misplaced tile shows."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            127 + 100 * np.sin(x / 37.0),
            127 + 100 * np.cos(y / 53.0),
            127 + 100 * np.sin((x + y) / 71.0),
        ],
        axis=-1,
    )
    noise = rng.integers(-20, 21, size=(height, width, 3))
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def cut_tiles(image, entries, folder):
    """The tiles as the arm workflows cut them, named as download_output
    names the for_each members."""
    for entry in entries:
        tile = recenter_crop(
            image,
            center_x=entry["cx"],
            center_y=entry["cy"],
            crop=entry["crop"],
        )
        tile.save(folder / f"tile@{entry['name']}-0.png")


@pytest.mark.parametrize("size", [(1536, 2720), (2400, 1400), (1100, 1024)])
def test_plan_then_join_reproduces_unedited_image(probe, tmp_path, size):
    width, height = size
    image = textured(width, height)
    source = tmp_path / "source.png"
    image.save(source)

    plan_file = tmp_path / "plan.json"
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()

    # plan via the CLI, as the README runs it

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        probe.main(["plan", str(source)])
    entries = json.loads(out.getvalue())
    plan_file.write_text(json.dumps(entries))

    cut_tiles(image, entries, tiles_dir)
    joined_path = tmp_path / "joined.png"
    with contextlib.redirect_stdout(io.StringIO()):
        probe.main(
            [
                "join",
                str(tiles_dir),
                str(plan_file),
                str(width),
                str(height),
                "-o",
                str(joined_path),
            ]
        )

    joined = np.asarray(Image.open(joined_path), dtype=np.int16)
    original = np.asarray(image, dtype=np.int16)
    assert joined.shape == original.shape
    assert np.abs(joined - original).max() <= 1


def test_mara_body_plan_is_two_by_four_with_enough_overlap(probe):
    entries = probe.plan_entries(1536, 2720)
    boxes = [probe.entry_box(entry, 1536, 2720) for entry in entries]
    assert len(entries) == 8
    assert {box[2] for box in boxes} == {1024}
    assert sorted({x for x, *_ in boxes}) == [0, 512]
    assert sorted({y for _, y, *_ in boxes}) == [0, 544, 1120, 1696]
    names = [entry["name"] for entry in entries]
    assert len(set(names)) == len(names)
    # every adjacent overlap is at least 192 px
    for *_, (x0, y0, x1, y1) in probe.seams(boxes, names):
        assert min(x1 - x0, y1 - y0) >= 192


def test_score_of_an_image_against_itself_is_zero(probe, tmp_path):
    image = textured(1536, 2720)
    entries = probe.plan_entries(1536, 2720)
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()
    cut_tiles(image, entries, tiles_dir)

    record = probe.score(image, image, entries, tiles_dir=tiles_dir)

    assert len(record["tiles"]) == 8
    assert record["max_abs_dL"] == 0
    assert record["max_abs_dhue"] == 0
    # 2 columns x 4 rows: 4 horizontal and 6 vertical neighbours
    assert len(record["seams"]) == 10
    assert record["max_seam_mad"] == 0


def test_score_sees_a_colour_shift_in_one_tile(probe, tmp_path):
    image = textured(1536, 2720)
    entries = probe.plan_entries(1536, 2720)
    shifted = np.asarray(image, dtype=np.int16).copy()
    x0, y0, x1, y1 = probe.interior(
        [probe.entry_box(e, 1536, 2720) for e in entries],
        probe.entry_box(entries[0], 1536, 2720),
    )
    shifted[y0:y1, x0:x1, 0] += 30
    shifted = Image.fromarray(np.clip(shifted, 0, 255).astype(np.uint8))

    record = probe.score(shifted, image, entries)

    first, *rest = record["tiles"]
    assert abs(first["dL"]) > 1 or abs(first["dhue"]) > 1
    assert all(t["dL"] == 0 and t["dhue"] == 0 for t in rest)


def test_grey_writes_a_greyscale_copy(probe, tmp_path):
    source = tmp_path / "colour.png"
    textured(64, 48).save(source)

    with contextlib.redirect_stdout(io.StringIO()):
        probe.main(["grey", str(source)])
    grey = np.asarray(Image.open(tmp_path / "colour-grey.png").convert("RGB"))
    assert grey.shape == (48, 64, 3)
    assert (grey[..., 0] == grey[..., 1]).all() and (grey[..., 1] == grey[..., 2]).all()
