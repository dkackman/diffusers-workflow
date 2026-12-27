"""The seam scorer of scripts/probes/upscale_seams (#2258), against the real
`_tiled_inference`. Retired when the probe's issue closes."""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

from dw.tasks.upscale import _tiled_inference

SCRIPT = (
    pathlib.Path(__file__).parent.parent
    / "scripts/probes/upscale_seams/upscale_seams.py"
)
spec = importlib.util.spec_from_file_location("upscale_seams", SCRIPT)
seams = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seams)


class Model:
    """Nearest-neighbour 2x, plus a brightness offset per tile; records the
    (x, y, width, height) of each tile it is given."""

    scale = 2

    def __init__(self, picture, offset=lambda x, y: 0.0):
        self.width = picture.shape[1]
        self.offset, self.tiles = offset, []
        index = torch.arange(picture.size, dtype=torch.float64)
        self.tensor = torch.stack(
            [torch.from_numpy(picture).double(), index.reshape(picture.shape)]
        )[None]

    def __call__(self, tile):
        y, x = divmod(int(tile[0, 1, 0, 0]), self.width)
        self.tiles.append((x, y, tile.shape[3], tile.shape[2]))
        big = tile.repeat_interleave(2, 2).repeat_interleave(2, 3)
        return big + self.offset(x, y)

    def upscale(self, tile, overlap):
        out = _tiled_inference(self, self.tensor, tile, overlap)
        return out[0, 0].numpy()


@pytest.mark.parametrize("width,height", [(1536, 1024), (1000, 512), (1472, 700)])
def test_tile_spans_match_the_engine(width, height):
    model = Model(np.zeros((height, width)))
    model.upscale(512, 32)
    expected = {
        (x0, y0, x1 - x0, y1 - y0)
        for x0, x1 in seams.tile_spans(width)
        for y0, y1 in seams.tile_spans(height)
    }
    assert set(model.tiles) == expected


def test_the_last_tile_is_pushed_back():
    assert seams.tile_spans(1536)[-1] == (1024, 1536)
    assert seams.seam_lines(1536) == [480, 512, 960, 992, 1024, 1472]
    assert seams.seam_lines(1024) == [480, 512, 992]
    assert len(seams.segments(1536, 1024)) == 6 * 4 + 3 * 7


def flagged(rows, measure="signed"):
    return [r for r in rows if r[measure]["measured"]]


def test_a_clean_gradient_has_no_measured_step():
    picture = seams.luma(seams.gradient())
    rows = seams.score(Model(picture).upscale(512, 32), (1536, 1024))
    assert len(rows) == 45
    assert not flagged(rows) and not flagged(rows, "absolute")


def test_a_planted_step_is_found_at_its_line_with_its_size():
    """The last column of tiles comes back 6 levels brighter: it is one
    of three tiles from its start, one of two from 512, alone from 992."""
    picture = np.full((512, 1000), 100.0)
    model = Model(picture, lambda x, y: 6.0 if x == 488 else 0.0)
    rows = seams.score(model.upscale(512, 32), (1000, 512))
    found = {(r["axis"], r["line"]): r["signed"]["step"] for r in flagged(rows)}
    assert found == {("x", 488): 2.0, ("x", 512): 1.0, ("x", 992): 3.0}


def test_mismatched_detail_shows_in_the_absolute_step_only():
    """Jumps that cancel along the line are no tone step."""
    bright = np.full((1024, 2000), 100.0)
    bright[::2, 512 * 2 :] += 8
    bright[1::2, 512 * 2 :] -= 8
    rows = seams.score(bright, (1000, 512))
    assert not flagged(rows)
    assert [(r["line"], r["absolute"]["step"]) for r in flagged(rows, "absolute")] == [
        (512, 8.0)
    ]


def test_an_edge_of_the_picture_on_a_seam_is_marked_as_content():
    still = np.full((1024, 2000), 100.0)
    still[:, 512 * 2 :] = 160
    output = still.copy()
    output[:, 992 * 2 :] += 5
    rows = seams.score(output, (1000, 512))
    seams.mark_content(rows, seams.score(still, (1000, 512)))
    assert [(r["line"], r["signed"]["content"]) for r in flagged(rows)] == [
        (512, True),
        (992, False),
    ]
    assert seams.strongest(rows)["line"] == 992


def test_a_sheet_crops_the_output_at_native_pixels():
    from PIL import Image

    noise = np.random.default_rng(1).integers(0, 255, (2048, 3072, 3), np.uint8)
    outputs = {"a": Image.fromarray(noise), "b": Image.fromarray(255 - noise)}
    size = (1536, 1024)
    scored = {m: seams.score(seams.luma(i), size) for m, i in outputs.items()}
    canvas, shown = seams.sheet("n", outputs, scored, size, 2)
    x0, y0, x1, y1 = next(iter(shown))
    cell = np.asarray(canvas)[58 : 58 + seams.CROP, 28 : 28 + seams.CROP]
    assert np.array_equal(cell, noise[y0:y1, x0:x1])
    assert "tile crossing" in list(shown.values())[-1]


def test_a_wrong_size_is_refused():
    with pytest.raises(ValueError, match="whole multiple"):
        seams.score(np.zeros((100, 100)), (64, 64))
