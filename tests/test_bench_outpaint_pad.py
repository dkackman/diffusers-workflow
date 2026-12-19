"""The outpaint probe's pad script (bench/outpaint_pad.py, #2024): the canvas
snaps to 16, the box keeps the source's own bytes, the mask agrees with the
box, and the mirror-blur pad's first ring is the blurred mirror, not a fill."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import outpaint_pad as op  # noqa: E402


def _source(width, height, seed=2024):
    """A varied picture: a gradient plus noise, so a mirror is not a constant."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([x * 255 // width, y * 255 // height, (x + y) % 256], axis=-1)
    noise = rng.integers(-20, 21, size=base.shape)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


@pytest.mark.parametrize(
    "size, aspect",
    [
        ((1184, 880), (16, 9)),
        ((1000, 703), (16, 9)),
        ((1024, 1024), (9, 16)),
        ((517, 931), (9, 16)),
    ],
)
def test_canvas_sizes_snap_to_16_and_hold_the_source(size, aspect):
    cw, ch, (x0, y0, x1, y1) = op.canvas_geometry(*size, aspect)
    assert cw % 16 == 0 and ch % 16 == 0
    assert (x1 - x0, y1 - y0) == size
    assert 0 <= x0 and 0 <= y0 and x1 <= cw and y1 <= ch
    # the smallest such canvas: one grid step less on the padded side won't hold the aspect
    assert abs(cw / ch - aspect[0] / aspect[1]) < 16 / min(cw, ch)


@pytest.mark.parametrize("size, aspect", [((320, 240), (16, 9)), ((240, 240), (9, 16))])
def test_box_pixels_are_byte_identical_and_the_mask_agrees(size, aspect):
    src = _source(*size)
    pads = op.make_pads(src, aspect)
    x0, y0, x1, y1 = pads["record"]["box"]
    cw, ch = pads["record"]["canvas_size"]
    want = np.asarray(src.convert("RGB"))
    for kind in ("mirror-blur", "flat"):
        canvas = np.asarray(pads[kind])
        assert canvas.shape == (ch, cw, 3)
        assert np.array_equal(canvas[y0:y1, x0:x1], want), kind
    mask = np.asarray(pads["mask"])
    assert pads["mask"].mode == "L" and mask.shape == (ch, cw)
    assert set(np.unique(mask)) == {0, 255}
    inside = np.zeros_like(mask, dtype=bool)
    inside[y0:y1, x0:x1] = True
    # white (repaint) exactly on the pad, black exactly on the source
    assert (mask[inside] == 0).all() and (mask[~inside] == 255).all()
    flat = np.asarray(pads["flat"])
    assert (flat[~inside] == pads["record"]["mean_colour"]).all()


@pytest.mark.parametrize("size, aspect", [((320, 240), (16, 9)), ((240, 240), (9, 16))])
def test_the_mirror_blur_first_ring_is_the_blurred_mirror(size, aspect):
    src = _source(*size)
    pads = op.make_pads(src, aspect)
    x0, y0, x1, y1 = pads["record"]["box"]
    cw, ch = pads["record"]["canvas_size"]
    arr = np.asarray(src.convert("RGB"))
    blurred = np.asarray(
        Image.fromarray(op.mirror_tile(arr, cw, ch, (x0, y0, x1, y1))).filter(
            ImageFilter.GaussianBlur(op.blur_radius(cw, ch))
        )
    )
    canvas = np.asarray(pads["mirror-blur"])
    if x0 > 0:  # padded on the sides: the columns just outside the box
        ring = np.stack([canvas[y0:y1, x0 - 1], canvas[y0:y1, x1]])
        expected = np.stack([blurred[y0:y1, x0 - 1], blurred[y0:y1, x1]])
        # symmetric: the edge column repeats
        mirrored = np.stack([arr[:, 0], arr[:, -1]])
    else:  # top and bottom
        ring = np.stack([canvas[y0 - 1, x0:x1], canvas[y1, x0:x1]])
        expected = np.stack([blurred[y0 - 1, x0:x1], blurred[y1, x0:x1]])
        mirrored = np.stack([arr[0], arr[-1]])
    assert np.array_equal(ring, expected)
    # not a constant fill: each side varies along the edge as the source does ...
    assert ring.reshape(2, -1, 3).std(axis=1).max(axis=1).min() > 5
    # ... and it is blurred: smoother than the sharp mirror it came from
    assert (
        np.abs(np.diff(ring.astype(int), axis=1)).mean()
        < np.abs(np.diff(mirrored.astype(int), axis=1)).mean()
    )


def test_mirror_tile_lands_the_source_on_the_box():
    arr = np.asarray(_source(64, 48))
    cw, ch, box = op.canvas_geometry(64, 48, (16, 9))
    tiled = op.mirror_tile(arr, cw, ch, box)
    x0, y0, x1, y1 = box
    assert np.array_equal(tiled[y0:y1, x0:x1], arr)
    if x0 > 0:
        assert np.array_equal(tiled[y0:y1, x0 - 1], arr[:, 0])


def test_write_pads_records_the_box_and_files(tmp_path):
    src_path = tmp_path / "src.png"
    _source(160, 120).save(src_path)
    rec = op.write_pads(src_path, (16, 9), "s", tmp_path / "out", {"caption": "c"})
    on_disk = json.loads((tmp_path / "out" / "s.json").read_text())
    assert on_disk == rec
    assert rec["box"] and rec["caption"] == "c"
    for name in rec["files"].values():
        assert (tmp_path / "out" / name).is_file()
    # a PNG round trip keeps the box bytes
    canvas = np.asarray(Image.open(tmp_path / "out" / rec["files"]["mirror-blur"]))
    x0, y0, x1, y1 = rec["box"]
    assert np.array_equal(canvas[y0:y1, x0:x1], np.asarray(_source(160, 120)))


def test_parse_aspect_refuses_a_non_positive_side():
    assert op.parse_aspect("16:9") == (16, 9)
    with pytest.raises(ValueError):
        op.parse_aspect("0:9")
