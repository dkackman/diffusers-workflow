"""The outpaint probe's scorer (bench/outpaint_score.py, #2024): an identical
centre scores zero drift, a planted frame line is found, a hard seam reads
above a clean continuation, and a blurred pad reads as haze."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import outpaint_pad as op  # noqa: E402
import outpaint_score as osc  # noqa: E402

RNG = np.random.default_rng(2012)


def _texture(width, height, grain=16):
    """A varied picture with no long straight lines: noise on a `grain`-px grid,
    smooth enough between grid points that a hard step stands out, as in a photo."""
    noise = RNG.integers(
        0, 256, size=(height // grain + 2, width // grain + 2, 3), dtype=np.uint8
    )
    big = Image.fromarray(noise).resize(
        (width + 2 * grain, height + 2 * grain), Image.Resampling.BICUBIC
    )
    return np.asarray(big)[grain : height + grain, grain : width + grain].copy()


def _scene(grain=16):
    """A canvas-sized texture, the box cut out of it as the 'source'."""
    cw, ch, box = op.canvas_geometry(320, 240, (16, 9))
    whole = _texture(cw, ch, grain)
    x0, y0, x1, y1 = box
    return whole, whole[y0:y1, x0:x1].copy(), box


def test_an_identical_centre_scores_zero_drift():
    whole, source, box = _scene()
    d = osc.centre_drift(whole, source, box)
    assert d == {"mae": 0.0, "psnr": osc.PSNR_CAP}
    shifted = whole.astype(int)
    shifted[box[1] : box[3], box[0] : box[2]] += 10
    d2 = osc.centre_drift(np.clip(shifted, 0, 255).astype(np.uint8), source, box)
    assert 9 <= d2["mae"] <= 10 and d2["psnr"] < 40


def test_a_planted_frame_line_is_detected():
    whole, _, box = _scene()
    clean = osc.frame(whole, box)
    assert clean["frame"] < osc.FRAME_FLAG
    framed = whole.copy()
    # a vertical black line down the pad, parallel to the canvas edge
    col = box[0] // 2
    framed[:, col - 1 : col + 2] = 0
    hit = osc.frame(framed, box)
    assert hit["frame_edge"] >= 0.9
    assert hit["frame"] >= osc.FRAME_FLAG


def test_a_flat_pad_reads_as_a_frame_and_a_hard_seam():
    whole, source, box = _scene()
    x0, y0, x1, y1 = box
    flat = np.full_like(whole, 120)
    flat[y0:y1, x0:x1] = source
    f = osc.frame(flat, box)
    assert f["frame_flat"] >= 0.9
    s_flat = osc.seam(flat, box)
    s_clean = osc.seam(whole, box)
    assert set(s_flat["edges"]) == {"left", "right"}
    assert s_flat["seam"] > 2 * s_clean["seam"]
    assert s_clean["seam"] < 2.0


def test_a_blurred_pad_reads_as_haze():
    whole, source, box = _scene(grain=4)  # fine detail, for the blur to take away
    x0, y0, x1, y1 = box
    blurred = np.asarray(
        Image.fromarray(whole).filter(ImageFilter.GaussianBlur(8))
    ).copy()
    blurred[y0:y1, x0:x1] = source
    assert osc.haze(whole, box) > 0.5
    assert osc.haze(blurred, box) < 0.1


def test_score_reads_raw_and_composite_and_writes_the_sheet(
    tmp_path, monkeypatch, capsys
):
    whole, source, box = _scene()
    pads, outs = tmp_path / "pads", tmp_path / "outs"
    src_path = tmp_path / "s.png"
    Image.fromarray(source).save(src_path)
    rec = op.write_pads(src_path, (16, 9), "s", pads)
    assert rec["box"] == list(box)
    outs.mkdir()
    # the raw output at another size (Klein's 1 MP), the composite at the canvas's
    Image.fromarray(whole).resize((whole.shape[1] // 2, whole.shape[0] // 2)).save(
        outs / "s--K-mb-u--raw.png"
    )
    Image.fromarray(whole).save(outs / "s--K-mb-u--composite.png")
    monkeypatch.setattr(
        sys, "argv", ["outpaint_score.py", "--pads", str(pads), "--outputs", str(outs)]
    )
    osc.main()
    rows = json.loads((outs / "outpaint-2012.json").read_text())
    assert [(r["source"], r["arm"]) for r in rows] == [("s", "K-mb-u")]
    row = rows[0]
    assert row["canvas_size_ok"] and row["box_identical"]
    assert row["drift"]["mae"] < 15  # resized back up: close, not exact
    assert row["frame"] < osc.FRAME_FLAG
    assert (outs / "outpaint-2012-sheet.png").is_file()
    assert "| s | K-mb-u |" in capsys.readouterr().out
