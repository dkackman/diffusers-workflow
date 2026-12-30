"""The outpaint probe's pads, scorer and tone correction (#2336): a planted tone
step is measured and corrected, a scene's own brightness edge is not flagged, and
a moved or zoomed picture reads as a shift."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import outpaint_pad as op  # noqa: E402
import outpaint_score as osc  # noqa: E402
import outpaint_tone as ot  # noqa: E402

CANVAS = (512, 320)
BOX = (96, 0, 416, 320)


def _whole(low=90, high=150, grain=12):
    """A canvas-sized textured picture, away from black and white."""
    rng = np.random.default_rng(2325)
    w, h = CANVAS
    noise = rng.integers(low, high, (h // grain + 2, w // grain + 2, 3), dtype=np.uint8)
    size = (w + 2 * grain, h + 2 * grain)
    big = np.asarray(Image.fromarray(noise).resize(size, Image.Resampling.BICUBIC))
    return big[grain : h + grain, grain : w + grain].copy()


def _paste(raw, whole, box=BOX):
    out = raw.copy()
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = whole[y0:y1, x0:x1]
    return out


def _source(whole, box=BOX):
    x0, y0, x1, y1 = box
    return whole[y0:y1, x0:x1].copy()


def _shaded(whole, offset):
    return np.rint(whole + offset).clip(0, 255).astype(np.uint8)


def _step(whole, raw):
    """The step a paste over `raw` really adds, per edge, from the L* of the pixels."""
    diff = osc._lightness(raw) - osc._lightness(whole)
    x0, _, x1, _ = BOX
    near, far = osc.TONE_BAND
    left, right = slice(x0 + near, x0 + far), slice(x1 - far, x1 - near)
    return {"left": diff[:, left].mean(), "right": diff[:, right].mean()}


def test_a_known_step_is_measured_and_flagged_on_its_edge():
    whole = _whole()
    offset = np.zeros((*whole.shape[:2], 1))
    offset[:, :256] = 8  # only the left half came back brighter
    raw = _shaded(whole, offset)
    tone = osc.tone_step(_paste(raw, whole), raw, BOX)
    truth = _step(whole, raw)
    assert truth["left"] > 2
    assert tone["left"]["mean"] == pytest.approx(truth["left"], abs=0.2)
    assert tone["right"]["mean"] == pytest.approx(0, abs=0.2)
    assert osc.tone_flags(tone) == ["left"]


def test_a_flat_step_reads_its_lightness_difference():
    whole = np.full((320, 512, 3), 119, np.uint8)  # L* 50.0
    raw = np.full_like(whole, 124)  # L* 52.0
    tone = osc.tone_step(_paste(raw, whole), raw, BOX)
    assert tone["left"]["mean"] == pytest.approx(2.0, abs=0.2)
    assert tone["left"]["worst"] == pytest.approx(2.0, abs=0.2)


def test_the_worst_segment_shows_a_step_on_part_of_an_edge():
    whole = _whole()
    offset = np.zeros((*whole.shape[:2], 1))
    offset[128:192] = -10
    raw = _shaded(whole, offset)
    left = osc.tone_step(_paste(raw, whole), raw, BOX)["left"]
    assert left["worst"] < -3
    assert left["mean"] == pytest.approx(left["worst"] / 5, abs=0.05)


def test_no_step_reads_near_zero():
    whole = _whole()
    tone = osc.tone_step(whole, whole, BOX)
    assert all(abs(e["mean"]) < 0.01 and abs(e["worst"]) < 0.01 for e in tone.values())


def test_a_natural_brightness_edge_is_not_flagged():
    whole = _whole()
    whole[:, : BOX[0]] //= 2  # the scene itself darkens exactly at the box
    tone = osc.tone_step(_paste(whole, whole), whole, BOX)
    assert tone["left"]["composite"] < -10
    assert osc.tone_flags(tone) == []


def test_horizontal_edges_are_measured_too():
    whole = _whole().transpose(1, 0, 2)
    box = (0, 96, 320, 416)
    raw = _shaded(whole, 6)
    tone = osc.tone_step(_paste(raw, whole, box), raw, box)
    assert set(tone) == {"top", "bottom"}
    assert osc.tone_flags(tone) == ["top", "bottom"]


@pytest.mark.parametrize("dx,dy", [(0, 0), (5, 3), (-7, 0)])
def test_a_known_shift_is_reported(dx, dy):
    whole = _whole(0, 255)
    moved = cv2.warpAffine(
        whole,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        CANVAS,
        borderMode=cv2.BORDER_REFLECT,
    )
    shift = osc.picture_shift(moved, _source(whole), BOX)
    assert shift["unread"] == []
    assert shift["px"] == pytest.approx(np.hypot(dx, dy), abs=0.5)


def test_a_known_zoom_is_reported_though_the_centre_stays():
    whole = _whole(0, 255)
    centre = ((BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2)
    zoomed = cv2.warpAffine(
        whole,
        cv2.getRotationMatrix2D(centre, 0, 1.05),
        CANVAS,
        borderMode=cv2.BORDER_REFLECT,
    )
    shift = osc.picture_shift(zoomed, _source(whole), BOX)
    # each quadrant's centre is 80 px out on both axes: 5% of it is 4 px each way
    assert shift["px"] == pytest.approx(np.hypot(4, 4), abs=1.5)


def test_a_blank_quadrant_is_unread_not_a_shift():
    blank = np.full((320, 512, 3), 128, np.uint8)
    shift = osc.picture_shift(blank, _source(blank), BOX)
    assert shift["px"] is None
    assert len(shift["unread"]) == 4


def test_correction_removes_an_offset_and_a_gradient():
    whole = _whole()
    ramp = np.linspace(-4, 8, CANVAS[0])[None, :, None] * np.array([1.0, 0.5, -0.5])
    raw = _shaded(whole, 5 + ramp)
    before = osc.tone_step(_paste(raw, whole), raw, BOX)
    fixed = ot.correct(raw, _source(whole), BOX)
    after = osc.tone_step(_paste(fixed, whole), raw, BOX)
    assert osc.tone_flags(before) == ["left", "right"]
    assert all(abs(e["mean"]) < 0.3 for e in after.values())
    # the pad was never in the measurement: it still lands near the true picture
    assert np.abs(fixed.astype(int) - whole).mean() < 1.5


def test_correction_ignores_moved_content():
    whole = _whole()
    clean = _shaded(whole, 6)
    patched = clean.copy()
    patched[100:200, 110:200] = 255  # content the source doesn't have, by the edge
    field = ot.tone_field(patched, _source(whole), BOX)
    assert np.abs(field + 6).max() < 0.5


@pytest.mark.parametrize(
    ("anchor", "aspect", "box"),
    [
        ("left", "16:9", [0, 0, 320, 320]),
        ("right", "16:9", [256, 0, 576, 320]),
        ("top", "9:16", [0, 0, 320, 320]),
        ("bottom", "9:16", [0, 256, 320, 576]),
    ],
)
def test_an_anchor_extends_a_single_side(tmp_path, monkeypatch, anchor, aspect, box):
    """The CLI's pads: all of the pad on the side away from the anchor, in every
    file, and the source untouched in its box."""
    source = np.random.default_rng(1).integers(0, 255, (320, 320, 3), np.uint8)
    Image.fromarray(source).save(tmp_path / "s.png")
    argv = ["outpaint_pad.py", "--source", str(tmp_path / "s.png"), "--name", "s"]
    argv += ["--aspect", aspect, "--anchor", anchor, "--out", str(tmp_path / "pads")]
    monkeypatch.setattr(sys, "argv", argv)
    op.main()
    record = json.loads((tmp_path / "pads" / "s.json").read_text())
    assert record["box"] == box and record["anchor"] == anchor
    x0, y0, x1, y1 = box
    inside = np.zeros(record["canvas_size"][::-1], bool)
    inside[y0:y1, x0:x1] = True
    pads = {
        kind: np.asarray(Image.open(tmp_path / "pads" / record["files"][kind]))
        for kind in ("mask", "grey", "mirror-blur")
    }
    assert ((pads["mask"] == 0) == inside).all()
    assert (pads["grey"][~inside] == op.GREY).all()
    for kind in ("grey", "mirror-blur"):
        assert (pads[kind][y0:y1, x0:x1] == source).all()


def test_the_source_is_centred_by_default_and_a_bad_anchor_is_an_error():
    assert op.canvas_geometry(320, 320, (16, 9))[2] == (128, 0, 448, 320)
    with pytest.raises(ValueError, match="anchor 'middle'"):
        op.canvas_geometry(320, 320, (16, 9), "middle")


def test_the_grey_pad_is_exactly_128(tmp_path):
    source = Image.fromarray(_whole()).crop((0, 0, 320, 240))
    path = tmp_path / "s.png"
    source.save(path)
    record = op.write_pads(path, (16, 9), "s", tmp_path / "pads")
    grey = np.asarray(Image.open(tmp_path / "pads" / record["files"]["grey"]))
    x0, y0, x1, y1 = record["box"]
    pad = np.ones(grey.shape[:2], bool)
    pad[y0:y1, x0:x1] = False
    assert pad.any() and (grey[pad] == 128).all()
    assert np.array_equal(grey[y0:y1, x0:x1], np.asarray(source))


def _probe(tmp_path, monkeypatch):
    """A pads folder and one K-mb-v output 6 levels too bright, through both CLIs."""
    pads, outs = tmp_path / "pads", tmp_path / "outs"
    outs.mkdir()
    whole = _whole()
    src = tmp_path / "s.png"
    Image.fromarray(whole[:288, 64:448]).save(src)
    record = op.write_pads(src, (16, 9), "s", pads)
    size = tuple(record["canvas_size"])
    raw = Image.fromarray(_shaded(whole[:288, : size[0]], 6))
    raw.save(outs / "s--K-mb-v--raw.png")
    canvas = Image.open(pads / "s-mirror-blur.png")
    mask = Image.open(pads / "s-mask.png")
    ot.composite_masked(canvas, raw, mask).save(outs / "s--K-mb-v--composite.png")
    common = ["--pads", str(pads), "--outputs", str(outs)]

    def run(module, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *common, *argv])
        module.main()

    return outs, run


def test_the_clis_score_both_arms_against_the_uncorrected_raw(
    tmp_path, monkeypatch, capsys
):
    outs, run = _probe(tmp_path, monkeypatch)
    run(ot, "--arm", "K-mb-v")
    run(osc, "--name", "outpaint-2325")
    rows = {r["arm"]: r for r in json.loads((outs / "outpaint-2325.json").read_text())}
    assert list(rows) == ["K-mb-v", "K-mb-v-corr"]
    assert rows["K-mb-v"]["tone_flagged"] == ["left", "right"]
    assert rows["K-mb-v-corr"]["tone_flagged"] == []
    assert all(r["canvas_size_ok"] and r["box_identical"] for r in rows.values())
    assert Image.open(outs / "outpaint-2325-sheet.png").height > osc.THUMB_H
    assert not (outs / "outpaint-2012.json").exists()
    assert "**flagged**" in capsys.readouterr().out


@pytest.mark.parametrize("asked", [True, False])
def test_an_unknown_arm_is_an_error(tmp_path, monkeypatch, capsys, asked):
    outs, run = _probe(tmp_path, monkeypatch)
    argv = ["--arms", "K-mb-v,K-lroa"] if asked else []
    if not asked:
        (outs / "s--K-lroa--raw.png").write_bytes(b"")
    with pytest.raises(SystemExit):
        run(osc, *argv)
    assert "K-lroa" in capsys.readouterr().err
