"""bench/sbs_canvas.py and bench/sbs_flow.py (#1875, stage 1 of #1870): the
canvas geometry on the 32 px grid, the mask, G1's PSNR, G2's flow correlation
on synthetic frames, a real compose/crop round trip through ffmpeg, and the
two arm workflows validating."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import sbs_canvas  # noqa: E402
import sbs_flow  # noqa: E402

# --- geometry -------------------------------------------------------------


def test_the_layout_holds():
    assert sbs_canvas.layout_problems() == []


def test_the_plan_numbers():
    c = sbs_canvas
    assert (c.CANVAS.w, c.CANVAS.h) == (1024, 896)
    assert (c.STRIP.x, c.STRIP.y, c.STRIP.w, c.STRIP.h) == (288, 0, 448, 256)
    assert (c.GUARD.y, c.GUARD.y1) == (256, 320)
    assert (c.OUTPUT.y, c.OUTPUT.y1, c.OUTPUT.w, c.OUTPUT.h) == (320, 896, 1024, 576)
    assert (c.INNER_STRIP.y1, c.INNER_STRIP.x, c.INNER_STRIP.x1) == (224, 288, 736)


@pytest.mark.parametrize(
    "box,expected",
    [
        (sbs_canvas.Box(288, 0, 448, 256), True),
        (sbs_canvas.Box(0, 320, 1024, 576), True),
        (sbs_canvas.Box(290, 0, 448, 256), False),  # x off grid
        (sbs_canvas.Box(288, 0, 444, 256), False),  # the issue's 788x444-like width
        (sbs_canvas.Box(0, 300, 1024, 576), False),
    ],
)
def test_on_grid(box, expected):
    assert box.on_grid() is expected


def test_an_off_grid_layout_is_named(monkeypatch):
    monkeypatch.setattr(sbs_canvas, "STRIP", sbs_canvas.Box(290, 0, 448, 256))
    problems = sbs_canvas.layout_problems()
    assert any("strip" in p and "grid" in p for p in problems)


def test_the_mask_keeps_the_strip_band_and_draws_the_rest():
    m = sbs_canvas.mask()
    assert m.shape == (896, 1024) and m.dtype == np.uint8
    assert (m[:256] == 0).all()
    assert (m[256:] == 255).all()


def test_the_mask_cells_match_the_pixels_with_no_grow():
    cells = sbs_canvas.cell_rows(sbs_canvas.mask())
    assert cells.shape == (28, 32)
    assert not cells[:8].any()  # rows 0-255: eight kept cell rows
    assert cells[8:].all()  # rows 256-895: every cell drawn


# --- G1 -------------------------------------------------------------------


def test_psnr_identical_is_infinite_and_known_noise_is_known():
    a = np.full((8, 8, 3), 100, np.uint8)
    assert sbs_canvas.psnr(a, a) == float("inf")
    b = a + 1  # mse 1
    assert sbs_canvas.psnr(a, b) == pytest.approx(10 * np.log10(255.0**2))


def _canvas_clip(t=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (t, 896, 1024, 3), dtype=np.uint8)


def test_g1_passes_a_pinned_strip_and_reports_the_edge_row_apart():
    ref = _canvas_clip()
    render = ref.copy()
    render[:, 320:] = 0  # the drawn region differs entirely: not G1's business
    render[:, 224:256, 288:736] = 0  # the edge row bleeds
    result = sbs_canvas.g1(ref, render)
    assert result["pass"] and result["inner_mean_db"] == float("inf")
    assert result["edge_mean_db"] < 10


def test_g1_fails_on_one_bad_frame():
    ref = _canvas_clip()
    render = ref.copy()
    rng = np.random.default_rng(1)
    noise = rng.integers(-3, 4, render.shape, dtype=np.int16)
    render = np.clip(render.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    render[1, 0:224, 288:736] = 255 - render[1, 0:224, 288:736]
    result = sbs_canvas.g1(ref, render)
    assert result["inner_min_frame"] == 1 and result["inner_min_db"] < 30
    assert not result["pass"]


# --- G2 -------------------------------------------------------------------


def _texture(h, w, seed=0):
    import cv2

    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (h // 4, w // 4), dtype=np.uint8)
    big = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.repeat(big[..., None], 3, axis=2)


def _moving(speeds, h=96, w=160, seed=0):
    """A textured square drifting right by speeds[i] px between frames i and i+1
    over a fixed textured background."""
    bg = _texture(h, w, seed)
    patch = _texture(40, 40, seed + 7)
    frames, x = [], 20.0
    for s in [0, *speeds]:
        x += s
        f = bg.copy()
        xi = int(round(x))
        f[28:68, xi : xi + 40] = patch
        frames.append(f)
    return np.stack(frames)


SPEEDS = [0] * 10 + [3] * 12 + [0] * 10


def test_pearson():
    assert sbs_flow.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert sbs_flow.pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert sbs_flow.pearson([1, 1, 1], [1, 2, 3]) == 0.0
    with pytest.raises(ValueError):
        sbs_flow.pearson([1, 2], [1, 2, 3])


def test_movement_span_finds_the_burst():
    series = np.array([0.0] * 10 + [5.0] * 12 + [0.0] * 10)
    start, stop = sbs_flow.movement_span(series, window=1)
    assert (start, stop) == (10, 21)
    assert sbs_flow.movement_span(np.zeros(20)) is None


def test_flow_follows_a_moving_square():
    series = sbs_flow.flow_magnitudes(_moving(SPEEDS))
    assert len(series) == len(SPEEDS)
    assert series[12:20].mean() > 5 * max(series[:8].mean(), 1e-3)


def test_g2_passes_the_same_motion_and_fails_a_shifted_or_still_one():
    source = sbs_flow.flow_magnitudes(_moving(SPEEDS, seed=0))
    same = sbs_flow.flow_magnitudes(_moving(SPEEDS, seed=3))
    late = sbs_flow.flow_magnitudes(_moving([0] * 18 + [3] * 12 + [0] * 2, seed=3))
    still = sbs_flow.flow_magnitudes(_moving([0] * len(SPEEDS), seed=3))

    ok = sbs_flow.g2(source, same)
    assert ok["pass"] and ok["pearson_r"] > 0.9
    assert abs(ok["start_delta_s"]) <= 0.25 and abs(ok["stop_delta_s"]) <= 0.25

    shifted = sbs_flow.g2(source, late)  # 8 frames = 0.33 s late
    assert not shifted["pass"] and shifted["start_delta_s"] > 0.25

    assert not sbs_flow.g2(source, still)["pass"]


def test_measure_reads_the_strip_and_the_scaled_output():
    """measure() cuts the strip from the input canvas and the output region of
    the render; motion placed in each correlates."""
    small = _moving(SPEEDS, h=256, w=448)
    big = _moving(SPEEDS, h=576, w=1024, seed=5)
    t = len(small)
    canvas = np.zeros((t, 896, 1024, 3), np.uint8)
    render = np.zeros((t, 896, 1024, 3), np.uint8)
    canvas[:, 0:256, 288:736] = small
    render[:, 320:896] = big
    result = sbs_flow.measure(canvas, render)
    assert result["pairs"] == t - 1
    assert result["pearson_r"] > 0.8


# --- ffmpeg round trip ----------------------------------------------------


def _write_source(path, frames=8):
    import subprocess

    ffmpeg = sbs_canvas.ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=960x544:rate=24:duration={frames / 24}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / 24}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )  # fmt: skip


def _streams(path):
    import subprocess

    probe = subprocess.run(
        [sbs_canvas.ffmpeg(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
    )
    return probe.stderr


def test_compose_and_crop_round_trip(tmp_path):
    source = tmp_path / "source.mp4"
    _write_source(source)
    record = sbs_canvas.compose(source, tmp_path / "out", frames=8)
    assert record["canvas_frames"] == 8
    canvas = sbs_canvas.read_clip(record["canvas"])
    assert canvas.shape[1:3] == (896, 1024)
    assert canvas[:, 300:, :].max() < 30  # below the strip: black
    assert canvas[:, :256, :280].max() < 30  # side bar: black
    assert canvas[:, 8:248, 296:728].mean() > 40  # the strip: picture
    assert "Audio" not in _streams(record["canvas"])

    import imageio.v2 as imageio

    assert (imageio.imread(record["mask"]) == sbs_canvas.mask()).all()

    # the render stands in as the canvas itself: G1 is near-lossless
    out = sbs_canvas.crop(record["canvas"], source, tmp_path / "crops")
    cropped = sbs_canvas.read_clip(out["crop"])
    assert cropped.shape[1:3] == (576, 1024)
    assert "Audio" in _streams(out["crop"]) and "Audio" in _streams(out["canvas"])
    full = sbs_canvas.read_clip(out["canvas"])
    assert sbs_canvas.g1(canvas, full)["inner_mean_db"] > 33
    assert json.loads((tmp_path / "out" / "compose.json").read_text())["layout"][
        "strip"
    ] == [288, 0, 448, 256]


# --- the arm workflows ----------------------------------------------------


@pytest.mark.parametrize("name", ["sbs-canvas-fl2va", "sbs-canvas-ref2va"])
def test_the_arm_workflows_validate(name):
    from dw.workflow import Workflow

    path = BENCH / "workflows" / f"{name}.json"
    definition = json.loads(path.read_text(encoding="utf-8"))
    errors = Workflow(definition, None, str(path)).validation_errors({})
    # the VRAM projection is checked against this machine's card, not lem's
    assert [e for e in errors if "VRAM" not in e["message"]] == []
    v = definition["variables"]
    assert (v["width"], v["height"], v["mask_grow"], v["refine_strength"]) == (
        1024,
        896,
        0,
        1.0,
    )
    args = definition["steps"][0]["pipeline"]["arguments"]
    assert args["mask_image"] == "variable:mask_image"
    assert args["hold_audio"] == "variable:audio_source"
