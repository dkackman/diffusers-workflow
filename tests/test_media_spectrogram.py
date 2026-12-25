"""A soundtrack drawn as a picture (#2215): what it shows has to sit at the
time and frequency its axes name, whatever part of the track is asked for."""

import io
import subprocess
import sys
import wave

import numpy
import pytest
from PIL import Image

from dw import media_spectrogram
from dw.media import NoSoundtrack
from dw.media_spectrogram import (
    COLUMNS,
    DB_CEILING,
    DB_FLOOR,
    HEIGHT_PX,
    WIDTH_PX,
    levels,
    row_edges,
    soundtrack_spectrogram,
)

RATE = 48000


def tone(hz, seconds, amplitude=0.5, rate=RATE):
    t = numpy.arange(int(seconds * rate)) / rate
    return numpy.sin(2 * numpy.pi * hz * t) * amplitude


def save(path, *channels, rate=RATE):
    pcm = (numpy.stack(channels, 1) * 32767).astype("<i2")
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(len(channels))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return str(path)


@pytest.fixture
def drawn(monkeypatch):
    """The level grids handed to the drawing, so a test can read a value the
    picture only shows as a colour."""
    grids = []
    draw = media_spectrogram._draw

    def recording(cells, info):
        grids.append(cells)
        return draw(cells, info)

    monkeypatch.setattr(media_spectrogram, "_draw", recording)
    return grids


def row_of(hz, rate=RATE):
    return int(numpy.searchsorted(row_edges(rate), hz)) - 1


def loudest_time(cells, info):
    """Seconds of the track at the column holding the most energy."""
    column = int(numpy.power(10, cells / 10).sum(axis=0).argmax())
    return info["start"] + (column + 0.5) / COLUMNS * info["duration_seconds"]


def pixels(png):
    image = Image.open(io.BytesIO(png))
    assert image.format == "PNG"
    assert image.size == (WIDTH_PX, HEIGHT_PX)
    return numpy.asarray(image.convert("L")).astype(int)


def plot_area(png):
    """The picture's cells alone, row 0 at the top, clear of the frame."""
    return pixels(png)[HEIGHT_PX - 62 - 560 + 2 : HEIGHT_PX - 64, 102:1298]


@pytest.mark.parametrize("hz", [60, 440, 3000, 15000])
def test_a_tone_lands_at_its_labelled_frequency_and_level(tmp_path, drawn, hz):
    path = save(tmp_path / "tone.wav", tone(hz, 2.0))
    soundtrack_spectrogram(path)

    middle = drawn[0][:, COLUMNS // 2]
    assert abs(int(middle.argmax()) - row_of(hz)) <= 4
    assert middle.max() == pytest.approx(20 * numpy.log10(0.5), abs=0.5)


def test_the_picture_itself_carries_the_tone_at_that_height(tmp_path):
    path = save(tmp_path / "tone.wav", tone(1000, 2.0))
    png, _ = soundtrack_spectrogram(path)

    area = plot_area(png)
    darkest = int(area[:, 600].argmin())
    assert abs((560 - 2 - darkest) - row_of(1000)) <= 5


def test_a_click_lands_at_its_labelled_time(tmp_path, drawn):
    sound = numpy.zeros(10 * RATE)
    sound[int(7.25 * RATE)] = 0.9
    path = save(tmp_path / "click.wav", sound)
    _, info = soundtrack_spectrogram(path)

    assert loudest_time(drawn[0], info) == pytest.approx(7.25, abs=0.05)


def test_a_zoom_keeps_the_tracks_own_seconds(tmp_path, drawn):
    sound = numpy.zeros(10 * RATE)
    sound[int(7.25 * RATE)] = 0.9
    path = save(tmp_path / "click.wav", sound)
    _, info = soundtrack_spectrogram(path, start=7.0, duration=1.0)

    assert (info["start"], info["duration_seconds"]) == (7.0, 1.0)
    assert info["of_seconds"] == pytest.approx(10.0)
    assert loudest_time(drawn[0], info) == pytest.approx(7.25, abs=0.05)
    assert media_spectrogram.span_text(info) == "7 s to 8 s of a 10 s track"


def test_a_cut_through_a_steady_tone_draws_no_click(tmp_path, drawn):
    """The ends of an excerpt are read from the track around it."""
    path = save(tmp_path / "tone.wav", tone(440, 4.0))
    soundtrack_spectrogram(path, start=1.0, duration=0.5)

    away = drawn[0][row_of(5000) :]
    assert away.max() < DB_FLOOR


def test_opposite_phase_channels_show(tmp_path, drawn):
    """Summed to mono these cancel to nothing."""
    left = tone(440, 1.0)
    path = save(tmp_path / "wide.wav", left, -left)
    _, info = soundtrack_spectrogram(path)

    assert info["channels"] == 2 and not info["silent"]
    assert drawn[0].max() == pytest.approx(20 * numpy.log10(0.5), abs=0.5)


def test_silence_says_so_and_only_where_it_is(tmp_path):
    sound = numpy.concatenate([numpy.zeros(2 * RATE), tone(440, 2.0)])
    path = save(tmp_path / "late.wav", sound)

    png, info = soundtrack_spectrogram(path, start=0.5, duration=1.0)
    assert info["silent"]
    pixels(png)
    assert not soundtrack_spectrogram(path)[1]["silent"]


@pytest.mark.parametrize(
    "seconds, rate, high",
    [
        (1.0, 48000, 20000),
        (1.0, 8000, 4000),
        (0.01, 48000, 20000),
        (1 / 8000, 8000, 4000),
    ],
)
def test_short_and_low_rate_clips_render(tmp_path, seconds, rate, high):
    count = max(1, round(seconds * rate))
    path = save(tmp_path / "clip.wav", numpy.full(count, 0.3), rate=rate)
    png, info = soundtrack_spectrogram(path)

    pixels(png)
    assert (info["low_hz"], info["high_hz"], info["channels"]) == (30, high, 1)


def test_one_level_is_one_colour_in_every_picture(tmp_path):
    """A range fitted to the clip would draw a quiet one as dark as a loud one."""
    shades = [
        plot_area(
            soundtrack_spectrogram(
                save(tmp_path / f"{name}.wav", tone(1000, 1.0, amplitude))
            )[0]
        ).min()
        for name, amplitude in (("loud", 0.3), ("quiet", 0.003))
    ]
    assert shades[1] - shades[0] > 60
    assert (DB_FLOOR, DB_CEILING) == (-90.0, -10.0)


def test_a_span_over_the_limit_is_refused_before_any_decode(tmp_path, monkeypatch):
    path = save(tmp_path / "long.wav", numpy.zeros(301 * 8000), rate=8000)
    decoded = []
    monkeypatch.setattr(
        media_spectrogram, "extract_audio", lambda *a, **k: decoded.append(a)
    )

    for span in ({}, {"duration": 300.5}, {"start": 0.4}):
        with pytest.raises(ValueError, match="300s.*`start` and `duration`"):
            soundtrack_spectrogram(path, **span)
    assert decoded == []


def test_exactly_the_limit_is_drawn(tmp_path):
    path = save(tmp_path / "long.wav", numpy.zeros(301 * 8000), rate=8000)

    assert soundtrack_spectrogram(path, duration=300)[1]["duration_seconds"] == 300
    # `start` alone is the rest of the track
    assert soundtrack_spectrogram(path, start=1)[1]["duration_seconds"] == 300


def test_a_file_that_states_no_length_is_bounded_too(tmp_path, monkeypatch):
    path = save(tmp_path / "long.wav", numpy.zeros(302 * 8000), rate=8000)
    shape = media_spectrogram.audio_shape(path)
    monkeypatch.setattr(
        media_spectrogram, "audio_shape", lambda _: {**shape, "duration_seconds": None}
    )

    with pytest.raises(ValueError, match="300s"):
        soundtrack_spectrogram(path)
    assert soundtrack_spectrogram(path, start=300)[1]["of_seconds"] == 302


@pytest.mark.parametrize(
    "span, named",
    [
        ({"start": -1}, "`start`"),
        ({"start": 5}, "`start`"),
        ({"duration": 0}, "`duration`"),
        ({"duration": -2}, "`duration`"),
        ({"duration": 1e-7}, "`duration`"),
        ({"start": float("nan")}, "`start`"),
        ({"duration": float("nan")}, "`duration`"),
    ],
)
def test_a_span_that_cannot_be_drawn_names_the_argument(tmp_path, span, named):
    path = save(tmp_path / "tone.wav", tone(440, 1.0))
    with pytest.raises(ValueError, match=named):
        soundtrack_spectrogram(path, **span)


def test_a_span_past_the_end_is_clipped_and_says_so(tmp_path):
    path = save(tmp_path / "tone.wav", tone(440, 2.0))
    _, info = soundtrack_spectrogram(path, start=1.5, duration=10)
    assert info["duration_seconds"] == pytest.approx(0.5)


def test_a_video_is_drawn_from_its_track_and_refused_without_one(tmp_path):
    from tests.test_media_info import write_mp4

    write_mp4(tmp_path / "heard.mp4")
    write_mp4(tmp_path / "mute.mp4", with_audio=False)

    png, info = soundtrack_spectrogram(str(tmp_path / "heard.mp4"))
    pixels(png)
    assert info["channels"] == 2
    with pytest.raises(NoSoundtrack):
        soundtrack_spectrogram(str(tmp_path / "mute.mp4"))


def test_levels_do_not_depend_on_the_sample_rate():
    peaks = [
        levels((tone(1000, 1.0, rate=rate)[:, None] * 32767).astype("<i2"), rate).max()
        for rate in (8000, 44100, 96000)
    ]
    assert max(peaks) - min(peaks) < 0.5


def test_importing_the_module_loads_no_plotting_library():
    """A server start must not pay for a picture nobody asked for."""
    code = "import sys, dw.media_spectrogram;print('matplotlib' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr
