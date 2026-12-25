"""A soundtrack drawn as a spectrogram: time across, frequency up, level as
colour.

`soundtrack_spectrogram` is the one entry point: it bounds the span, decodes it
through `dw.media.extract_audio` and returns a PNG with what the picture shows.
Pictures from two calls can be compared: size, frequency floor and colour range
are constants, never fitted to the clip. The picture shows sound and names none
of it, so nothing here classifies.

scipy and matplotlib are imported on first use, not when a server starts;
`Figure` is used directly, since `pyplot` keeps global state across requests.
"""

import io
import math
import threading
import wave

import numpy

from .media import NoSoundtrack, audio_shape, extract_audio

# The longest span drawn. A second of a longer one is too narrow to read, and
# the call has to answer inside an MCP client's timeout
MAX_SPAN_SECONDS = 300.0
# A lossy encoder pads its last frame, so a 300 s track can state a little more
SPAN_TOLERANCE_SECONDS = 0.1

# Fixed, so one colour is one level in every picture. 0 dB is a full-scale
# sine. The floor sits just under the quiet background of generated clips
DB_FLOOR = -90.0
DB_CEILING = -10.0

LOW_HZ = 30.0
HIGH_HZ = 20000.0

# Seconds, not samples: a tone or a hiss then reads the same level at any
# sample rate. Long enough to part low tones, short enough to place a click
WINDOW_SECONDS = 0.085

# The plot area in cells, and the figure around it in pixels
COLUMNS = 1200
ROWS = 560
WIDTH_PX = 1420
HEIGHT_PX = 664
DPI = 100

# Frames transformed at once: bounds the memory a five-minute span takes
FRAME_BATCH = 128

# One hue, light (quiet) to dark (loud), so level reads as lightness alone
RAMP = ("#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b", "#03101f")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"

FREQUENCY_TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)

# One picture at a time: each holds a decoded track and a full canvas
_RENDER_LOCK = threading.Lock()


def soundtrack_spectrogram(path, start=None, duration=None):
    """Draw `path`'s soundtrack, or the `start`/`duration` (seconds) part of it.

    `duration` left out means the rest of the track. A span running past the
    end is clipped to it. Raises NoSoundtrack for a file without one, and
    ValueError, naming the argument at fault, for a span that cannot be drawn -
    one over MAX_SPAN_SECONDS before any of it is decoded, unless the file
    states no length.

    Returns:
        (png_bytes, info) with info = {start, duration_seconds, of_seconds,
        channels, low_hz, high_hz, db_floor, db_ceiling, silent}. `of_seconds`
        is None when the file states no length and the span did not reach its
        end.
    """
    start, asked, total = _span(path, start, duration)
    # A window's worth either side, so the ends of an excerpt are read from the
    # track around it and not from a cut that would draw as a click
    begin = max(0.0, start - WINDOW_SECONDS)
    with _RENDER_LOCK:
        data, cut = extract_audio(
            path, start=begin, duration=start - begin + asked + WINDOW_SECONDS
        )
        pcm, rate = _samples(data)
        lead = int(round((start - begin) * rate))
        count = min(int(round(asked * rate)), len(pcm) - lead)
        if count < 1:
            raise ValueError(
                f"No sound to draw from {start:g}s: `duration` is shorter than "
                "one sample, or `start` is past the end of the soundtrack"
            )
        shown = count / rate
        _check_span(shown)
        if total is None and lead + count == len(pcm):
            total = start + shown
        low, high = frequency_range(rate)
        span = pcm[lead : lead + count]
        # One step of 16 bits is what a codec or dither leaves of silence
        silent = bool(span.max() <= 1 and span.min() >= -1)
        if silent:
            pcm, lead = span, 0  # and the sound either side is not drawn in it
        info = {
            "start": start,
            "duration_seconds": shown,
            "of_seconds": total,
            "channels": cut["channels"],
            "low_hz": low,
            "high_hz": high,
            "db_floor": DB_FLOOR,
            "db_ceiling": DB_CEILING,
            "silent": silent,
        }
        return _draw(levels(pcm, rate, lead, count), info), info


def _span(path, start, duration):
    """(start, seconds to decode, track length or None), refused if it cannot
    be drawn. Reads headers only."""
    shape = audio_shape(path)
    if shape is None:
        raise NoSoundtrack(f"{path} has no soundtrack")
    total = shape["duration_seconds"]
    start = 0.0 if start is None else float(start)
    # `not >=` rather than `<`: NaN fails both
    if not start >= 0:
        raise ValueError("`start` cannot be before zero")
    if duration is not None and not float(duration) > 0:
        raise ValueError("`duration` must be above zero")
    if total is not None and start >= total:
        raise ValueError(
            f"`start` {start:.2f}s is past the end of a {total:.2f}s track"
        )
    asked = math.inf if duration is None else float(duration)
    if total is not None:
        asked = min(asked, total - start)
    elif duration is None:
        # No stated length: decode just past the limit, and measure that
        asked = MAX_SPAN_SECONDS + 1.0
        return start, asked, total
    _check_span(asked)
    return start, asked, total


def _check_span(seconds):
    if seconds > MAX_SPAN_SECONDS + SPAN_TOLERANCE_SECONDS:
        raise ValueError(
            f"A spectrogram shows at most {MAX_SPAN_SECONDS:g}s, and this span is "
            f"longer. Ask for a part with `start` and `duration` (seconds)"
        )


def _samples(wav_bytes):
    """The (samples, channels) int16 array in `extract_audio`'s WAV, and its rate."""
    with wave.open(io.BytesIO(wav_bytes)) as handle:
        pcm = numpy.frombuffer(handle.readframes(handle.getnframes()), "<i2")
        return pcm.reshape(-1, handle.getnchannels()), handle.getframerate()


def frequency_range(rate):
    """(low, high) of the frequency axis for a sample rate, in Hz."""
    high = min(HIGH_HZ, rate / 2)
    if high <= LOW_HZ:
        raise ValueError(f"A {rate} Hz soundtrack holds nothing above {LOW_HZ:g} Hz")
    return LOW_HZ, high


def row_edges(rate):
    """The ROWS + 1 frequencies bounding the picture's rows, evenly spaced on
    a log scale."""
    low, high = frequency_range(rate)
    return numpy.geomspace(low, high, ROWS + 1)


def levels(pcm, rate, lead=0, count=None):
    """The level in dB of `count` of `pcm`'s (samples, channels) from sample
    `lead`, as (ROWS, COLUMNS) with row 0 lowest. The rest of `pcm` is only
    context for the windows at the two ends.

    A cell holds the loudest reading inside it, so a click survives on a long
    track and a high tone in a wide row; a sine of amplitude A reads
    20*log10(A). Channels are combined by averaging power: summing the
    waveforms would erase sound that is opposite in the two.
    """
    import scipy.fft
    import scipy.signal

    size = max(16, int(round(rate * WINDOW_SECONDS)))
    window = scipy.signal.windows.hann(size, sym=False).astype(numpy.float32)
    # The FFT's zero padding only draws the same window more finely
    fft_size = scipy.fft.next_fast_len(size * 2, real=True)
    count = len(pcm) - lead if count is None else count
    # Past the ends of the track, mirrored: a drop to zero draws as a click
    mode = "reflect" if len(pcm) > 1 else "edge"
    padded = numpy.pad(pcm, ((size, size), (0, 0)), mode=mode)

    per_column = max(1, math.ceil(count / COLUMNS / (size / 4)))
    frames = COLUMNS * per_column
    centres = (numpy.arange(frames) + 0.5) * count / frames
    firsts = numpy.round(centres).astype(int) + lead + size - size // 2

    to_rows = _row_reader(row_edges(rate), rate / fft_size, fft_size // 2 + 1)
    scale = (2.0 / (window.sum() * 32768.0)) ** 2
    offsets = numpy.arange(size)
    power = numpy.empty((frames, ROWS), numpy.float32)
    for at in range(0, frames, FRAME_BATCH):
        index = firsts[at : at + FRAME_BATCH, None] + offsets
        cut = padded[index].astype(numpy.float32) * window[:, None]
        spectrum = scipy.fft.rfft(cut, fft_size, axis=1)
        energy = (spectrum.real**2 + spectrum.imag**2).mean(axis=2) * scale
        power[at : at + FRAME_BATCH] = to_rows(energy)
    cells = power.reshape(COLUMNS, per_column, ROWS).max(axis=1).T
    return 10.0 * numpy.log10(numpy.maximum(cells, 1e-20))


def _row_reader(edges, bin_hz, bins):
    """A function from (frames, bins) power to (frames, ROWS): the loudest bin
    in a row, or between bins where a low row is narrower than one."""
    centres = numpy.sqrt(edges[:-1] * edges[1:]) / bin_hz
    below = numpy.clip(centres.astype(int), 0, bins - 2)
    part = (centres - below).astype(numpy.float32)
    first = numpy.ceil(edges[:-1] / bin_hz).astype(int)
    last = numpy.minimum(numpy.ceil(edges[1:] / bin_hz).astype(int), bins)
    held = [(row, a, b) for row, (a, b) in enumerate(zip(first, last)) if b > a]

    def read(energy):
        rows = energy[:, below] * (1 - part) + energy[:, below + 1] * part
        for row, a, b in held:
            rows[:, row] = numpy.maximum(rows[:, row], energy[:, a:b].max(axis=1))
        return rows

    return read


def _draw(cells, info):
    """The labelled picture as PNG bytes, always WIDTH_PX by HEIGHT_PX."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    figure = Figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI)
    FigureCanvasAgg(figure)
    figure.set_facecolor(SURFACE)
    # Placed in pixels so that a cell is a pixel
    left, bottom = 100, 62
    axes = figure.add_axes(
        [left / WIDTH_PX, bottom / HEIGHT_PX, COLUMNS / WIDTH_PX, ROWS / HEIGHT_PX]
    )
    low, high = math.log10(info["low_hz"]), math.log10(info["high_hz"])
    first = info["start"]
    image = axes.imshow(
        cells,
        cmap=LinearSegmentedColormap.from_list("level", RAMP),
        vmin=DB_FLOOR,
        vmax=DB_CEILING,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(first, first + info["duration_seconds"], low, high),
    )
    ticks = [hz for hz in FREQUENCY_TICKS if info["low_hz"] <= hz <= info["high_hz"]]
    axes.set_yticks(
        [math.log10(hz) for hz in ticks],
        [f"{hz // 1000} kHz" if hz >= 1000 else f"{hz} Hz" for hz in ticks],
    )
    axes.xaxis.set_major_locator(MaxNLocator(nbins=12, steps=[1, 2, 5, 10]))
    seconds = ScalarFormatter(useOffset=False)
    seconds.set_scientific(False)
    axes.xaxis.set_major_formatter(seconds)
    axes.set_xlabel("Time in the track (seconds)", color=INK, fontsize=12)
    axes.set_ylabel("Frequency", color=INK, fontsize=12)
    axes.set_title(span_text(info), color=INK, fontsize=13, loc="left", pad=10)
    # No grid: a line across the picture reads as a tone, one down it as a click
    if info["silent"]:
        axes.text(
            0.5,
            0.5,
            "Silent: no signal in this span",
            transform=axes.transAxes,
            ha="center",
            color=INK,
            fontsize=16,
        )

    bar_axes = figure.add_axes(
        [1324 / WIDTH_PX, bottom / HEIGHT_PX, 18 / WIDTH_PX, ROWS / HEIGHT_PX]
    )
    bar = figure.colorbar(image, cax=bar_axes)
    bar.set_label("Level (dB, 0 = full-scale tone)", color=INK, fontsize=12)
    for each in (axes, bar_axes):
        each.tick_params(colors=INK_SECONDARY, labelsize=11, length=4)
        for spine in each.spines.values():
            spine.set_color(INK_SECONDARY)
            spine.set_linewidth(0.6)
    bar.outline.set_linewidth(0.6)

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def span_text(info):
    """What part of the track is shown, as "5 s to 8 s of a 10.04 s track"."""
    start, length, total = info["start"], info["duration_seconds"], info["of_seconds"]
    # Milliseconds, or finer when the span itself is a few of them
    places = max(3, 1 - math.floor(math.log10(length)))
    shown = f"{_seconds(start, places)} s to {_seconds(start + length, places)} s"
    return shown if total is None else f"{shown} of a {_seconds(total, 3)} s track"


def _seconds(value, places):
    return f"{value:.{places}f}".rstrip("0").rstrip(".")
