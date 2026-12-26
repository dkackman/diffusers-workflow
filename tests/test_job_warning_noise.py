"""#2236: quiet one-frame tails do not warn, and a mixed-rates warning
counts the common rate rather than listing every track."""

import numpy
import pytest

from dw.events import RunContext, activate_context, deactivate_context
from dw.media_types import AudioVideo
from dw.tasks.audio_slice import slice_audio
from dw.tasks.audio_utils import mix_audio
from dw.tasks.concat_videos import concat_videos

RATE = 8000


def events_of(call, kind):
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        call()
    finally:
        deactivate_context(token)
    return [e for e in events if e.get("kind") == kind]


def trims(tail_ms, peak_dbfs):
    kept = numpy.full((1, 4 * RATE), 0.5, dtype=numpy.float32)
    tail = numpy.full(
        (1, int(tail_ms * RATE / 1000)), 10 ** (peak_dbfs / 20), dtype=numpy.float32
    )
    source = numpy.concatenate([kept, tail], axis=1)
    return events_of(
        lambda: slice_audio(source, duration_seconds=4.0, sample_rate=RATE),
        "slice_trimmed_tail",
    )


@pytest.mark.parametrize(
    "tail_ms,peak_dbfs,warnings",
    [
        (30, -37.0, 0),
        (30, -20.0, 1),
        (30, -6.0, 1),
        (60, -60.0, 1),
        (150, -60.0, 1),
    ],
)
def test_only_a_short_and_quiet_tail_is_silent(tail_ms, peak_dbfs, warnings):
    assert len(trims(tail_ms, peak_dbfs)) == warnings


def track(rate):
    return AudioVideo([], numpy.full((1, rate), 0.1, dtype=numpy.float32), rate)


def test_a_many_track_mix_counts_the_common_rate_and_names_the_odd_ones():
    tracks = [track(48000) for _ in range(5)] + [track(44100)]
    (warning,) = events_of(lambda: mix_audio(tracks), "sample_rate_mismatch")
    assert "(48000 Hz: 5 tracks; 44100 Hz: track 6)" in warning["message"]
    assert "Do not pass 'sample_rate'" in warning["message"]
    assert len(warning["sample_rates"]) == 6


def test_three_tracks_at_a_rate_are_still_named():
    tracks = [track(48000) for _ in range(3)] + [track(44100)]
    (warning,) = events_of(lambda: mix_audio(tracks), "sample_rate_mismatch")
    assert (
        "48000 Hz: track 1, track 2, track 3; 44100 Hz: track 4" in (warning["message"])
    )


def test_a_two_input_join_names_both():
    def video(rate):
        frames = [numpy.zeros((8, 8, 3), dtype=numpy.uint8)] * 8
        return AudioVideo(frames, numpy.full((1, rate), 0.1, numpy.float32), rate)

    (warning,) = events_of(
        lambda: concat_videos([video(48000), video(44100)], fps=8),
        "sample_rate_mismatch",
    )
    assert "(48000 Hz: video 1; 44100 Hz: video 2)" in warning["message"]
