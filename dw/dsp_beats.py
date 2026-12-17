"""The beat tracker: onset envelope, tempo and beats (#600).

Pure signal processing like `dw/dsp.py`, which it reads the dBFS conversion
from: numpy and scipy, nothing from the rest of dw. `onset_envelope` and
`envelope_lag` also serve `dw/tasks/measure_sync.py`.
"""

import math

import numpy
import scipy.ndimage
import scipy.signal

from .dsp import SILENCE_DBFS, dbfs

# Beat tracking (#600). The onset envelope is spectral flux - the positive
# frame-to-frame rise of the log-compressed magnitude spectrum - on a 10 ms
# hop over a ~23 ms window; tempo is the autocorrelation peak of that
# envelope under a log-normal prior; the beats are Ellis's dynamic programme
# (2007), which trades onset strength against keeping each interval near the
# tempo's period
ONSET_HOP_SECONDS = 0.01
ONSET_WINDOW_SECONDS = 0.023
ONSET_LOG_GAIN = 1000.0
# The tempo prior: centred on 120 BPM an octave wide, or on a caller's hint
# half an octave wide
TEMPO_PRIOR_BPM = 120.0
TEMPO_PRIOR_OCTAVES = 1.0
TEMPO_HINT_OCTAVES = 0.5
# When the caller's range holds no clear pulse, the pulse is looked for over
# this range and folded into the caller's by octaves - an 86 BPM song asked
# for at 140-200 is tracked at 172
TEMPO_SEARCH_BPM = (30.0, 300.0)
# The envelope's drift is taken out over this window before its
# autocorrelation: a level change slower than this is not a pulse
TEMPO_DETREND_SECONDS = 1.0
# How strongly the programme holds an interval to the period: the penalty is
# BEAT_TIGHTNESS * log(interval / period)^2
BEAT_TIGHTNESS = 100.0
# An envelope is too flat to track when its autocorrelation at the tempo lag
# is under this fraction of its energy (noise, a held tone) or its peak is
# under this many times its mean (swells with no attack)
TRACKABLE_MIN_PERIODICITY = 0.2
TRACKABLE_MIN_CREST = 3.0
# A tracked pulse is believed when its periodicity is at least this, or when
# its beats stand clear of the envelope's noise floor: their median onset at
# least this many robust deviations (1.4826 MAD) above the envelope's median.
# A noise bed, however loud, gives the programme only its own bumps to land
# on - about 2 deviations - and a weak periodicity; a song has one or the other
CONFIDENT_PERIODICITY = 0.3
CONFIDENT_SALIENCE = 3.0
# A beat at the head or tail is trimmed while its onset is under this
# fraction of the RMS onset at the beats: the programme keeps stepping
# through an intro's silence at the period, onto nothing
BEAT_TRIM_FRACTION = 0.5
# An end beat further than this fraction of the period (or two frames) off
# the period from its neighbour is dropped, and the ends re-extended one
# period at a time onto an onset within that distance: the programme's ends
# have a neighbour on one side only, and settle on a tone's release or a
# late transient instead of the beat
BEAT_EDGE_TOLERANCE = 0.06
# ...onto an onset standing at least this fraction of the weaker beats'
# prominence (the 10th percentile's) above the envelope around it: a soft
# end beat a period from its neighbour counts, a bump in a noise bed
# after the music stops does not
BEAT_EXTEND_FRACTION = 0.75
# The RMS-peak fallback: 50 ms windows on the onset hop, peaks at least this
# prominent relative to the envelope's range
RMS_PEAK_WINDOW_SECONDS = 0.05
RMS_PEAK_PROMINENCE = 0.1


def onset_envelope(mono, sample_rate):
    """(envelope, frames per second): spectral flux on a 10 ms hop.

    Frame k is centred on k / rate seconds, so a frame index divided by the
    rate is a time in the track.
    """
    hop = max(1, int(round(sample_rate * ONSET_HOP_SECONDS)))
    window = 1 << int(math.ceil(math.log2(ONSET_WINDOW_SECONDS * sample_rate)))
    window = max(window, hop + 1)
    if mono.shape[0] < window:
        return numpy.zeros(0), sample_rate / hop
    _, _, spectrum = scipy.signal.stft(
        mono, sample_rate, nperseg=window, noverlap=window - hop, padded=True
    )
    magnitude = numpy.log1p(ONSET_LOG_GAIN * numpy.abs(spectrum))
    # Frame 0 rises from silence, so a hit at 0 s is an onset
    flux = numpy.maximum(0.0, numpy.diff(magnitude, axis=1, prepend=0.0))
    return flux.mean(axis=0), sample_rate / hop


def envelope_lag(envelope, reference, rate, max_lag_seconds):
    """(lag in seconds, correlation) of `envelope` against `reference`.

    Both are onset envelopes at the same frame rate. The lag is positive when
    `envelope` shows an event later than `reference` does: sliding the
    reference that far later lines the two up. The correlation is the
    normalised (Pearson) coefficient at that lag, 1 for the same envelope and
    near 0 for unrelated ones. (None, 0.0) when either envelope is flat, which
    has no shape to line up, or too short to hold the lag searched.
    """
    envelope = numpy.asarray(envelope, dtype=numpy.float64)
    reference = numpy.asarray(reference, dtype=numpy.float64)
    if envelope.size < 2 or reference.size < 2:
        return None, 0.0
    envelope = envelope - envelope.mean()
    reference = reference - reference.mean()
    norm = math.sqrt(float(envelope @ envelope) * float(reference @ reference))
    if norm <= 1e-12:
        return None, 0.0
    # full[k] pairs envelope[n + lag] with reference[n], lag = k - (len(ref) - 1)
    full = scipy.signal.correlate(envelope, reference, mode="full", method="fft")
    zero = reference.size - 1
    reach = int(round(max_lag_seconds * rate))
    low, high = max(zero - reach, 0), min(zero + reach, full.size - 1)
    window = full[low : high + 1]
    best = int(numpy.argmax(window))
    return (low + best - zero) / rate, float(window[best] / norm)


def fold_bpm(bpm, min_bpm, max_bpm, centre=TEMPO_PRIOR_BPM):
    """bpm moved by octaves into [min_bpm, max_bpm], the octave nearest
    `centre` when more than one fits; None when none does."""
    if bpm is None or bpm <= 0:
        return None
    if min_bpm <= bpm <= max_bpm:
        return bpm
    fits = [
        bpm * 2.0**octave
        for octave in range(-4, 5)
        if min_bpm <= bpm * 2.0**octave <= max_bpm
    ]
    return min(fits, key=lambda fit: abs(math.log2(fit / centre)), default=None)


def detrended(envelope, rate):
    """The envelope less its moving mean over TEMPO_DETREND_SECONDS.

    A level that drifts - a fade, a swell, a loud first second of room tone -
    correlates with itself at every lag, which reads as a pulse at whatever
    lag the prior favours. A moving mean is a linear filter, so a pulse
    stays periodic at its own period and only the drift goes.
    """
    if envelope.size < 2:
        return envelope - envelope.mean() if envelope.size else envelope
    # Frame 0 is the rise from silence, not part of the drift
    envelope = envelope.copy()
    envelope[0] = numpy.median(envelope[1:])
    width = max(1, min(envelope.size, int(round(TEMPO_DETREND_SECONDS * rate))))
    return envelope - scipy.ndimage.uniform_filter1d(envelope, width, mode="reflect")


def estimate_tempo(envelope, rate, min_bpm, max_bpm, hint_bpm=None):
    """(bpm, periodicity, missed_pulse_bpm) from the envelope's autocorrelation.

    The tempo is searched for in the range, and the pulse over
    TEMPO_SEARCH_BPM; when the pulse is the more periodic of the two it is
    folded into the range by octaves and wins. When no octave of it fits, the
    range's best tempo is kept and `missed_pulse_bpm` is the pulse it misses;
    otherwise that is None. `periodicity` is the normalized
    autocorrelation at the pulse, 0 to 1. (None, 0.0, None) when the envelope
    holds no energy or the range no lag; a bpm is always in the range.
    """
    centred = detrended(envelope, rate)
    count = centred.shape[0]
    if count < 2:
        return None, 0.0, None
    correlation = scipy.signal.correlate(centred, centred, mode="full", method="fft")
    correlation = correlation[count - 1 :]
    if correlation[0] <= 0:
        return None, 0.0, None
    correlation = correlation / correlation[0]
    centre = TEMPO_PRIOR_BPM if hint_bpm is None else hint_bpm
    width = TEMPO_PRIOR_OCTAVES if hint_bpm is None else TEMPO_HINT_OCTAVES

    def best(low_bpm, high_bpm):
        low = max(1, int(math.floor(rate * 60.0 / high_bpm)))
        high = min(count - 2, int(math.ceil(rate * 60.0 / low_bpm)))
        if high < low:
            return None, 0.0
        lags = numpy.arange(low, high + 1)
        prior = numpy.exp(-0.5 * (numpy.log2(60.0 * rate / lags / centre) / width) ** 2)
        lag = lags[int(numpy.argmax(correlation[lags] * prior))]
        # Parabolic interpolation between the lags either side
        before, at, after = correlation[lag - 1], correlation[lag], correlation[lag + 1]
        curvature = before - 2.0 * at + after
        shift = 0.5 * (before - after) / curvature if curvature < 0 else 0.0
        bpm = min(max(60.0 * rate / (lag + shift), low_bpm), high_bpm)
        return bpm, float(max(at, 0.0))

    bpm, periodicity = best(min_bpm, max_bpm)
    if bpm is None:
        return bpm, periodicity, None
    # The range's best is held against the pulse found over the wide range:
    # a half-time song's strongest period is under 60 BPM, and its octaves
    # in the range share the field with the song's other repeats - a
    # subdivision, a riff - which the prior alone can pick instead
    pulse, pulse_periodicity = best(*TEMPO_SEARCH_BPM)
    if pulse is None or pulse_periodicity <= periodicity:
        return bpm, periodicity, None
    folded = fold_bpm(pulse, min_bpm, max_bpm, centre)
    if folded is None:
        return bpm, pulse_periodicity, pulse
    return folded, pulse_periodicity, None


def is_trackable(envelope, periodicity):
    """Whether an onset envelope has the attacks and the periodicity to track."""
    if not envelope.size or periodicity < TRACKABLE_MIN_PERIODICITY:
        return False
    mean = envelope.mean()
    return mean > 0 and envelope.max() / mean >= TRACKABLE_MIN_CREST


def beat_salience(envelope, beat_frames):
    """How far the beats' median onset stands above the envelope's median, in
    robust deviations (1.4826 MAD); frame 0, the rise from silence, is left
    out of the floor. Infinite when the envelope off the beats is flat."""
    if not beat_frames.shape[0] or envelope.shape[0] < 2:
        return 0.0
    rest = envelope[1:]
    median = float(numpy.median(rest))
    spread = 1.4826 * float(numpy.median(numpy.abs(rest - median)))
    lift = float(numpy.median(envelope[beat_frames])) - median
    if spread <= 0:
        return math.inf if lift > 0 else 0.0
    return lift / spread


def is_confident(envelope, beat_frames, periodicity):
    """Whether tracked beats are a pulse rather than a noise bed's bumps."""
    return (
        periodicity >= CONFIDENT_PERIODICITY
        or beat_salience(envelope, beat_frames) >= CONFIDENT_SALIENCE
    )


def track_beats(envelope, rate, bpm, tightness=BEAT_TIGHTNESS):
    """Beat frame indices by dynamic programming, leading and trailing beats
    that land on next to nothing trimmed and the ends settled on the period.

    Frame 0 is left out of the programme: it holds the track's rise from
    silence whether or not a beat falls there, so only settling the ends
    can put a beat on it, and only when it is a period from the next.
    """
    count = envelope.shape[0]
    period = rate * 60.0 / bpm
    if count < 2 or envelope[1:].std() <= 0:
        return numpy.zeros(0, dtype=int)
    local = envelope / envelope[1:].std()
    local[0] = 0.0
    score = local.copy()
    backlink = numpy.full(count, -1, dtype=int)
    steps = numpy.arange(max(1, int(round(period / 2))), int(round(2 * period)) + 1)
    penalty = -tightness * numpy.log(steps / period) ** 2
    for frame in range(int(steps[0]), count):
        reachable = steps <= frame
        previous = frame - steps[reachable]
        candidates = score[previous] + penalty[reachable]
        best = int(numpy.argmax(candidates))
        if candidates[best] > 0:
            score[frame] = local[frame] + candidates[best]
            backlink[frame] = previous[best]
    peaks = scipy.signal.argrelmax(score)[0]
    if not peaks.size:
        return numpy.zeros(0, dtype=int)
    last = peaks[score[peaks] >= 0.5 * numpy.median(score[peaks])][-1]
    beats = [int(last)]
    while backlink[beats[-1]] >= 0:
        beats.append(int(backlink[beats[-1]]))
    beats = numpy.array(beats[::-1], dtype=int)
    strength = envelope[beats]
    floor = BEAT_TRIM_FRACTION * math.sqrt(float(numpy.mean(strength**2)))
    kept = numpy.nonzero(strength >= floor)[0]
    if not kept.size:
        return numpy.zeros(0, dtype=int)
    kept = beats[kept[0] : kept[-1] + 1]
    floor = BEAT_EXTEND_FRACTION * float(
        numpy.percentile([_prominence(envelope, frame, period) for frame in kept], 10)
    )
    return _settle_ends(list(kept), envelope, period, floor)


def _prominence(envelope, frame, period):
    """How far the envelope at frame stands above its median over the half
    period either side."""
    half = max(1, int(round(period / 2)))
    around = envelope[max(0, frame - half) : frame + half + 1]
    return float(envelope[frame] - numpy.median(around))


def _settle_ends(beats, envelope, period, floor):
    """The beat frames with off-period end beats dropped, then the ends
    extended a period at a time while an onset of at least `floor`
    prominence is there."""
    tolerance = max(2.0, BEAT_EDGE_TOLERANCE * period)
    while len(beats) >= 3 and abs(beats[-1] - beats[-2] - period) > tolerance:
        beats.pop()
    while len(beats) >= 3 and abs(beats[1] - beats[0] - period) > tolerance:
        beats.pop(0)
    reach = int(round(tolerance))

    def onset_near(centre):
        low = max(0, int(round(centre)) - reach)
        high = min(envelope.shape[0], int(round(centre)) + reach + 1)
        if low >= high:
            return None
        frame = low + int(numpy.argmax(envelope[low:high]))
        return frame if _prominence(envelope, frame, period) >= floor else None

    while (frame := onset_near(beats[-1] + period)) is not None and frame > beats[-1]:
        beats.append(frame)
    while (frame := onset_near(beats[0] - period)) is not None and frame < beats[0]:
        beats.insert(0, frame)
    return numpy.array(beats, dtype=int)


def rms_peaks(mono, sample_rate, max_bpm):
    """(peak times in seconds, peak level in dBFS) of a 50 ms RMS envelope,
    peaks at least one max_bpm period apart - the fallback for a track with
    no attacks to find onsets in."""
    hop = max(1, int(round(sample_rate * ONSET_HOP_SECONDS)))
    window = max(hop, int(round(sample_rate * RMS_PEAK_WINDOW_SECONDS)))
    if mono.shape[0] < window:
        return numpy.zeros(0), SILENCE_DBFS
    frames = numpy.lib.stride_tricks.sliding_window_view(mono, window)[::hop]
    envelope = numpy.sqrt(numpy.mean(frames**2, axis=1))
    loudest = float(envelope.max())
    span = loudest - float(envelope.min())
    if span <= 0:
        return numpy.zeros(0), dbfs(loudest, floor=SILENCE_DBFS)
    peaks, _ = scipy.signal.find_peaks(
        envelope,
        distance=max(1, int(round(sample_rate / hop * 60.0 / max_bpm))),
        prominence=RMS_PEAK_PROMINENCE * span,
    )
    return (peaks * hop + window / 2.0) / sample_rate, dbfs(loudest, floor=SILENCE_DBFS)


def downbeat_phase(envelope, beat_frames, meter=4, margin=1.1):
    """Which of `meter` beat positions (0 to meter-1) the bars start on: the
    phase whose beats carry the most onset, when it beats the next by
    `margin`; None when no phase stands out or there are under two bars."""
    if beat_frames.shape[0] < 2 * meter:
        return None
    strength = envelope[beat_frames]
    means = sorted(
        ((float(strength[phase::meter].mean()), phase) for phase in range(meter)),
        reverse=True,
    )
    if means[0][0] <= 0 or means[0][0] < margin * means[1][0]:
        return None
    return means[0][1]
