"""Waveform utilities for audio tasks and segment-chained video generation.

Waveforms are handled as (channels, samples) float32 numpy arrays throughout -
as_channels_samples normalizes the shapes pipelines and files actually produce
into that layout. The slice_audio task is `audio_slice.py`, which reads
`as_track` and `waveform_and_rate` from here; this module never imports it.
The level, dead-air and noise-floor measures the assessment probes report
(`measure_dead_air`, `measure_noise_floor`) are here too.
"""

import io
import os
import logging

import numpy
import soundfile

from .. import dsp
from ..assessment_rules import DEAD_AIR_FLOOR_DBFS
from ..dsp import (
    as_channels_samples,
    fade_curve,
    matched_channels,
    resample_waveform,
)
from ..events import emit_log, emit_warning
from ..media_types import AudioTrack, warn_on_rate_override
from ..task_domains import (
    as_number,
    check_arguments,
    real_number,
    slice_region,
    whole_number,
)
from .audio_regions import apply_gain, merge_spans, ramped_edges, read_regions
from .bed_length import bed_samples, measure_length_of
from .bed_level import level_bed
from .joins import crossfade_concat
from .mix_offsets import offset_starts, track_count_problems, warn_offset_past_end
from ..security import (
    validate_file_extension,
    ALLOWED_AUDIO_EXTENSIONS,
)

logger = logging.getLogger("dw")


def load_audio(location, base_dir=None):
    """Load an audio file from a local path or http(s) URL.

    A video file loads too, and contributes the track muxed into it: the cut
    an earlier run wrote is exactly what a scoring pass wants to mix under,
    and refusing its extension made an agent extract the audio by hand
    (2026-09-08). A video without an audio stream is an error, not silence.

    Returns:
        Tuple of a (channels, samples) float32 waveform and its sample rate
    """
    from ..security import ALLOWED_VIDEO_EXTENSIONS

    extension = os.path.splitext(location.split("?", 1)[0])[1].lower()
    if extension in ALLOWED_VIDEO_EXTENSIONS:
        from .video_utils import load_audio_video

        video = load_audio_video(location, base_dir=base_dir)
        if video.audio is None:
            raise ValueError(
                f"{location} carries no audio track - a video's soundtrack is "
                "what an audio task takes from it"
            )
        return as_channels_samples(video.audio), video.sample_rate

    if location.startswith(("http://", "https://")):
        from ..outbound import safe_get

        logger.debug(f"Downloading audio from {location}")
        response = safe_get(location, "an audio argument", timeout=60)
        data, sample_rate = soundfile.read(
            io.BytesIO(response.content), dtype="float32"
        )
    else:
        from ..locations import validate_media_path

        validated_path = validate_media_path(location, base_dir, "an audio argument")
        validate_file_extension(validated_path, ALLOWED_AUDIO_EXTENSIONS)
        logger.debug(f"Reading audio from {validated_path}")
        data, sample_rate = soundfile.read(validated_path, dtype="float32")

    # soundfile returns (samples,) or (samples, channels)
    return as_channels_samples(data), sample_rate


def as_track(
    waveform,
    sample_rate,
    command="an audio task",
    source_mean_dbfs=None,
    asked_seconds=None,
    snapped_seconds=None,
):
    """An audio task's return value: the waveform with the rate it is at.

    Every one of these commands already knows the rate - it was given, or it
    came off the file or the video the track was taken from - and dropping it
    on the way out made the next command in the chain ask for it again. A
    resample fed straight from a slice failed for want of a number the slice
    had read and thrown away (2026-09-11). An AudioTrack carries it, and
    everything downstream of audio reads '.audio'/'.sample_rate' already; a
    'sample_rate' the workflow declares on the result still wins at save.

    A rate that is not a rate stops here. Saving falls back to 44100 Hz for a
    track that carries none (DEFAULT_AUDIO_SAMPLE_RATE in result.py), so a
    zero handed through would have been written as a 44100 Hz header over
    samples at some other rate - the same audio at the wrong speed and pitch,
    reported as a success (#140). There is no waveform whose rate is zero, so
    the only thing to do with one is refuse it.
    """
    rate = int(sample_rate) if sample_rate is not None else 0
    if rate <= 0:
        raise ValueError(
            f"{command} ended up with a sample rate of {sample_rate!r}, which "
            f"is not a rate. Labelling a waveform with a rate it is not at "
            f"changes its speed and pitch, so it is refused rather than "
            f"written"
        )
    return AudioTrack(
        numpy.ascontiguousarray(waveform),
        rate,
        source_mean_dbfs=source_mean_dbfs,
        asked_seconds=asked_seconds,
        snapped_seconds=snapped_seconds,
    )


def gain_audio(
    audio,
    gain_db,
    start_seconds=None,
    duration_seconds=None,
    start_frame=None,
    num_frames=None,
    fps=None,
    sample_rate=None,
    regions=None,
    ramp_ms=0,
):
    """Task command: apply a gain to one or more regions of an audio track.

    The region is addressed the same way slice_audio's is - either in
    seconds (start_seconds + duration_seconds) or in video frames
    (start_frame + num_frames + fps). Everything outside the region is
    passed through unchanged, so ducking a scene under another is one step
    rather than the slice/gain/mix/rejoin/pair_audio chain that was
    previously the only way to apply a gain to part of a track rather than
    all of it (#187). With no region given at all, the gain applies to the
    whole track - the same "no region means everything" reading mix_audio's
    gains use, and the obvious meaning of "duck this clip by 8 dB" (#395).
    To gain everything from some point on, give just start_seconds=0 (or
    start_frame=0 + fps) and leave duration_seconds/num_frames unset, which
    runs to the end of the track without the caller needing to already know
    how long that is.

    Several stretches are one step too (#1972): `regions` lists them as
    {start_seconds, duration_seconds}, up to 32, gained together in one
    pass. Regions that overlap or touch are merged into one. `regions` is
    refused beside the single-region arguments, and an empty list is refused
    rather than read as the whole track, so a pasted empty list cannot mute
    a shot (`dw/tasks/audio_regions.py` holds the rules validation shares).

    `ramp_ms` puts a linear ramp of that length at each edge of every region,
    inside it, so a mute fades rather than clicks. An edge flush with the
    track's start or end has nothing to click against and takes no ramp, so a
    mute that runs to the end of the file stays down to its last sample
    (#1975). It is clamped to fit a region too short for its ramps (warned). The default 0 is the hard
    edge every existing workflow has, with the same output. The whole-track
    form has no edge inside the track, so it takes no ramp.

    Unlike slice_audio, a region reaching past the end of the track is
    clipped to it rather than zero-padded: there is no silence there to
    gain, only the end of the real material.

    A file's or video's own sample rate is read automatically; sample_rate
    is for a waveform passed directly, or to override what a file carries -
    which relabels the waveform at that rate rather than resampling it, the
    same caveat slice_audio's sample_rate carries (#180).

    Args:
        audio: Path or URL of an audio file (or of a video file, whose
            soundtrack is taken), a generated video carrying its own
            soundtrack, or a waveform (which needs sample_rate alongside it)
        gain_db: Gain to apply within the region, in decibels - negative
            ducks it, positive boosts it
        start_seconds: Start of the region, in seconds. Omitted along with
            every other region argument, the gain applies to the whole track
        duration_seconds: Length of the region, in seconds
        start_frame: Start of the region, in video frames
        num_frames: Length of the region, in video frames
        fps: Frame rate used to convert start_frame/num_frames to samples
        sample_rate: Sample rate of a waveform passed directly; given for a
            file or a video it overrides the rate they carry
        regions: A list of {start_seconds, duration_seconds} (start at least
            0, duration above 0, at most 32 entries; the list may not be
            empty, an empty list is refused) gained together, in place of
            the single-region arguments
        ramp_ms: Length of the linear ramp at each region edge inside the
            track, inside the region, in milliseconds; 0 (the default) is a
            hard edge

    Returns:
        An AudioTrack holding the whole track with the regions' gain
        applied, and the rate it is at
    """
    command = "gain_audio"
    start_seconds = real_number(start_seconds, "start_seconds", command)
    duration_seconds = real_number(duration_seconds, "duration_seconds", command)
    start_frame = whole_number(start_frame, "start_frame", command)
    num_frames = whole_number(num_frames, "num_frames", command)
    fps = real_number(fps, "fps", command, exact=True)
    gain_db = real_number(gain_db, "gain_db", command)
    ramp_ms = real_number(ramp_ms, "ramp_ms", command)

    check_arguments(
        "gain_audio",
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        start_frame=start_frame,
        num_frames=num_frames,
        fps=fps,
        sample_rate=sample_rate,
        ramp_ms=ramp_ms,
    )
    asked_regions = None
    if regions is not None:
        asked_regions = read_regions(
            {
                "regions": regions,
                "start_seconds": start_seconds,
                "duration_seconds": duration_seconds,
                "start_frame": start_frame,
                "num_frames": num_frames,
            }
        )

    waveform, sample_rate = waveform_and_rate(audio, sample_rate, "gain_audio")
    total = waveform.shape[1]

    asked, whole_track = _asked_spans(
        asked_regions,
        start_seconds,
        duration_seconds,
        start_frame,
        num_frames,
        fps,
        sample_rate,
        total,
    )

    clipped = [
        (max(0, min(start, total)), max(0, min(end, total))) for start, end in asked
    ]
    spans = merge_spans(clipped)
    ramp_samples = 0 if whole_track else int(round((ramp_ms or 0) * sample_rate / 1000))
    gain = 10 ** (gain_db / 20)
    gained, ramps = apply_gain(waveform, spans, gain, ramp_samples)

    _log_gain(
        gain_db,
        spans,
        ramps,
        ramp_ms or 0,
        ramp_samples,
        len(asked),
        whole_track,
        sample_rate,
        total,
    )
    return as_track(gained, sample_rate, "gain_audio")


def _asked_spans(
    asked_regions,
    start_seconds,
    duration_seconds,
    start_frame,
    num_frames,
    fps,
    sample_rate,
    total,
):
    """The sample spans gain_audio was asked for, and whether that is the whole track.

    One span per `regions` entry, else one for the seconds or frames form, else the
    whole track. Spans are not yet clipped to the track or merged.
    """
    if asked_regions is not None:
        spans = []
        for start, length in asked_regions:
            first = int(round(start * sample_rate))
            spans.append((first, first + int(round(length * sample_rate))))
        return spans, False
    if start_seconds is not None or duration_seconds is not None:
        start = int(round((start_seconds or 0) * sample_rate))
        length = (
            max(total - start, 0)
            if duration_seconds is None
            else int(round(duration_seconds * sample_rate))
        )
        return [(start, start + max(length, 0))], False
    if start_frame is not None or num_frames is not None:
        if fps is None:
            raise ValueError("gain_audio needs 'fps' to address a region in frames")
        start, length = slice_region(
            sample_rate,
            start_frame=start_frame,
            num_frames=num_frames,
            fps=fps,
            total=total,
        )
        return [(start, start + max(length, 0))], False
    return [(0, total)], True


def _log_gain(
    gain_db, spans, ramps, ramp_ms, ramp_samples, asked, whole_track, sample_rate, total
):
    """gain_audio's #294 log line - every region as it landed and the ramp -
    and the warning for a ramp clamped to half a region."""
    rate = float(sample_rate)
    landed = [
        {
            "start_seconds": start / rate,
            "duration_seconds": (end - start) / rate,
            "ramp_ms": ramp * 1000 / rate,
        }
        for (start, end), ramp in zip(spans, ramps)
    ]
    where = (
        ", ".join(f"{start / rate:.3f}-{end / rate:.3f} s" for start, end in spans)
        or "nothing (every region lies past the end of the track)"
    )
    merged = (
        f"; {asked} regions merged into {len(spans)}"
        if not whole_track and len(spans) < asked
        else ""
    )
    ramp_text = "no ramp" if not ramp_samples else f"{ramp_ms:g} ms ramp"
    if ramp_samples and any(
        ramped_edges(start, end, total) < 2 for start, end in spans
    ):
        ramp_text += ", none at the track's start or end"
    first = spans[0] if spans else (0, 0)
    emit_log(
        f"gain_audio: {gain_db:.1f} dB over {where} "
        f"({ramp_text}{merged}; @ {sample_rate} Hz)",
        command="gain_audio",
        gain_db=gain_db,
        start_seconds=first[0] / rate,
        duration_seconds=(first[1] - first[0]) / rate,
        start_sample=first[0],
        end_sample=first[1],
        sample_rate=sample_rate,
        regions=landed,
        regions_asked=asked,
        ramp_ms=ramp_ms,
    )
    # a span with no edge inside the track takes no ramp by design, not by clamping
    clamped = [
        region
        for region, ramp, (start, end) in zip(landed, ramps, spans)
        if ramp < ramp_samples and ramped_edges(start, end, total)
    ]
    if clamped:
        emit_warning(
            f"gain_audio: the {ramp_ms:g} ms ramp is longer than half of "
            + ", ".join(
                f"the {r['start_seconds']:.3f}-"
                f"{r['start_seconds'] + r['duration_seconds']:.3f} s region"
                for r in clamped
            )
            + "; each was clamped to half its region "
            + "("
            + ", ".join(f"{r['ramp_ms']:.1f} ms" for r in clamped)
            + ")",
            kind="gain_ramp_clamped",
            command="gain_audio",
            ramp_ms=ramp_ms,
            regions=clamped,
        )


def resample_audio(audio, target_sample_rate, sample_rate=None):
    """Task command: resample an audio track to a different sample rate.

    MiniMax H3 conditions on audio at its audio VAE's own rate and resamples
    anything else with torchaudio, which dw does not depend on. Resampling a
    supplied recording once, up front, feeds the pipeline what it already wants
    and keeps the dependency out - PyAV, which dw needs for video anyway, does
    the conversion.

    Args:
        audio: Path or URL of an audio file (or of a video file, whose
            soundtrack is taken), a video generated with a
            soundtrack (which brings its sample rate along), or a waveform
            (which needs sample_rate alongside it)
        target_sample_rate: Rate to convert to
        sample_rate: Sample rate of a waveform passed directly; given for a
            file or a video it overrides the rate they carry

    Returns:
        An AudioTrack holding the resampled waveform and its new rate
    """
    target_sample_rate = whole_number(
        target_sample_rate, "target_sample_rate", "resample_audio"
    )
    # A zero or negative rate is not a rate. It used to reach PyAV's resampler,
    # which left the samples alone, and then the save, which fell back to
    # 44100 Hz - the original audio under a header 38% off, reported as a
    # success (#140)
    check_arguments(
        "resample_audio",
        target_sample_rate=target_sample_rate,
        sample_rate=sample_rate,
    )
    waveform, sample_rate = waveform_and_rate(audio, sample_rate, "resample_audio")
    resampled = resample_waveform(waveform, sample_rate, target_sample_rate)
    noop = sample_rate == target_sample_rate
    emit_log(
        f"resample_audio: already {target_sample_rate} Hz, unchanged, "
        f"{resampled.shape[-1] / target_sample_rate:.2f} s"
        if noop
        else f"resample_audio: {sample_rate} → {target_sample_rate} Hz, "
        f"{resampled.shape[-1] / target_sample_rate:.2f} s",
        command="resample_audio",
        source_sample_rate=sample_rate,
        target_sample_rate=target_sample_rate,
        seconds=round(resampled.shape[-1] / target_sample_rate, 2),
    )
    return as_track(
        resampled,
        target_sample_rate,
        "resample_audio",
    )


def _track_names(audios):
    """A name per audio track, for a warning that has to say which one.

    Mirrors concat_videos' video_names: a caller passes a path, or a
    previous step's result; only the path says anything by itself, so the
    rest are named by position.
    """
    return [
        original if isinstance(original, str) else f"track {index + 1}"
        for index, original in enumerate(audios)
    ]


def _load_tracks_matching_rate(audios, sample_rate, command):
    """Load a list of audio tracks, resampling any that disagree on rate.

    A mismatch among tracks that bring their own rate has no editorial
    meaning - the same reasoning concat_videos (#108) and dissolve_videos
    (#287) apply to shots - so when the caller has not pinned a rate the
    highest one found is chosen as the target and the rest are converted,
    with a warning naming each track's rate. When the caller *does* pin
    `sample_rate`, waveform_and_rate's own per-track relabel warning
    (#180) still applies and this function changes nothing about it.
    """
    names = _track_names(audios)
    waveforms, native_rates, bare = [], [], False
    for audio in audios:
        if isinstance(audio, str) or hasattr(audio, "audio"):
            waveform, rate = waveform_and_rate(audio, sample_rate, command)
            native_rates.append(rate)
        else:
            waveform, bare = as_channels_samples(audio), True
            native_rates.append(None)
        waveforms.append(waveform)

    if sample_rate is not None:
        return waveforms, sample_rate

    resolved = [rate for rate in native_rates if rate is not None]
    if bare or not resolved:
        raise ValueError(f"{command} needs 'sample_rate' with a raw waveform")
    target_rate = max(resolved)
    if len(set(resolved)) > 1:
        per_track = {
            name: rate for name, rate in zip(names, native_rates) if rate is not None
        }
        emit_warning(
            f"{command}: tracks carry audio at different sample rates ("
            + ", ".join(f"{name}: {rate} Hz" for name, rate in per_track.items())
            + f") - resampling them all to {target_rate} Hz. Do not pass "
            "'sample_rate' to pin a different target: it relabels every "
            "track's samples rather than resampling them (changing speed and "
            "pitch). To convert to another rate, resample ahead of this step "
            "with the 'resample_audio' task.",
            kind="sample_rate_mismatch",
            command=command,
            sample_rate=target_rate,
            sample_rates=per_track,
        )
        waveforms = [
            (
                waveform
                if rate is None or rate == target_rate
                else resample_waveform(waveform, rate, target_rate)
            )
            for waveform, rate in zip(waveforms, native_rates)
        ]
    return waveforms, target_rate


def crossfade_audio(audios, crossfade_ms=75, sample_rate=None):
    """Task command: join audio tracks with an equal-power crossfade.

    Each seam overlaps the two tracks by the fade window, so the result is
    shorter than the plain sum by one window per seam.

    Args:
        audios: The tracks to join, in order - waveforms, audio or video file
            paths, or videos generated with a soundtrack
        crossfade_ms: Length of each crossfade
        sample_rate: Sample rate of the joined track. Required unless every
            track brings its own. Left unset, tracks at different rates are
            not a constraint - the highest rate found is used and the rest
            are resampled up to it, with a warning naming which (#108, #287,
            #293). Given here instead, it *relabels* rather than resamples
            any track whose real rate disagrees - changing its speed and
            pitch, not just its rate - which warns separately (#180); use
            resample_audio ahead of this step if conversion is what is
            wanted at a pinned rate

    Returns:
        An AudioTrack holding the joined waveform and its rate
    """
    if not isinstance(audios, list) or not audios:
        raise ValueError("crossfade_audio needs a non-empty list of audio tracks")
    waveforms, sample_rate = _load_tracks_matching_rate(
        audios, sample_rate, "crossfade_audio"
    )
    joined = crossfade_concat(waveforms, sample_rate, crossfade_ms)
    _warn_on_joined_short(audios, waveforms, joined, sample_rate)
    return as_track(joined, sample_rate)


# A shortfall under this is the rounding of sample-aligned slices, not a
# piece that came out shorter than it was written
JOINED_SHORT_WARN_SECONDS = 0.05


def _warn_on_joined_short(audios, waveforms, joined, sample_rate):
    """Say when a joined piece is shorter than its tracks asked for.

    A track that a slice kept at its own length (`past_end: "stop"`) carries
    the length it was asked for. The shortfall is the sum of each such
    track's asked less kept length; the overlaps are the same either way, so
    the asked total is the joined length plus that sum. emit_warning rather
    than a log: the piece is shorter than the caller wrote it, and a caller
    reading the job over the API or MCP sees the warnings list and nothing
    else (#82).
    """
    short, shortfall = {}, 0.0
    snapped, snapped_shortfall = {}, 0.0
    for name, audio, waveform in zip(_track_names(audios), audios, waveforms):
        asked = getattr(audio, "asked_seconds", None)
        if asked is None:
            continue
        kept = waveform.shape[1] / float(sample_rate)
        if asked - kept <= 0:
            continue
        # A cut slice_audio moved to a quiet point (`end_snap_seconds`) was
        # asked for, not a section that ended early
        if getattr(audio, "snapped_seconds", None):
            snapped_shortfall += asked - kept
            snapped[name] = [round(kept, 3), round(asked, 3)]
        else:
            shortfall += asked - kept
            short[name] = [round(kept, 3), round(asked, 3)]
    real = joined.shape[1] / float(sample_rate)
    asked_total = real + shortfall + snapped_shortfall
    snapped_text = ", ".join(
        f"{name}: {kept:.2f} of {asked:.2f} s"
        for name, (kept, asked) in snapped.items()
    )
    if shortfall < JOINED_SHORT_WARN_SECONDS:
        if snapped_shortfall >= JOINED_SHORT_WARN_SECONDS:
            emit_log(
                f"crossfade_audio: the joined track is {real:.2f} s of the "
                f"{asked_total:.2f} s its tracks asked for; {len(snapped)} "
                f"were cut at a quiet point before their length (" + snapped_text + ")",
                command="crossfade_audio",
                seconds=round(real, 3),
                asked_seconds=round(asked_total, 3),
                snapped_tracks=snapped,
            )
        return
    emit_warning(
        f"crossfade_audio: the joined track is {real:.2f} s, "
        f"{shortfall + snapped_shortfall:.2f} s short of the "
        f"{asked_total:.2f} s its tracks asked for, because "
        f"{len(short)} of them ended early and were kept at their own length ("
        + ", ".join(
            f"{name}: {kept:.2f} of {asked:.2f} s"
            for name, (kept, asked) in short.items()
        )
        + ")"
        + (
            f" and {len(snapped)} were cut at a quiet point before their "
            f"length ({snapped_text})"
            if snapped
            else ""
        )
        + ". Each join is still sound to sound; to reach the asked length, "
        "regenerate the short tracks with more material in them.",
        kind="joined_short",
        command="crossfade_audio",
        seconds=round(real, 3),
        asked_seconds=round(asked_total, 3),
        short_tracks=short,
        **({"snapped_tracks": snapped} if snapped else {}),
    )


# #306: templates/assemble-and-score and templates/dissolve-between-shots
# both ship a stock world_gain of 1.8 - a deliberate multiplier, not a dB
# figure typed into the wrong unit - so the not-dB heuristic below has to sit
# above it
GAIN_LOOKS_LIKE_DB_ABOVE = 3.0


def mix_audio(audios, gains=None, sample_rate=None, offsets=None):
    """Task command: layer audio tracks on top of one another.

    crossfade_audio puts tracks one after another; this puts them on top of
    each other. It is what a score laid under a film's own sound needs: the
    music runs unbroken while the world underneath it is replaced at every cut.

    Each track starts at its offset (0 unless `offsets` says otherwise) and the
    mix runs to the latest track end, padding every gap with silence, so a
    score shorter than the picture leaves the tail dry rather than cutting the
    picture down to fit, and a line placed into a shot starts where it is put.

    Summing can push peaks past full scale. This returns the plain weighted sum
    and does not rescale it, since quietening a mix is a decision about how it
    should sound - follow it with normalize_audio to bring the peak back down.

    Args:
        audios: The tracks to layer - waveforms, audio or video file paths, or videos
            generated with a soundtrack
        gains: One plain multiplier per track, in the same order - not decibels.
            Defaults to unity on every track
        sample_rate: Sample rate of the joined mix. Required unless every
            track brings its own. Left unset, tracks at different rates are
            not a constraint - the highest rate found is used and the rest
            are resampled up to it, with a warning naming which (#108, #287,
            #293). Given here instead, it *relabels* rather than resamples
            any track whose real rate disagrees - changing its speed and
            pitch, not just its rate - which warns separately (#180); use
            resample_audio ahead of this step if conversion is what is
            wanted at a pinned rate
        offsets: One start time in seconds per track, in the same order, each
            0 or more - where the track begins in the mix. Defaults to 0 on
            every track. Warns when a track placed after 0 ends past the
            longest track that starts at 0 (#2055)

    Returns:
        An AudioTrack holding the mixed waveform and its rate
    """
    if not isinstance(audios, list) or not audios:
        raise ValueError("mix_audio needs a non-empty list of audio tracks")
    problems = track_count_problems(
        {"audios": audios, "gains": gains, "offsets": offsets}
    )
    if problems:
        raise ValueError(problems[0][1])
    check_arguments("mix_audio", gains=gains, sample_rate=sample_rate, offsets=offsets)
    if gains is not None:
        # #306: a modest boost (a stock template's world_gain: 1.8 among them)
        # is a legitimate multiplier a caller chose on purpose, not a typo -
        # only a gain loud enough that a caller almost certainly meant it as
        # dB (12, 6, 20, ...) is worth flagging. GAIN_LOOKS_LIKE_DB_ABOVE sits
        # above any observed catalog default and below the smallest figure a
        # dB-as-multiplier typo would produce (a "6 dB" or "12 dB" boost).
        # #555: a hand-typed dB figure is a round number; a computed
        # multiplier (find_loop_bed's "gain", meant for this argument) almost
        # never lands on an exact integer, so only an integer value above the
        # threshold is flagged.
        loud = [
            g
            for g in gains
            if as_number(g) is not None
            and as_number(g) > GAIN_LOOKS_LIKE_DB_ABOVE
            and float(as_number(g)).is_integer()
        ]
        if loud:
            emit_warning(
                f"mix_audio: gain(s) {loud} are a multiplier, not decibels - "
                f"a value like 12, 6 or -3 is almost always a dB figure typed "
                f"into the wrong unit. A multiplier above 1 boosts the track; "
                f"convert a dB figure with 10 ** (db / 20) if that was intended.",
                kind="mix_audio_gain_not_db",
                command="mix_audio",
                gains=gains,
            )

    waveforms, sample_rate = _load_tracks_matching_rate(
        audios, sample_rate, "mix_audio"
    )

    waveforms = matched_channels(*waveforms)
    channels = waveforms[0].shape[0]
    lengths = [waveform.shape[1] for waveform in waveforms]
    starts, placed = offset_starts(offsets, len(waveforms), sample_rate)
    length = max(start + n for start, n in zip(starts, lengths))

    mixed = numpy.zeros((channels, length), dtype=numpy.float32)
    applied = []
    for index, waveform in enumerate(waveforms):
        gain = 1.0 if gains is None else float(gains[index])
        applied.append(gain)
        mixed[:, starts[index] : starts[index] + lengths[index]] += waveform * gain
    seconds = [round(n / sample_rate, 2) for n in lengths]
    warn_offset_past_end(lengths, starts, placed, sample_rate)
    if placed is None:
        message = (
            f"mix_audio: {len(waveforms)} tracks, gains {applied}, track seconds "
            f"{seconds} - shorter tracks are padded with silence to {length / sample_rate:.2f} s"
        )
    else:
        message = (
            f"mix_audio: {len(waveforms)} tracks, gains {applied}, offsets {placed}, "
            f"track seconds {seconds} - tracks start at their offsets and are "
            f"padded with silence to {length / sample_rate:.2f} s"
        )
    emit_log(
        message,
        command="mix_audio",
        gains=applied,
        seconds=seconds,
        **({} if placed is None else {"offsets": placed}),
    )
    return as_track(mixed, sample_rate, "mix_audio")


def loop_audio(
    audio,
    duration_seconds=None,
    target_frames=None,
    fps=None,
    crossfade_ms=250,
    sample_rate=None,
    rms_dbfs=None,
    length_of=None,
    length_of_name=None,
):
    """Task command: make a bed of a given length out of a short recording.

    A cut between two independently generated shots has a hole in it: each
    shot carries its own room, and nothing runs underneath the seam. A
    continuous bed laid under the whole cut is what fills it - the way a
    location's room tone is laid under a dialogue scene so the edits stop
    being audible - and a bed is made by looping a few seconds of tone to
    the length of the picture.

    Laps are joined with an equal-power crossfade rather than butted
    together, so the loop point itself is not a click. That only smooths the
    seam, though: a transient in the source (a hit, a swell) still recurs
    once per lap at full strength, so the loop still reads as a level pulse
    at the lap rate - measured at 9.3 dB on a source with one such transient.
    Picking a source with even internal level avoids the pulse; the
    crossfade does not. The source is used whole
    every lap; only the last one is trimmed, to land exactly on the
    requested length. A source longer than the request is trimmed to it.

    Args:
        audio: Path or URL of an audio file (or of a video file, whose
            soundtrack is taken), a video generated with a soundtrack, or a
            waveform (which needs sample_rate alongside it)
        duration_seconds: How long the bed should be, in seconds
        target_frames: How long the bed should be, in video frames - needs
            'fps', and is how a bed is matched to a cut exactly
        fps: Frame rate 'target_frames' is counted at
        crossfade_ms: Length of the crossfade at each loop point, clamped to
            the material available
        sample_rate: Sample rate of a waveform passed directly; given for a
            file or a video it overrides the rate they carry
        rms_dbfs: The level to bring the bed to, in dBFS RMS over 50 ms bins
            (find_loop_bed's reading, so -60 is its target). The looped bed
            is measured once and gained by the difference, with the
            peak held at -1 dBFS ('bed_level_capped'); a silent source is
            returned unchanged ('bed_silent'). Unset, the bed keeps the
            source's own level
        length_of: An audio or video reference whose audio length, at the
            bed's rate, is the bed's. Exactly one of 'duration_seconds',
            'target_frames' or 'length_of' is given
        length_of_name: Supplied by the dispatch, not the workflow: how the
            log names 'length_of' - the reference as the step wrote it

    Returns:
        An AudioTrack holding the bed and the rate it is at
    """
    command = "loop_audio"
    duration_seconds = real_number(duration_seconds, "duration_seconds", command)
    target_frames = whole_number(target_frames, "target_frames", command)
    fps = real_number(fps, "fps", command, exact=True)
    crossfade_ms = real_number(crossfade_ms, "crossfade_ms", command)
    rms_dbfs = real_number(rms_dbfs, "rms_dbfs", command)
    check_arguments(command, rms_dbfs=rms_dbfs)

    waveform, sample_rate = waveform_and_rate(audio, sample_rate, "loop_audio")
    if waveform.size == 0:
        raise ValueError("loop_audio needs a source with samples in it")

    length, length_from = bed_samples(
        {
            "duration_seconds": duration_seconds,
            "target_frames": target_frames,
            "fps": fps,
            "length_of": length_of,
        },
        sample_rate,
        lambda: measure_length_of(length_of, waveform_and_rate, length_of_name),
    )
    if crossfade_ms < 0:
        raise ValueError("loop_audio 'crossfade_ms' cannot be negative")

    window = min(int(crossfade_ms / 1000.0 * sample_rate), waveform.shape[1] // 2)
    bed = waveform
    laps = 1
    # Each lap after the first overlaps the one before it by the crossfade, so
    # a lap adds (source - window) samples rather than a whole source
    while bed.shape[1] < length:
        bed = crossfade_concat(
            [bed, waveform], sample_rate, window / sample_rate * 1000.0
        )
        laps += 1
    emit_log(
        f"loop_audio: {waveform.shape[1]} samples at {sample_rate}Hz looped "
        f"{laps}x to {length} samples ({length / sample_rate:.2f} s), the "
        f"length from {length_from}",
        command="loop_audio",
        laps=laps,
        length_from=length_from,
        output_samples=length,
        output_seconds=round(length / sample_rate, 2),
    )
    bed = bed[:, :length]
    if rms_dbfs is not None:
        bed = level_bed(bed, sample_rate, float(rms_dbfs))
    return as_track(bed, sample_rate, "loop_audio")


def fade_audio(audio, fade_in_ms=0, fade_out_ms=0, sample_rate=None):
    """Task command: fade a track in from silence and out to it.

    A slice cut out of the middle of a piece ends on whatever was sounding at
    the cut; a short fade turns that into an ending. The curve is the
    equal-power cosine the seam joins use, so a fade sounds like a fade and
    not a volume knob.

    Args:
        audio: Path or URL of an audio file (or of a video file, whose
            soundtrack is taken), a video generated with a
            soundtrack, or a waveform (which needs sample_rate alongside it)
        fade_in_ms: Length of the fade in, from the head of the track
        fade_out_ms: Length of the fade out, to the tail of the track
        sample_rate: Sample rate of a waveform passed directly

    Returns:
        An AudioTrack holding the faded waveform and its rate
    """
    waveform, sample_rate = waveform_and_rate(audio, sample_rate, "fade_audio")
    if fade_in_ms < 0 or fade_out_ms < 0:
        raise ValueError("fade_audio fade lengths cannot be negative")
    faded = waveform.copy()
    length = faded.shape[1]

    fade_in = min(int(round(fade_in_ms / 1000 * sample_rate)), length)
    if fade_in:
        faded[:, :fade_in] *= fade_curve(fade_in)[::-1]
    fade_out = min(int(round(fade_out_ms / 1000 * sample_rate)), length)
    if fade_out:
        faded[:, length - fade_out :] *= fade_curve(fade_out)
    if fade_in or fade_out:
        emit_log(
            f"fade_audio: in {fade_in / sample_rate * 1000:.0f} ms, "
            f"out {fade_out / sample_rate * 1000:.0f} ms",
            command="fade_audio",
            fade_in_ms=round(fade_in / sample_rate * 1000, 1),
            fade_out_ms=round(fade_out / sample_rate * 1000, 1),
        )
    # A slice that kept a short source at its own length says what it was
    # asked for; a fade does not change that, so crossfade_audio can still
    # tell a short piece from a long one after it
    return as_track(
        faded,
        sample_rate,
        "fade_audio",
        asked_seconds=getattr(audio, "asked_seconds", None),
        snapped_seconds=getattr(audio, "snapped_seconds", None),
    )


def waveform_and_rate(audio, sample_rate, command):
    """A command's audio argument as a (channels, samples) array with its rate.

    A path loads with the file's own rate; a video generated with a soundtrack
    (an AudioVideo, or anything carrying `.audio`) contributes that track and
    its rate; a bare waveform needs the rate given. A given rate always wins -
    correct for a raw waveform, which carries none of its own, but for a named
    source (a file or a video) a rate that disagrees with the one it actually
    carries relabels the samples rather than converting them, changing speed
    and pitch with nothing saying so (#180) - so that case warns.
    """
    if isinstance(audio, str):
        waveform, file_rate = load_audio(audio)
        if (
            sample_rate is not None
            and file_rate is not None
            and sample_rate != file_rate
        ):
            warn_on_rate_override(command, file_rate, sample_rate)
        return waveform, sample_rate if sample_rate is not None else file_rate
    if hasattr(audio, "audio"):
        if audio.audio is None:
            raise ValueError(
                f"{command} needs an audio track - the video it was given carries none"
            )
        if (
            sample_rate is not None
            and audio.sample_rate is not None
            and sample_rate != audio.sample_rate
        ):
            warn_on_rate_override(command, audio.sample_rate, sample_rate)
        rate = sample_rate if sample_rate is not None else audio.sample_rate
        if rate is None:
            raise ValueError(
                f"{command} needs 'sample_rate' - the video it was given does not "
                "carry one of its own"
            )
        return as_channels_samples(audio.audio), rate
    if sample_rate is None:
        raise ValueError(f"{command} needs 'sample_rate' with a raw waveform")
    return as_channels_samples(audio), sample_rate


# The window a dead-air run inside a shot is measured in, seconds - fine
# enough that a half-second gap the rule cares about still spans several
# windows, coarse enough that ordinary syllable-to-syllable dips don't read
# as a run on their own (#465)
DEAD_AIR_WINDOW = 0.05
# A shot's noise floor is this percentile of its DEAD_AIR_WINDOW levels, and
# is reported only over at least this many windows (0.5 s): fewer leave the
# percentile resting on one or two windows (#1442)
NOISE_FLOOR_PERCENTILE = 10
NOISE_FLOOR_MIN_WINDOWS = 10
SILENCE_PEAK = 1e-10


def to_dbfs(value):
    return None if value is None or value <= SILENCE_PEAK else dsp.dbfs(value)


def window_levels(media, start, count):
    """The RMS level of each whole `DEAD_AIR_WINDOW`-second window inside a
    shot's audio span, in dBFS, None for a window of digital silence; and the
    window's length in samples. `measure_dead_air` and `measure_noise_floor` both read these,
    so the two can't disagree about what a window measured. ([], None) when
    the span can't be placed."""
    rate = media.sample_rate
    if start is None or count is None or not rate:
        return [], None
    window_samples = max(1, int(round(DEAD_AIR_WINDOW * rate)))
    end = min(media.audio.shape[1], start + count)
    rms = dsp.window_rms(media.audio, start, end, window_samples)
    return [to_dbfs(level) for level in rms], window_samples


def measure_noise_floor(media, start, count, rms_dbfs):
    """The `NOISE_FLOOR_PERCENTILE`th percentile of a shot's window levels, in
    dBFS: the room tone plus any hiss under its quiet moments (#1442).

    Nearest rank, counting a silent window as the quietest, so the answer is
    always one window's own level and never NaN. None under
    `NOISE_FLOOR_MIN_WINDOWS` windows, and None when that window is digital
    silence - the value `rms_dbfs` gives for silence. Never above the shot's
    own `rms_dbfs`: the partial window past the last whole one and a level
    that is flat throughout could otherwise round the floor a hair above it.
    """
    levels, _window_samples = window_levels(media, start, count)
    if len(levels) < NOISE_FLOOR_MIN_WINDOWS:
        return None
    floor = dsp.nearest_rank(levels, NOISE_FLOOR_PERCENTILE)
    if floor is None or rms_dbfs is None:
        return None
    return min(floor, rms_dbfs)


def measure_dead_air(media, start, count):
    """The longest run of consecutive `DEAD_AIR_WINDOW`-second windows inside
    a shot's audio span that sit at or below `DEAD_AIR_FLOOR_DBFS` - a gap in
    the middle of the take, not the shot's own overall level (`probe_findings`'s
    `unless` guard reads that separately). A window whose RMS is digital
    silence (`to_dbfs` answers None) counts as below the floor too - it is
    quieter than the floor, not un-measurable.

    Returns (seconds, at, floor_dbfs): `at` is seconds into the *file*
    (matching the seams probe's own seconds fields), so a caller does not
    have to add the shot's own start back on. All three are None when the
    span holds fewer than two windows; `seconds` is 0.0 with no run found.
    """
    levels, window_samples = window_levels(media, start, count)
    if len(levels) < 2:
        return None, None, None
    rate = media.sample_rate
    best_len, best_start, best_levels = 0, None, []
    run_start, run_levels = None, []
    for index, level in enumerate(levels):
        if level is None or level <= DEAD_AIR_FLOOR_DBFS:
            if run_start is None:
                run_start = index
            run_levels.append(level)
            continue
        if len(run_levels) > best_len:
            best_len, best_start, best_levels = len(run_levels), run_start, run_levels
        run_start, run_levels = None, []
    if len(run_levels) > best_len:
        best_len, best_start, best_levels = len(run_levels), run_start, run_levels
    if best_len == 0:
        return 0.0, None, None
    floor_values = [level for level in best_levels if level is not None]
    seconds = best_len * window_samples / rate
    at = (start + best_start * window_samples) / rate
    return (
        dsp.rounded(seconds, 2),
        dsp.rounded(at, 2),
        dsp.rounded(min(floor_values)) if floor_values else None,
    )
