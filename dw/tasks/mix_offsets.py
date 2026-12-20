"""mix_audio's per-track lists and placement: `gains` and `offsets` (#2055).

A mix takes one gain and one start time per track, in the order of `audios`.
`offsets` places track *i* at `[o_i, o_i + n_i)` in seconds, so a line or a
clip can be laid some way into a shot rather than at its head; the mix runs
to the latest track end, and every gap is digital silence.

The one-entry-per-track rule is one function, `track_count_problems`, which
validation runs as mix_audio's registered `static_check` (`mix_audio_errors`)
on a literal `audios` list and the task runs again on the lists it was handed,
so a list from a `variable:` or `gather:` is refused at run time with the same
sentence.
"""

from ..events import emit_warning

COMMAND = "mix_audio"
# A placed track ending within this of the base's end is the base's length,
# not an overrun: an offset written as frame / fps rounds to a sample, and a
# clip cut to the shot can land a sample or two past it
PAST_END_TOLERANCE_SECONDS = 0.005
# The per-track lists, each with the noun its refusal counts in
TRACK_LISTS = (("gains", "gain"), ("offsets", "offset"))


def track_count_problems(arguments):
    """[(argument, message)] for each of `gains` and `offsets` that is a list
    whose length is not one per track of the `audios` list. Says nothing
    when `audios` or the list is not a list (a reference the run resolves)."""
    audios = arguments.get("audios")
    if not isinstance(audios, list):
        return []
    problems = []
    for name, noun in TRACK_LISTS:
        value = arguments.get(name)
        if isinstance(value, list) and len(value) != len(audios):
            problems.append(
                (
                    name,
                    f"{COMMAND} needs one {noun} per track - got {len(value)} "
                    f"for {len(audios)} tracks",
                )
            )
    return problems


def mix_audio_errors(arguments):
    """mix_audio's registered `static_check`: a literal `gains` or `offsets`
    list that does not have one entry per track of a literal `audios` list."""
    return track_count_problems(arguments)


def offset_starts(offsets, count, sample_rate):
    """Each track's start in samples at the mix's `sample_rate` - after any
    resample, so a placement keeps its seconds - and the offsets in seconds
    as applied (None when no offsets were given)."""
    if offsets is None:
        return [0] * count, None
    seconds = [float(offset) for offset in offsets]
    return [int(round(offset * sample_rate)) for offset in seconds], seconds


def warn_offset_past_end(lengths, starts, offsets, sample_rate):
    """Warn when a track placed after 0 ends past the longest track that
    starts at 0 - the shot's own audio or a bed, whose length is the
    picture's. The mix then runs longer than the picture and pair_audio
    trims the placed track's tail. Silent with no offsets, every offset 0,
    or no track at 0."""
    if offsets is None or not any(offsets):
        return
    base = [start + length for start, length in zip(starts, lengths) if start == 0]
    if not base:
        return
    base_end = max(base)
    over = []
    for index, (start, length, offset) in enumerate(zip(starts, lengths, offsets)):
        past = (start + length - base_end) / sample_rate
        if start > 0 and past > PAST_END_TOLERANCE_SECONDS:
            over.append(
                {"track": index, "offset": offset, "past_seconds": round(past, 3)}
            )
    if not over:
        return
    mix_seconds = max(s + n for s, n in zip(starts, lengths)) / sample_rate
    emit_warning(
        f"{COMMAND}: "
        + ", ".join(
            f"track {o['track']} (offsets[{o['track']}] = {o['offset']:g} s) runs "
            f"{o['past_seconds']:.2f} s past the end"
            for o in over
        )
        + f" of the longest track that starts at 0 ({base_end / sample_rate:.2f} s),"
        f" so the mix runs {mix_seconds:.2f} s. Paired with picture that long, "
        "pair_audio trims the placed track's tail; place it earlier, slice it "
        "shorter, or check the offset is in seconds, not milliseconds.",
        kind="mix_offset_past_end",
        command=COMMAND,
        tracks=over,
        base_seconds=round(base_end / sample_rate, 3),
        seconds=round(mix_seconds, 3),
    )
