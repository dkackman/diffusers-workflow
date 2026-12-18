"""gain_audio's `regions` and `ramp_ms` (#1972): several stretches of a track
gained in one pass, with a linear ramp at each edge inside the track.

The rules for a `regions` list are one function, `regions_problems`, which
validation runs as gain_audio's registered `static_check` (`gain_audio_errors`)
and the task runs again on the value it was handed (`read_regions`), so the two
refuse the same list with the same sentence. A value validation cannot read yet
- a reference string, or an entry holding one - says nothing there and is
checked when the run has it.

An empty list is refused rather than read as "the whole track": a pasted empty
list must not mute a shot (#1966, Q2). Regions that overlap or touch are merged
before the gain is applied, so a ramp never fades back up inside a stretch the
caller asked to stay down.
"""

from ..references import DEFERRED, is_ref
from ..task_domains import as_number, number_problem, real_number

COMMAND = "gain_audio"
# How many entries one `regions` list may hold
MAX_REGIONS = 32
REGION_KEYS = ("start_seconds", "duration_seconds")
# The single-region arguments `regions` replaces, and is refused beside
SINGLE_REGION_ARGUMENTS = (
    "start_seconds",
    "duration_seconds",
    "start_frame",
    "num_frames",
)


def _entry_value_problem(index, key, value):
    """The refusal for one entry's value, or None (a reference included)."""
    label = f"regions[{index}].{key}"
    if isinstance(value, str) and is_ref(DEFERRED, value):
        return None
    # the number itself is the domain rule every task shares (`number_problem`,
    # the map's Task argument domains row); only the range is this task's.
    # None is not "left out" here: the key is present, so it needs a number
    problem = number_problem(value, label, COMMAND) if value is not None else None
    number = as_number(value)
    if problem is not None or number is None:
        return problem or f"{COMMAND} needs a number for '{label}', got {value!r}"
    if key == "start_seconds" and number < 0:
        return f"{COMMAND} needs '{label}' at least 0, got {value!r}"
    if key == "duration_seconds" and number <= 0:
        return f"{COMMAND} needs '{label}' greater than 0, got {value!r}"
    return None


def regions_problems(arguments):
    """[(argument, message)] for every rule a `regions` value breaks.

    `arguments` is the step's arguments (or the task's, at run time); with
    no `regions` there is nothing to say.
    """
    regions = arguments.get("regions")
    if regions is None or (isinstance(regions, str) and is_ref(DEFERRED, regions)):
        return []
    problems = []
    alongside = [
        name for name in SINGLE_REGION_ARGUMENTS if arguments.get(name) is not None
    ]
    if alongside:
        problems.append(
            (
                "regions",
                f"{COMMAND} takes 'regions' or a single region "
                f"({'/'.join(SINGLE_REGION_ARGUMENTS)}), not both: got 'regions' "
                f"with {', '.join(repr(name) for name in alongside)}",
            )
        )
    if not isinstance(regions, list):
        problems.append(
            (
                "regions",
                f"{COMMAND} needs 'regions' as a list of "
                f"{{start_seconds, duration_seconds}}, got {regions!r}",
            )
        )
        return problems
    if not regions:
        problems.append(
            (
                "regions",
                f"{COMMAND} needs at least one entry in 'regions', got an empty "
                f"list. It is not read as the whole track: leave 'regions' out "
                f"to gain everything",
            )
        )
        return problems
    if len(regions) > MAX_REGIONS:
        problems.append(
            (
                "regions",
                f"{COMMAND} takes at most {MAX_REGIONS} entries in 'regions', "
                f"got {len(regions)}",
            )
        )
        return problems
    for index, entry in enumerate(regions):
        if isinstance(entry, str) and is_ref(DEFERRED, entry):
            continue
        if not isinstance(entry, dict):
            problems.append(
                (
                    "regions",
                    f"{COMMAND} needs 'regions[{index}]' as "
                    f"{{start_seconds, duration_seconds}}, got {entry!r}",
                )
            )
            continue
        unknown = sorted(set(entry) - set(REGION_KEYS))
        missing = [key for key in REGION_KEYS if key not in entry]
        if unknown or missing:
            said = []
            if missing:
                said.append(f"missing {', '.join(repr(k) for k in missing)}")
            if unknown:
                said.append(f"unknown {', '.join(repr(k) for k in unknown)}")
            problems.append(
                (
                    "regions",
                    f"{COMMAND} needs 'regions[{index}]' to hold exactly "
                    f"start_seconds and duration_seconds ({'; '.join(said)})",
                )
            )
            continue
        for key in REGION_KEYS:
            problem = _entry_value_problem(index, key, entry[key])
            if problem is not None:
                problems.append(("regions", problem))
    return problems


def gain_audio_errors(arguments):
    """gain_audio's registered `static_check`: the `regions` rules a literal
    workflow can break before it runs."""
    return regions_problems(arguments)


def read_regions(arguments):
    """The `regions` argument as [(start_seconds, duration_seconds)] floats,
    in the order given; raises ValueError with the first rule it breaks."""
    problems = regions_problems(arguments)
    if problems:
        raise ValueError(problems[0][1])
    return [
        (
            float(real_number(entry["start_seconds"], "start_seconds", COMMAND)),
            float(real_number(entry["duration_seconds"], "duration_seconds", COMMAND)),
        )
        for entry in arguments["regions"]
    ]


def merge_spans(spans):
    """Sample spans [(start, end)] sorted, with those that overlap or touch
    merged into one. Empty spans are dropped."""
    merged = []
    for start, end in sorted(span for span in spans if span[1] > span[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def ramped_edges(start, end, total):
    """How many of a span's edges fall inside the track and so take a ramp.

    An edge flush with the track's first or last sample has no material on
    the far side to step from, so it gets no ramp: a mute that runs to the
    end of the file stays down to its last sample rather than fading the
    babble back up there (#1975; paste_box's frame edge is the same rule).
    """
    return int(start > 0) + int(end < total)


def apply_gain(waveform, spans, gain, ramp_samples):
    """A copy of `waveform` with each sample span gained by `gain`, ramping
    linearly from unity to `gain` over the span's first `ramp_samples` and
    back over its last, the ramp inside the span. Only an edge inside the
    track ramps (`ramped_edges`). A span shorter than its ramps has them
    clamped to fit: half its length with two, all of it with one.

    Returns the gained copy and, per span, the ramp it actually got (0 for a
    span with no edge inside the track).
    """
    # Imported here: audio_handlers imports this module for its static check
    # at startup, and a workflow that never touches audio should not pay for
    # numpy there
    import numpy

    total = waveform.shape[1]
    gained = waveform.copy()
    applied = []
    for start, end in spans:
        length = end - start
        edges = ramped_edges(start, end, total)
        ramp = min(ramp_samples, length // edges) if edges else 0
        applied.append(ramp)
        lead = ramp if start > 0 else 0
        tail = ramp if end < total else 0
        # The middle is the plain scalar multiply every gain_audio has always
        # done, so a region with no ramp comes out bit-for-bit as before
        gained[:, start + lead : end - tail] = (
            gained[:, start + lead : end - tail] * gain
        ).astype(waveform.dtype)
        if ramp:
            # ramp + 1 steps from 1 to gain, dropping both ends: unity sits on
            # the sample before the span, the full gain on the first one past
            # the ramp
            envelope = numpy.linspace(1.0, gain, ramp + 2)[1:-1]
            if lead:
                gained[:, start : start + ramp] = (
                    gained[:, start : start + ramp] * envelope
                ).astype(waveform.dtype)
            if tail:
                gained[:, end - ramp : end] = (
                    gained[:, end - ramp : end] * envelope[::-1]
                ).astype(waveform.dtype)
    return gained, applied
